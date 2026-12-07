# -*- coding: utf-8 -*-
"""云端 LLM 决策（直接调用大模型 API）：三个决策点各一次请求，返回结构化 JSON。
  * clue    选线索：本回合买哪条 / 线索拍卖竞拍哪条、最多出多少 / 不买
  * preempt 提前竞拍：现在要不要按「提前竞拍」
  * final   最终出价：这一手出价到多少 / 不动 / 停手
规则引擎（decision.py）的结果一并发给模型作参考；模型的输出再被硬性约束夹住（不能超过放手价、只能选可买的卡等），
超时（默认 12 秒）或失败时调用方用规则结果。不用本地 LLM。

服务商：
  * anthropic —— Claude API（官方或 Anthropic 兼容的中转），结构化输出 + 提示缓存。
  * openai    —— 任何 OpenAI 兼容的 /chat/completions 接口（OpenAI、DeepSeek、通义千问、Kimi、智谱、OpenRouter、本机以外的自建网关等）。
                 先试 json_schema 结构化输出，服务商不支持（HTTP 400）就退到 json_object，再退到「提示里写明格式」。
  选哪个：auto_config.json 的 llm.provider > .env 的 PROVIDER > 按模型名猜（claude 开头 = anthropic，其它 = openai）。
凭据：项目根 .env（API_KEY / BASE_URL / MODEL / 可选 PROVIDER，值不用引号）；不打印、不写日志。
没有 .env 时 anthropic 退回环境变量 ANTHROPIC_API_KEY 或 ant auth login。模型、effort、超时在 auto_config.json 的 llm 段。
"""
from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
LOG_DIR = HERE.parent / "实测日志"

ENV_FILE = HERE.parent / ".env"     # 项目根目录：API_KEY= / BASE_URL= / MODEL=（值不用引号）
FALLBACK_MODELS = ("claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1", "claude-opus-5")   # 支持服务端拒答兜底


def load_env() -> dict:
    """读项目根目录 .env（不写进环境变量、不打印）。"""
    d = {}
    try:
        for line in ENV_FILE.read_text("utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            d[k.strip().upper()] = v.strip().strip('"').strip("'")
    except FileNotFoundError:
        pass
    return d


def default_model() -> str:
    return load_env().get("MODEL") or "claude-opus-5-5"


KEY_FILE = HERE.parent / ".llm_key"      # 助手窗口里填的 API Key（只存这一行；不进 auto_config.json、不打印、不写日志）


def load_key() -> str:
    try:
        return KEY_FILE.read_text("utf-8").strip()
    except FileNotFoundError:
        return ""


def save_key(key: str):
    key = (key or "").strip()
    if not key:
        try:
            KEY_FILE.unlink()
        except FileNotFoundError:
            pass
        return
    KEY_FILE.write_text(key, "utf-8")


def _creds(provider, base_url=None):
    """(key, base)：窗口里填的优先，没填用 .env。"""
    env = load_env()
    key = load_key() or env.get("API_KEY") or (env.get("ANTHROPIC_API_KEY") if provider == "anthropic" else env.get("OPENAI_API_KEY"))
    base = (base_url or "").strip() or env.get("BASE_URL") or \
        (env.get("ANTHROPIC_BASE_URL") if provider == "anthropic" else env.get("OPENAI_BASE_URL"))
    return key, base


def list_models(provider=None, base_url=None, model=None, timeout=10) -> list:
    """接口上能用的模型 id 列表。OpenAI 兼容：GET {base}/models；Anthropic：GET {base}/v1/models。"""
    import urllib.request
    env = load_env()
    prov = resolve_provider(provider, model, env)
    key, base = _creds(prov, base_url)
    if prov == "anthropic":
        url = (base or "https://api.anthropic.com").rstrip("/")
        url = url + "/models" if url.endswith("/v1") else url + "/v1/models"
        req = urllib.request.Request(url + "?limit=100", headers={"x-api-key": key or "", "anthropic-version": "2023-06-01"})
    else:
        if not key:
            raise RuntimeError("没有 API Key")
        url = (base or "https://api.openai.com/v1").rstrip("/")
        if url.endswith("/chat/completions"):
            url = url[: -len("/chat/completions")]
        req = urllib.request.Request(url + "/models", headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
    except Exception as e:      # noqa: BLE001
        raise RuntimeError(_redact(f"{type(e).__name__}: {e}")) from None
    items = data.get("data") if isinstance(data, dict) else data
    ids = [(x.get("id") if isinstance(x, dict) else str(x)) for x in items or []]
    return sorted({i for i in ids if i})


PROVIDERS = ("anthropic", "openai")
_PROVIDER_ALIAS = {"claude": "anthropic", "anthropic": "anthropic", "openai": "openai", "openai_compat": "openai",
                   "openai-compatible": "openai", "compat": "openai", "oai": "openai"}


def resolve_provider(provider=None, model=None, env=None) -> str:
    env = env if env is not None else load_env()
    for p in (provider, env.get("PROVIDER")):
        p = (p or "").strip().lower()
        if p and p not in ("auto", "自动"):
            return _PROVIDER_ALIAS.get(p, "openai")       # 写了别的名字（deepseek、qwen……）都按 OpenAI 兼容
    m = (model or env.get("MODEL") or "").lower()
    return "anthropic" if (not m or m.startswith("claude")) else "openai"


def _parse_json(text: str):
    """从模型输出里取 JSON 对象：去掉 <think> 段和 ``` 包裹，取第一个 { 到最后一个 }。"""
    import re
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    try:
        return json.loads(t)
    except ValueError:
        pass
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        raise ValueError(f"输出里没有 JSON：{t[:120]}")
    return json.loads(t[i:j + 1])


def _coerce(point, raw: dict) -> dict:
    """没走结构化输出时模型可能把数字写成字符串 / 小数：统一成 int / bool。"""
    out = dict(raw)
    for k in ("card", "max_bid", "target"):
        v = out.get(k)
        if isinstance(v, str):
            v = v.replace(",", "").replace("，", "").strip()
            v = None if v in ("", "null", "None") else v
        try:
            out[k] = None if v is None else int(float(v))
        except (TypeError, ValueError):
            out[k] = None
    if point == "preempt" and isinstance(out.get("preempt"), str):
        out["preempt"] = out["preempt"].strip().lower() in ("true", "yes", "1", "是")
    for k in ("action",):
        if isinstance(out.get(k), str):
            out[k] = out[k].strip().lower()
    return out


def _schema_hint(point):
    return ("\n\n只输出一个 JSON 对象，不要任何其它文字，格式（JSON Schema）：\n" +
            json.dumps(SCHEMAS[point], ensure_ascii=False))


POINTS = ("clue", "preempt", "final")
POINT_NAME = {"clue": "选线索", "preempt": "提前竞拍", "final": "最终出价"}

# ---------------------------------------------------------------------------
# 固定的系统提示（放在最前面、内容不变 → 走提示缓存，后面每次只付新局面的钱）
# ---------------------------------------------------------------------------
_RULES = """你是《绝区零》3.4 活动「拍卖大亨」的出价顾问。读屏程序把当前局面（板面、线索、估值分布、规则引擎的建议）整理成 JSON 发给你，你给出这一步的决定。

## 玩法要点
- 4 人一局，竞拍一个盲盒（12×10 格的板面，藏品占 1~多格，品质 C<B<A<S<Z，价值大致按品质递增，Z 极贵）。共 4 回合，然后最终拍卖。
- 每回合：①个人线索选购（3 张 BUY 卡，每回合最多买 1 条；大众 1,000 / 新贵 3,000 / 富豪 6,000，每局同价）→ ②线索公示（GIVEN，大家都看到）→ ③线索拍卖（3 张 BID 卡，起拍价 大众 400+100×星、新贵 600+400×星、富豪 1,000×星，每次加价=起拍价）。
- 线索拍卖规则：我在某条线索上是当前最高价时，不能竞拍别的线索；没出价或被超过后才能选。
- 「提前竞拍」：第 2 回合起可按，直接结束线索阶段进入最终拍卖；费用随回合降低（大众：第2回合 30,000、第3回合 20,000、第4回合 10,000），抢拍者额外得奖励线索。对手抢拍 = 他觉得现在就有把握。
- 最终拍卖：每人最多出价 5 次，按钮 −2万 / +2万 / +10万（富豪 −50万/+50万/+200万），出价最高者以其出价买下盲盒。
- 成交价 > 盲盒价值时，另外 3 人各得超出部分的 25%（溢价返还）。所以：自己买贵了亏，别人买贵了我分钱。入场费、线索费、抢拍费都是沉没成本。
- 「参考估值」是游戏给的区间：下限是真实的硬下限（盲盒价值一定不低于它，估值和出价都至少从它起步）；上限只覆盖已揭示部分，不是整箱上限。

## 数据说明
- estimate：联合蒙特卡洛估值（E 期望，p10~p90 分位）。cap 是规则出价上限（P30~P40 分位，防赢家诅咒），walkaway 是放手价（超过它让别人买走、分溢价更划算）。
- 估值偏差的已知经验：大众场先验 12-06 已重新校准（7 局录像重放，真值平均落在估值 56% 分位左右），不要再自己往上加码；读屏有时把块的品质读错导致严重高估。板面块数、未揭示格数（black）少时估值更可信。
- bid_history（最终拍卖）：本局出价过程，t 是秒，bids 是各行当前出价（第 0 行最高），my_row 是我在第几行。
- 跨局经验已经由本地模型吸收：estimate 是按本场次历史局实测校正过的（新贵场按几十局真值做了线性校正，先验参数也按真值自动调整），
  你只看本局数据。不要凭猜测说「本场估值一向偏高/偏低」再自己打折或加码，那样会和本地校正重复。
- clue_rank：每条可买线索预计让估值标准差下降多少（std_drop）和每 1,000 元的下降（score）。worth = rate × std_drop 是规则对这条信息的估价。
- role：我的角色（技能会免费给信息，如星见雅第 1/2/3 回合开始依次看到全部 C/B/A 的轮廓与品质，所以她几乎不需要买品质类线索）。opponents：头像识别出的对手角色（? = 没认出）。
- 星见雅的技能只给 C/B/A：S/Z 她自己看不到（未揭示的格子里可能是 S/Z，也可能是空格），除非她另外买到/拍到 S/Z 的线索。
  不要说「星见雅掌握/推出了 S/Z 分布或格数」；她的优势是能排除低品质，对 S/Z 多少和我们一样靠线索。
- ref_check：exact=false 但 ok=true 是正常的（游戏区间更窄，因为有尺寸/品质未知的格子），不是读屏错误；只有 ok=false 才算读屏可疑。
  board.unknown_quality_blocks 是只知轮廓或品类的块，块数比 quality_counts 合计多不是读错。

## 你的角色：第二位评判员
- 规则引擎（rule_plan / rule_advice / rule_preempt）是第一位评判员，它只会按公式算：估值分位、标准差下降、放手价。它的建议是参考意见，不是答案。
- 你要独立看完数据再下结论。同意规则就照做；不同意就给出你自己的决定，并在 reason 里写出依据。依据必须来自数据，比如：
  读屏可疑（块数骤变、ref_check 对不上、估值和参考估值冲突）、对手角色和行为（抢拍、加价速度和幅度 bid_history、越往后信息越全的角色）、
  估值分布形状（P10~P90 很宽说明把握小、很窄说明把握大）、参考估值下限、本局剩余出价次数。
- 规则偏保守（出价上限取 P30~P40 分位）。你可以比它积极，也可以比它保守，但要说得出理由。
- 程序还有一道硬约束（limits 字段写了这一步你能动的范围），超出的部分会被压回去；confidence 高时范围更宽。
- 不要编造数据里没有的数字。金额都是整数（游戏币）。
- reason 用简体中文，一两句话；和规则不同时以「与规则不同：」开头。confidence 0~1，表示你对自己这个决定的把握。
"""


def _skills_text():
    try:
        sk = json.loads((HERE / "skills.json").read_text("utf-8"))
    except Exception:
        return ""
    lines = ["## 12 个代理人技能（role / opponents 用这些名字）"]
    for s in sorted(sk, key=lambda x: x["name"]):
        lines.append(f"- {s['name']}：{s.get('skill', '')}。对局约束：{s.get('constraint', '')}。作为对手：{s.get('opponent_threat', '')}")
    return "\n".join(lines)


SYSTEM = _RULES + "\n" + _skills_text()

_INT_OR_NULL = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
SCHEMAS = {
    "clue": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["buy", "bid", "skip", "hold"],
                       "description": "buy=买一条 BUY 卡；bid=竞拍一条 BID 卡；skip=这轮不买/不出价；hold=我已是某条的最高价，等着"},
            "card": {**_INT_OR_NULL, "description": "卡片序号 1~3（buy/bid 时必填）"},
            "max_bid": {**_INT_OR_NULL, "description": "bid 时最多出到多少"},
            "reason": {"type": "string"},
            "confidence": {"type": "number"},
        },
        "required": ["action", "card", "max_bid", "reason", "confidence"],
        "additionalProperties": False,
    },
    "preempt": {
        "type": "object",
        "properties": {
            "preempt": {"type": "boolean"},
            "reason": {"type": "string"},
            "confidence": {"type": "number"},
        },
        "required": ["preempt", "reason", "confidence"],
        "additionalProperties": False,
    },
    "final": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["bid", "hold", "stop"],
                       "description": "bid=这一手出价到 target；hold=我已是最高价不动；stop=放手（让别人买，分溢价）"},
            "target": {**_INT_OR_NULL, "description": "bid 时的出价金额"},
            "max_bid": {**_INT_OR_NULL, "description": "这一局最多愿意跟到的价（没到之前程序会自动点最低出价跟）；stop 时填 null"},
            "reason": {"type": "string"},
            "confidence": {"type": "number"},
        },
        "required": ["action", "target", "max_bid", "reason", "confidence"],
        "additionalProperties": False,
    },
}

QUESTION = {
    "clue": "现在是线索阶段。决定这一步买/竞拍哪张卡，或者不买。只能选 status=offer 的卡；BUY 卡用 buy，BID 卡用 bid。",
    "preempt": "现在要不要按「提前竞拍」？考虑：我的估值把握（分布宽窄）、对手中有没有越往后信息越全的角色、抢拍费、离 cap 的利润空间。",
    "final": ("现在是最终拍卖。决定这一手：出价到多少（必须高于当前最高价、是小步加价的整数倍、不超过 limits 里的上限），不动，或停手。"
              "同时在 max_bid 里给出这一局你最多愿意跟到的价（同样受 limits 上限约束；参考估值下限是真实下限，一般不低于它）："
              "对手 1~2 秒就加一次价，你回答要几秒，在你下次回答前价格没到 max_bid 时程序会自动跟一手"
              "（按剩余出价次数把到 max_bid 的空间摊开跳，最后一次直接出到 max_bid）。"
              "注意每人一局只有 5 次出价机会（bids_left 是剩余次数）：一点点加会被反复超过、次数先用完，"
              "空间大时应该跳价；只剩 1 次时 target 直接填你愿意出的最高价。"
              "总目标：用尽量少的钱拿下（多花的都是利润损失），同时别因为次数用完（而不是钱不够）输掉。"
              "看 bid_history 判断对手节奏：对手每次都小步跟、像在试探时，可以考虑一次跳高压住让他放弃；"
              "对手在大跳、明显志在必得时，别陪着抬到上限以上。"
              "final.secs 是倒计时剩余秒数（总共 30 秒，最后几秒有人出价会拉回约 5 秒，最后一秒偷袭没用）；"
              "剩 10 秒以上时程序先不出手，你的决定会留到 10 秒内再执行，所以按「到那时还成立」的思路回答。"),
}


# ---------------------------------------------------------------------------
# 硬约束的宽度（AI 当第二评判员，比规则松一档；confidence 够高时再松一点）
# ---------------------------------------------------------------------------
RECENT_GAMES = False       # 给 LLM 看本场次最近 5 局（见 build_context）：12-07 起关掉
CONF_HIGH = 0.6           # confidence ≥ 这个数算「有把握」
WALK_OVER = 0.10           # 有把握时最终出价可以超过放手价 10%（仍不超过估值 P90）
CLUE_BID_X = 3.0           # 线索竞拍最多出到规则估价的 3 倍（原来 2 倍）
PREEMPT_CONF = 0.7         # 规则算出没利润空间时，confidence ≥ 0.7 才允许提前竞拍


def final_ceiling(rep: dict, confidence) -> int | None:
    walk = (rep.get("advice") or {}).get("walkaway")
    if not walk:
        return None
    if (confidence or 0) >= CONF_HIGH:
        p90 = (rep.get("estimate") or {}).get("p90")
        hi = round(walk * (1 + WALK_OVER))
        return int(max(walk, min(hi, p90) if p90 else hi))
    return int(walk)


def limits(point: str, rep: dict) -> dict:
    if point == "final":
        return {"walkaway": (rep.get("advice") or {}).get("walkaway"),
                "ceiling_if_confident": final_ceiling(rep, 1.0), "confident_means": f"confidence ≥ {CONF_HIGH}",
                "note": "出价和 max_bid 超过上限会被压回上限；必须高于当前最高价、是小步的整数倍"}
    if point == "clue":
        rule_mx = (rep.get("clue_plan") or {}).get("max_bid") or 0
        return {"bid_max_per_card": {c["i"] + 1: max(int(rule_mx * CLUE_BID_X), 2 * (c.get("price") or 0))
                                     for c in rep.get("cards") or [] if c.get("channel") == "BID"},
                "note": "游戏规则：每回合个人选购只能买 1 条；我是某条线索最高价时不能竞拍别的"}
    if point == "preempt":
        return {"note": f"规则算出扣掉抢拍费后没有利润空间时，confidence ≥ {PREEMPT_CONF} 才放行"}
    return {}


# ---------------------------------------------------------------------------
# 局面 → 精简 JSON
# ---------------------------------------------------------------------------
def build_context(point: str, rep: dict, extra: dict | None = None) -> dict:
    e = rep.get("estimate") or {}
    rs = rep.get("reason") or {}
    ctx = {
        "point": point,
        "session": rep.get("session"),
        "round": rs.get("round"),
        "role": rs.get("role"),
        "role_src": rep.get("role_src"),
        "opponents": rep.get("opponents"),
        "preempt_seen": rep.get("preempt"),
        "ref_range": rep.get("ref"),
        # 按读到的块自己算的参考估值；游戏区间落在我们区间里 = ok（板上有尺寸/品质未知的格子时游戏区间本来就更窄，exact=false 不算读错）；
        # ok=false（游戏下限比我们低或上限比我们高）才说明读屏多读/读错了块
        "ref_check": rep.get("ref_check"),
        "board": {"blocks": (rep.get("board") or {}).get("blocks"), "quality_counts": rs.get("board_q"),
                  # 只知轮廓或只知品类、品质未知的块（灰块、灰色虚线小格）：不计入 quality_counts，块数比品质合计多是正常的
                  "unknown_quality_blocks": max(0, ((rep.get("board") or {}).get("blocks") or 0) - sum((rs.get("board_q") or {}).values())),
                  "black_cells": rs.get("black"), "categories": (rep.get("board") or {}).get("cats"),
                  "identified_items": [i.get("note") for i in rep.get("items") or []][:8]},
        "known_clues": rep.get("got_clues"),
        "estimate": {k: e.get(k) for k in ("mean", "p10", "p30", "p50", "p70", "p90", "cap")},
        # 单格公式还没校准时数字很离谱（12-05 晚：公式 96 万 / 58 万 vs 估值 20 万），LLM 会当成「读屏可疑」不敢抢拍：没校准就不给
        "formula_check": ({k: (rep.get("formula") or {}).get(k) for k in ("estimate", "calibrated", "gap", "warn")}
                          if (rep.get("formula") or {}).get("calibrated") else None),
        "estimate_fallback": rep.get("fallback"),
    }
    if point == "clue":
        ctx["cards"] = [{"card": c["i"] + 1, "channel": c.get("channel"), "star": c.get("star"), "price": c.get("price"),
                         "status": c.get("status"), "text": c.get("text") or c.get("ocr"), "leader": c.get("leader")}
                        for c in rep.get("cards") or []]
        ctx["clue_rank"] = rep.get("clue_rank")
        ctx["rule_plan"] = rep.get("clue_plan")
        ctx["bid_leading"] = rep.get("bid_leading")
    if point == "final":
        ctx["final"] = rep.get("final")
        ctx["rule_advice"] = rep.get("advice")
    ctx["limits"] = limits(point, rep)
    # 12-07 用户决定：跨局数据只给本地模型（估值校正、beta 自动调整都已经用上了），LLM 只看本局 + 本地模型的输出。
    # 原因：LLM 看到「最近 5 局估高了」就临时把上限压低，和本地校正重复扣、而且每次回答都不一样
    # （12-07 00:21 叶瞬光 722 万的盒子 30 秒里改了 8 次上限，5 次出价用完没拿到）。想恢复把 RECENT_GAMES 改成 True。
    if not RECENT_GAMES:
        if extra:
            ctx.update(extra)
        return ctx
    try:                       # 本场次最近 5 局：盲盒真值、成交价、我们当时的上限、真值落在估值的哪个分位
        from settle_log import load
        from engine import Prior
        beta = Prior.for_session(rep.get("session") or "大众").beta
        # 估值参数换过（12-06 校准）之前的局，当时的上限和分位不能说明现在的估值偏不偏：只给真值和成交价
        ctx["recent_games"] = [{"box_value": r.get("box_value"), "paid": r.get("price"),
                                **({"our_cap": (r.get("est") or {}).get("cap"), "truth_q": (r.get("est") or {}).get("truth_q")}
                                   if (r.get("est") or {}).get("beta") == beta else {"note": "校准前的局"})}
                               for r in load(rep.get("session") or "大众")[-5:]]
    except Exception:       # noqa: BLE001
        pass
    if extra:
        ctx.update(extra)
    return ctx


# ---------------------------------------------------------------------------
# 硬约束：模型说什么都不能越过这些
# ---------------------------------------------------------------------------
def guard(point: str, out: dict, rep: dict, extra: dict | None = None) -> dict:
    extra = extra or {}
    out = dict(out)
    notes = []
    if point == "clue":
        cards = {c["i"] + 1: c for c in rep.get("cards") or []}
        act, k = out.get("action"), out.get("card")
        if act in ("buy", "bid"):
            c = cards.get(k)
            if not c or c.get("status") != "offer":
                notes.append(f"卡 {k} 不可买，改为不买")
                out.update(action="skip", card=None)
            elif (act == "buy") != (c.get("channel") == "BUY"):
                notes.append(f"卡 {k} 是 {c.get('channel')}，动作改为 {'buy' if c.get('channel') == 'BUY' else 'bid'}")
                out["action"] = "buy" if c.get("channel") == "BUY" else "bid"
            if out["action"] == "bid":
                rule_mx = (rep.get("clue_plan") or {}).get("max_bid") or 0
                lim = max(int(rule_mx * CLUE_BID_X), 2 * ((c or {}).get("price") or 0))     # 最多到规则估价的 3 倍
                mx = out.get("max_bid") or (c or {}).get("price")
                if mx and mx > lim:
                    notes.append(f"最多出价 {mx:,} 超过规则估价 {CLUE_BID_X:g} 倍，压到 {lim:,}")
                    mx = lim
                out["max_bid"] = mx
            if out["action"] == "buy" and (rep.get("clue_plan") or {}).get("action") == "done":
                notes.append("本回合个人选购已经买过（每回合 1 条）：改为不买")
                out.update(action="skip", card=None)
            if out["action"] == "bid" and rep.get("bid_leading"):
                notes.append("我已是某条线索的最高价，规则不允许竞拍别的：改为 hold")
                out.update(action="hold")
    elif point == "final":
        f = rep.get("final") or {}
        adv = rep.get("advice") or {}
        walk0 = adv.get("walkaway")
        walk = final_ceiling(rep, out.get("confidence"))      # 有把握时可以超过放手价一点
        wname = "放手价" if walk == walk0 else f"上限（放手价 {walk0:,} 的 {1 + WALK_OVER:.0%}，不超过 P90）"
        step = (extra.get("steps") or (20_000, 100_000))[0]
        cur = max(f.get("bids") or [0])
        mx = out.get("max_bid")
        if isinstance(mx, int) and walk and mx > walk:
            notes.append(f"最多跟到 {mx:,} 超过{wname} {walk:,}，压到 {walk:,}")
            out["max_bid"] = mx = walk
        if out.get("action") == "bid":
            t = out.get("target")
            if isinstance(t, int) and t <= cur and isinstance(mx, int) and cur + step <= mx:
                notes.append(f"出价 {t:,} 已被超过（现在 {cur:,}），还没到最多跟到的 {mx:,}：改为最低出价跟一手")
                t = out["target"] = cur + step
            if not isinstance(t, int) or t <= cur:
                notes.append(f"出价 {t} 不高于当前最高价 {cur:,}，改为停手")
                out.update(action="stop", target=None)
            else:
                if walk and t > walk:
                    notes.append(f"出价 {t:,} 超过{wname} {walk:,}，压到 {walk:,}")
                    t = walk
                t = t // step * step
                if t <= cur:
                    out.update(action="stop", target=None)
                    notes.append("压到上限后已不高于当前最高价：停手")
                else:
                    out["target"] = t
        if f.get("my_row") == 0 and cur > 0 and out.get("action") == "bid":
            out.update(action="hold", target=None)
            notes.append("我已是最高价：不动")
    elif point == "preempt":
        if (out.get("preempt") and extra.get("rule_preempt", {}).get("margin", 1) <= 0
                and (out.get("confidence") or 0) < PREEMPT_CONF):
            out["preempt"] = False
            notes.append(f"规则算出扣掉抢拍费后没有利润空间，且把握不到 {PREEMPT_CONF}：不抢拍")
    if notes:
        out["guard"] = notes
    return out


# ---------------------------------------------------------------------------
# 调用
# ---------------------------------------------------------------------------
class Advisor:
    def __init__(self, model=None, effort="low", timeout=12.0, provider=None, base_url=None):
        env = load_env()
        self.model = model or env.get("MODEL") or "claude-opus-5-5"
        self.provider = resolve_provider(provider, self.model, env)
        self.effort, self.timeout = effort, float(timeout)
        self._key, self._base = _creds(self.provider, base_url)     # 助手窗口里填的优先，没填用 .env
        self.fmt_level = 0          # openai：0 json_schema → 1 json_object → 2 只靠提示；anthropic：0 结构化 → 2 只靠提示
        if self.provider == "anthropic":
            import anthropic
            kw = {}
            if self._key:
                kw["api_key"] = self._key
            if self._base:
                kw["base_url"] = self._base
            self.client = anthropic.Anthropic(timeout=self.timeout, max_retries=0, **kw)
        else:
            if not self._key:
                raise RuntimeError(".env 里没有 API_KEY（OpenAI 兼容接口需要）")
            base = (self._base or "https://api.openai.com/v1").rstrip("/")
            self.url = base if base.endswith("/chat/completions") else base + "/chat/completions"

    def ask(self, point: str, rep: dict, extra: dict | None = None) -> dict:
        """同步调用。返回 {"ok", "decision"(已夹过硬约束), "raw", "ms", "usage"} 或 {"ok": False, "error"}。"""
        t = time.perf_counter()
        ctx = build_context(point, rep, extra)
        user = QUESTION[point] + "\n\n局面：\n" + json.dumps(ctx, ensure_ascii=False, default=str)
        try:
            text, usage, model = (self._anthropic if self.provider == "anthropic" else self._openai)(point, user)
        except _Refused as e:
            return {"ok": False, "error": str(e), "ms": round((time.perf_counter() - t) * 1000)}
        except Exception as e:      # noqa: BLE001  超时 / 网络 / 凭据：调用方用规则结果
            return {"ok": False, "error": f"{type(e).__name__}: {_redact(str(e))[:200]}",
                    "ms": round((time.perf_counter() - t) * 1000)}
        ms = round((time.perf_counter() - t) * 1000)
        try:
            raw = _coerce(point, _parse_json(text))
        except ValueError as e:
            return {"ok": False, "error": f"输出不是 JSON：{str(e)[:120]}", "ms": ms}
        out = {"ok": True, "point": point, "decision": guard(point, raw, rep, extra), "raw": raw, "ms": ms,
               "usage": usage, "model": model, "provider": self.provider}
        _log({"point": point, "ctx": ctx, **out})
        return out

    # ---------------- Claude API ----------------
    def _anthropic(self, point, user):
        import anthropic
        if self.fmt_level == 0:
            kw = {}
            if self.model in FALLBACK_MODELS:      # 拒答时服务端换模型重答；Haiku 等不支持就不传
                kw = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
            try:
                resp = self.client.beta.messages.create(
                    model=self.model, max_tokens=4000,
                    system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
                    messages=[{"role": "user", "content": user}],
                    output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": SCHEMAS[point]}},
                    **kw)
            except (anthropic.BadRequestError, anthropic.NotFoundError, anthropic.UnprocessableEntityError):
                # 中转 / 兼容接口不认 beta、effort 或结构化输出：以后都用最朴素的请求
                self.fmt_level = 2
                return self._anthropic(point, user)
        else:
            resp = self.client.messages.create(
                model=self.model, max_tokens=4000,
                system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": user + _schema_hint(point)}])
        if resp.stop_reason == "refusal":
            raise _Refused("模型拒答")
        text = next((b.text for b in resp.content if b.type == "text"), "")
        u = resp.usage
        usage = {"in": u.input_tokens, "out": u.output_tokens,
                 "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
                 "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0}
        return text, usage, resp.model

    # ---------------- OpenAI 兼容 ----------------
    def _openai(self, point, user):
        import urllib.error
        import urllib.request
        while True:
            body = {"model": self.model,
                    "messages": [{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": user + ("" if self.fmt_level == 0 else _schema_hint(point))}]}
            if self.fmt_level == 0:
                body["response_format"] = {"type": "json_schema",
                                           "json_schema": {"name": f"zzz_{point}", "schema": SCHEMAS[point], "strict": True}}
            elif self.fmt_level == 1:
                body["response_format"] = {"type": "json_object"}
            req = urllib.request.Request(self.url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"), method="POST",
                                         headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                msg = _redact(e.read().decode("utf-8", "replace"))[:200]
                if e.code in (400, 422) and self.fmt_level < 2:
                    self.fmt_level += 1           # 不支持这种输出格式：降一级重试（记住，下次直接用）
                    continue
                raise RuntimeError(f"HTTP {e.code}：{msg}") from None
        ch = (data.get("choices") or [{}])[0]
        m = ch.get("message") or {}
        if m.get("refusal"):
            raise _Refused(f"模型拒答：{m['refusal'][:80]}")
        text = m.get("content") or ""
        if isinstance(text, list):          # 少数网关返回分段内容
            text = "".join(x.get("text", "") for x in text if isinstance(x, dict))
        u = data.get("usage") or {}
        cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens") or u.get("prompt_cache_hit_tokens") or 0)
        usage = {"in": u.get("prompt_tokens"), "out": u.get("completion_tokens"), "cache_read": cached}
        return text, usage, data.get("model") or self.model


class _Refused(Exception):
    pass


def _redact(s: str) -> str:
    """错误信息里万一回显了 key，抹掉。"""
    import re
    return re.sub(r"(sk-[A-Za-z0-9_\-]{6})[A-Za-z0-9_\-]+", r"\1…", s or "")


def _log(d):
    try:
        LOG_DIR.mkdir(exist_ok=True)
        with open(LOG_DIR / f"llm_{time.strftime('%Y%m%d')}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%H:%M:%S"), **d}, ensure_ascii=False, default=str) + "\n")
    except Exception:
        pass


class AsyncAdvisor:
    """后台调用：同一决策点同一局面只问一次；新局面来了旧的结果作废。"""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.adv = None
        self.error = None
        self.pool = ThreadPoolExecutor(max_workers=3)
        self.lock = threading.Lock()
        self.jobs = {}       # point -> (key, submitted_at, future)
        self.last_done = {}  # point -> (key, 结果)：最近一次成功的回答（局面已经变了也留着，最终拍卖抢节奏时可以沿用）

    def _advisor(self):
        if self.adv is None:
            self.adv = Advisor(self.cfg.get("model") or None, self.cfg.get("effort", "low"),
                               self.cfg.get("timeout", 12), self.cfg.get("provider") or None, self.cfg.get("base_url") or None)
        return self.adv

    def submit(self, point, key, rep, extra=None):
        with self.lock:
            j = self.jobs.get(point)
            if j and j[0] == key:
                return
            try:
                adv = self._advisor()
            except Exception as e:      # noqa: BLE001  没装 anthropic / 没凭据
                self.error = repr(e)
                return
            fut = self.pool.submit(adv.ask, point, rep, extra)
            self.jobs[point] = (key, time.time(), fut)

        def _keep(f, point=point, key=key):
            try:
                r = f.result()
            except Exception:       # noqa: BLE001
                return
            if r.get("ok"):
                self.last_done[point] = (key, r)
        fut.add_done_callback(_keep)

    def result(self, point, key):
        """返回 (状态, 结果)。状态：none（没问）/ pending / done / failed / timeout。"""
        with self.lock:
            j = self.jobs.get(point)
        if not j or j[0] != key:
            return "none", None
        _, t0, fut = j
        if not fut.done():
            return ("timeout" if time.time() - t0 > float(self.cfg.get("timeout", 12)) + 1 else "pending"), None
        r = fut.result()
        return ("done" if r.get("ok") else "failed"), r


if __name__ == "__main__":
    # python llm_advisor.py 局面.json [clue|preempt|final]：用读屏日志里的一条 rep 试一次
    rep = json.loads(Path(sys.argv[1]).read_text("utf-8"))
    point = sys.argv[2] if len(sys.argv) > 2 else ("final" if rep.get("phase") == "final" else "clue")
    a = Advisor(sys.argv[3] if len(sys.argv) > 3 else None, provider=sys.argv[4] if len(sys.argv) > 4 else None)
    print("provider:", a.provider, "model:", a.model)
    r = a.ask(point, rep)
    print(json.dumps(r, ensure_ascii=False, indent=1))
