# -*- coding: utf-8 -*-
"""拍卖大亨 MCP 服务（stdio）：把读屏状态、估值、规则建议和点击动作暴露成工具，给 Claude Code / Claude Desktop 等 agent 调用。

注册到 Claude Code（在项目根目录 zzz拍卖 下运行一次）：
    claude mcp add zzz-auction -- "<项目>\\.venv\\Scripts\\python.exe" "<项目>\\catalog\\mcp_server.py"
其它客户端（Claude Desktop、Cursor、Codex 等）和完整步骤见项目根目录 AGENT_MCP_SETUP.md。

状态来源：助手窗口（gui_auto.py）开着并在读屏时，它每帧把局面写到 实测日志\\state_latest.json，这里直接读（最新、不重复占 CPU）；
没开时这里自己抓一帧跑一遍读屏（首次要加载 OCR 模型，约几秒）。
点击动作和助手窗口共用 actions.py 的安全设计：总开关 auto_config.json 的 mode（off/dry/confirm/auto）、每类动作开关、紧急停止热键、
点之前重新核对画面。agent 只能把总开关调低（off/dry），调高要你在助手窗口或 auto_config.json 里改。
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mcp.server.mcpserver import MCPServer, Image   # noqa: E402

import actions                                      # noqa: E402
from actions import Executor, plan_clue, plan_final, plan_preempt, Plan, Step   # noqa: E402

STATE_FILE = HERE.parent / "实测日志" / "state_latest.json"

server = MCPServer(
    name="zzz-auction",
    instructions=(
        "绝区零「拍卖大亨」读屏助手。先 get_state 看局面（阶段、板面、线索卡、估值分布、规则建议），需要时 screenshot 看画面。"
        "决策点：线索阶段选线索/是否提前竞拍，最终拍卖出价。用 do_action 执行点击（会按用户设定的总开关和安全检查拒绝或执行）。"
        "助手窗口的「决策」选了「外部 agent（MCP）」时，决策点交给你：用 wait_for_turn 等下一个决策点，"
        "然后 do_action 做动作，或 do_action(kind='pass') 表示这一步不动；约 20 秒内没动静助手会按规则自己做。"
        "总开关是 confirm 时必须先问用户再传 confirm=true。不确定时不要点。"
        "盯自动循环：monitor 看健康状况，wait_for_problem 阻塞到出问题或打完一局；卡住时 screenshot 看画面，"
        "用 click（按钮名或 1280×720 坐标）接手点一下，循环停了用 loop_control('start') 接着打。"),
)

_lock = threading.Lock()
_pl = None
_grab = None
_ex = None
_last = {"rep": None, "frame": None, "t": 0.0}


def _executor():
    global _ex
    if _ex is None:
        _ex = Executor(frame_fn=_frame_fn, ocr_fn=_ocr_fn, hotkey=False)
    _ex.reload()
    return _ex


def _grabber():
    global _grab
    if _grab is None:
        from capture import Grabber
        _grab = Grabber()
    return _grab


def _frame_fn():
    img, _ = _grabber().grab(refind=True)
    return img, time.time()


def _pipeline():
    global _pl
    if _pl is None:
        from live import Pipeline
        cfg = actions.load_config()
        _pl = Pipeline((cfg.get("loop") or {}).get("session"), cloud=False)
        _pl.auto_log = False
    return _pl


def _ocr_fn(crops):
    return _pipeline().ocr.read_many(crops)


def _strip(rep):
    if not rep:
        return rep
    rep = {k: v for k, v in rep.items() if not k.startswith("_") and k not in ("ocr",)}
    return rep


def _state(fresh=False):
    """返回 (rep, 来源)。"""
    if not fresh and STATE_FILE.exists():
        try:
            d = json.loads(STATE_FILE.read_text("utf-8"))
            if time.time() - d.get("_t", 0) < 3:
                return d, "助手窗口（实时）"
        except Exception:
            pass
    with _lock:
        img, _ = _frame_fn()
        if img is None:
            return None, "没抓到游戏画面"
        from live import safe_step
        rep = safe_step(_pipeline(), img, force=True)
        _last.update(rep=rep, frame=img, t=time.time())
        return rep, "MCP 自己读屏"


@server.tool()
def get_state(fresh: bool = False) -> str:
    """读当前游戏局面（JSON）：阶段 phase（lobby/round/final/settle/other）、回合、板面、线索卡 cards（i 从 0 开始，status=offer 可买）、
    已知线索、估值分布 estimate（E/P10~P90/cap 出价上限）、规则建议（clue_plan / advice）、自动操作开关状态。
    fresh=true 时不用助手窗口的缓存，自己重新抓一帧（约 0.3~3 秒）。"""
    rep, src = _state(fresh)
    ex = _executor()
    from autoloop import screen_state
    out = {"source": src, "state": _strip(rep), "auto": ex.status()}
    if rep is None or rep.get("phase") in (None, "other"):
        try:
            out["screen"] = screen_state(_frame_fn()[0])
        except Exception:
            pass
    return json.dumps(out, ensure_ascii=False, default=str)


@server.tool()
def screenshot() -> Image:
    """游戏窗口当前画面（缩到 1280×720 的 PNG）。坐标系和 do_action 用的基准一致。"""
    import cv2
    from layout import fit_169
    img, _ = _frame_fn()
    if img is None:
        raise RuntimeError("没抓到游戏画面（游戏要窗口化或无边框）")
    x0, y0, w, h = fit_169(img.shape[1], img.shape[0])
    small = cv2.resize(img[y0:y0 + h, x0:x0 + w], (1280, 720), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", small)
    return Image(data=buf.tobytes(), format="png")


@server.tool()
def rule_advice() -> str:
    """规则引擎此刻的建议（不点击）：线索阶段的买/竞拍/不买和排序、提前竞拍判断、最终拍卖出价，以及按建议会点哪些按钮。"""
    rep, src = _state()
    if not rep:
        return json.dumps({"error": src}, ensure_ascii=False)
    out = {"phase": rep.get("phase"), "source": src}
    if rep.get("phase") == "round":
        out["clue_plan"] = rep.get("clue_plan")
        out["clue_rank"] = rep.get("clue_rank")
        p = plan_clue(rep, rep.get("clue_plan"))
        out["would_click"] = p.brief() if p else None
        try:
            out["preempt"] = _preempt_rule(rep)
        except Exception as e:      # noqa: BLE001
            out["preempt"] = {"error": repr(e)}
    elif rep.get("phase") == "final":
        out["advice"] = rep.get("advice")
        p = _final_plan(rep, rep.get("advice"))
        out["would_click"] = p.brief() if p else None
    return json.dumps(out, ensure_ascii=False, default=str)


PREEMPT_COST = {"大众": {2: 30_000, 3: 20_000, 4: 10_000}, "新贵": {2: 150_000, 3: 100_000, 4: 50_000}}


def _preempt_rule(rep):
    from decision import preempt_advice
    rnd = (rep.get("reason") or {}).get("round")
    cost = (PREEMPT_COST.get(rep.get("session") or "大众") or {}).get(rnd)
    if _pl is None or _pl.trk.last_res is None:
        return {"preempt": False, "reason": "MCP 这边没有估值样本（助手窗口在跑时以窗口为准）", "cost": cost}
    if cost is None:
        return {"preempt": False, "reason": "这个场次/回合的抢拍费没标定", "cost": None}
    r = preempt_advice(_pl.trk.last_res, rnd, rep.get("opponents") or [], (rep.get("reason") or {}).get("role"),
                       cost, _pl.trk.min_bid or 0, 0.3)
    return {**r, "cost": cost}


def _final_plan(rep, decision):
    from decision import STEPS
    fs = (rep.get("final") or {}).get("steps")
    steps = STEPS.get(rep.get("session") or "大众") or (tuple(fs) if fs else None)   # 新贵场：读屏从加价按钮上读的
    if not steps:
        return None
    walk = (rep.get("advice") or {}).get("walkaway")
    return plan_final(rep, decision, steps, walk, source="MCP")


_turn = {"key": None}


def _turn_key(rep):
    """决策点的身份：同一个 key = 同一个局面，不用重新决定。"""
    ph = (rep or {}).get("phase")
    if ph == "round":
        cards = tuple((c.get("i"), c.get("text"), c.get("price"), c.get("leader"), c.get("status")) for c in rep.get("cards") or [])
        return ("round", (rep.get("reason") or {}).get("round"), cards)
    if ph == "final":
        f = rep.get("final") or {}
        return ("final", tuple(f.get("bids") or []), f.get("bids_left"), f.get("my_row"))
    return None


@server.tool()
def wait_for_turn(timeout_s: int = 60) -> str:
    """等到下一个「需要做决定」的局面（新回合 / 线索卡或领先者变了 / 最终拍卖出价变了）再返回，内容同 get_state。
    超时返回 {"timeout": true, "phase": 当前阶段}。用来写「等一步 → 决定 → do_action」的循环，免得反复轮询。"""
    t_end = time.time() + max(1, min(int(timeout_s), 300))
    rep = None
    while time.time() < t_end:
        rep, src = _state()
        k = _turn_key(rep)
        if k is not None and k != _turn["key"]:
            _turn["key"] = k
            return get_state()
        time.sleep(0.5)
    return json.dumps({"timeout": True, "phase": (rep or {}).get("phase")}, ensure_ascii=False)


@server.tool()
def do_action(kind: str, card: int | None = None, target: int | None = None, max_bid: int | None = None,
              confirm: bool = False, point: str | None = None) -> str:
    """执行一个游戏动作（按用户的总开关和安全检查，可能被拒绝）。
    kind：
      buy_clue   买线索，card=1~3（第几张卡，从上往下）
      bid_clue   线索竞拍，card=1~3，max_bid=最多出到多少（当前价超过就不点）
      final_bid  最终拍卖出价，target=金额（自动按 ±按钮调到 target，OCR 核对后按确认；不会超过规则放手价）
      preempt    提前竞拍
      match / ready / next   自动循环：开始匹配 / 匹配成功点准备 / 结算点下一步
      pass       这一步不操作（point=clue/preempt/final，不填按当前阶段）：助手窗口就不再等你、也不按规则替你点
    总开关为 confirm 时要先问用户，用户同意后再用 confirm=true 调用。"""
    req = {"kind": kind, "card": card, "target": target, "max_bid": max_bid, "confirm": confirm, "point": point}
    # 助手窗口开着就一律交给它执行：一个执行器、一份「已执行」记录，它也知道 agent 已经处理过这一步。
    # 游戏是管理员进程时更是只能这样（本服务由 Claude 桌面版启动，不是管理员，系统会拦下点击）。
    r = actions.forward_to_gui(req)
    if r is not None:
        return json.dumps({**r, "via": "助手窗口"}, ensure_ascii=False, default=str)
    if kind == "pass":
        return json.dumps({"ok": True, "msg": "助手窗口没开，不用通知；这一步不操作"}, ensure_ascii=False)
    if actions.need_elevation():
        return json.dumps({"ok": False, "msg": "游戏以管理员身份运行，MCP 服务点不动；请先双击 启动助手_自动.bat"
                           "（它以管理员运行并替 MCP 执行点击），或以管理员身份运行 Claude 桌面版"}, ensure_ascii=False)
    ex = _executor()
    rep, src = (None, "") if kind in ("match", "ready", "next") else _state(fresh=True)
    p, why = actions.plan_request(rep, kind, card, target, max_bid, (ex.cfg.get("loop") or {}).get("session", "大众"),
                                  game_tag=f"mcp{id(_pl.trk) if _pl else 0}")
    if p is None:
        return json.dumps({"ok": False, "msg": why or src}, ensure_ascii=False)
    r = ex.execute(p, game_tag=p.key.split("|")[0], session=(rep or {}).get("session"), rep_frame=_last.get("frame"),
                   confirmed=confirm)
    return json.dumps({**r, "plan": p.brief()}, ensure_ascii=False, default=str)


# ---------------------------------------------------------------------------
# 监控自动循环 + 接手卡住的界面
# ---------------------------------------------------------------------------
_mon = {"seen_lines": set(), "games": None, "sig": None}
WARN_WORDS = ("✗", "出错", "没执行", "失败", "没认出", "aborted", "emergency_stop", "⚠", "紧急停止")


def _read_monitor():
    try:
        d = json.loads(actions.MONITOR_FILE.read_text("utf-8"))
    except Exception:
        return None
    d["age_s"] = round(time.time() - d.get("_t", 0), 1)
    return d


def _problems(d, new_lines=()):
    """从助手窗口的监控快照里挑出要人（或 agent）看的问题。"""
    out = []
    if d is None:
        return [{"kind": "no_gui", "msg": "没有助手窗口的监控数据：先双击 启动助手_自动.bat（新版才写 monitor_latest.json）"}]
    if d["age_s"] > 6:
        out.append({"kind": "gui_stale", "msg": f"助手窗口 {d['age_s']:.0f} 秒没更新监控（窗口关了或界面卡住了）"})
        return out
    lp, au = d.get("loop") or {}, d.get("auto") or {}
    if au.get("stopped"):
        out.append({"kind": "emergency_stop", "msg": f"已紧急停止：{au.get('stop_reason')}"})
    st = lp.get("status") or ""
    if not lp.get("running") and "停止" in st and "已打满" not in st and "手动停止" not in st:
        out.append({"kind": "loop_stopped", "msg": f"自动循环停了：{st}"})
    if lp.get("running"):
        scr, dw = lp.get("screen"), lp.get("screen_dwell_s") or 0
        if scr in ("other", "none", None) and dw > 20:
            out.append({"kind": "unknown_screen", "msg": f"{dw:.0f} 秒没认出画面（循环 {90 if lp.get('in_game') else 25} 秒后会自己停）"})
        elif scr == "popup" and dw > 15:
            out.append({"kind": "popup_stuck", "msg": f"弹窗 {dw:.0f} 秒没关掉"})
        elif scr == "settle" and dw > 110:
            out.append({"kind": "settle_stuck", "msg": f"结算界面停了 {dw:.0f} 秒"})
        elif scr == "stash" and dw > 20:
            out.append({"kind": "stash_stuck", "msg": f"研究站仓库弹窗停了 {dw:.0f} 秒"})
        elif scr == "match_found" and dw > 30:
            out.append({"kind": "ready_stuck", "msg": f"匹配成功弹窗停了 {dw:.0f} 秒"})
        elif scr == "lobby" and dw > 300:
            out.append({"kind": "lobby_long", "msg": f"在大厅 {dw:.0f} 秒（{st}）"})
        if not d.get("reading"):
            out.append({"kind": "not_reading", "msg": "自动循环在跑但读屏没开"})
        elif (d.get("last_rep_age_s") or 0) > 10 and lp.get("in_game"):
            out.append({"kind": "reading_frozen", "msg": f"对局中读屏 {d['last_rep_age_s']:.0f} 秒没出结果"})
    for ln in new_lines:
        if any(w in ln for w in WARN_WORDS):
            out.append({"kind": "log", "msg": ln})
    return out


def _new_lines(d, mark=True):
    lines = list((d or {}).get("log") or [])
    new = [ln for ln in lines if ln not in _mon["seen_lines"]]
    if mark:
        _mon["seen_lines"].update(lines)
        if len(_mon["seen_lines"]) > 2000:
            _mon["seen_lines"] = set(lines)
    return list(reversed(new))          # 日志框最新在上；这里按时间顺序


def _recent_actions(n=8):
    p = actions.LOG_DIR / f"actions_{time.strftime('%Y%m%d')}.jsonl"
    try:
        rows = p.read_text("utf-8").splitlines()[-200:]
    except Exception:
        return []
    out = []
    for r in rows:
        try:
            e = json.loads(r)
        except Exception:
            continue
        out.append({k: e.get(k) for k in ("time", "event", "kind", "desc", "msg", "source") if e.get(k) is not None})
    return out[-n:]


@server.tool()
def monitor(log_lines: int = 20) -> str:
    """自动循环的健康状况（需要助手窗口开着）：循环状态和局数、当前界面和停留秒数、读屏是否在跑、开关/紧急停止、
    当前决策文字、最近的操作日志和动作记录，以及挑出来的问题 problems（卡在未知画面、弹窗不关、循环停了、动作被拒……）。"""
    d = _read_monitor()
    lines = list((d or {}).get("log") or [])[:max(0, int(log_lines))]
    out = {"problems": _problems(d, _new_lines(d, mark=False))}
    if d:
        out.update({k: d.get(k) for k in ("time", "age_s", "loop", "reading", "last_rep_age_s", "phase", "game_no",
                                          "decision_text", "auto")})
    out["log"] = lines
    out["recent_actions"] = _recent_actions()
    return json.dumps(out, ensure_ascii=False, default=str)


@server.tool()
def wait_for_problem(timeout_s: int = 300, on_game_end: bool = True) -> str:
    """阻塞等待，直到自动循环出现问题（同 monitor 的 problems，且和上次报过的不一样），或（on_game_end=true 时）又打完一局，
    或超时。返回 {"event": "problem"/"game_end"/"timeout", ...监控快照}。实时盯循环用：wait → 看问题 → screenshot → 必要时 click 接手。"""
    t_end = time.time() + max(5, min(int(timeout_s), 1800))
    d = _read_monitor()
    _new_lines(d)                       # 之前的日志不算新问题
    if _mon["games"] is None and d:
        _mon["games"] = (d.get("loop") or {}).get("games_done")
    while time.time() < t_end:
        d = _read_monitor()
        probs = _problems(d, _new_lines(d))
        sig = tuple(sorted((p["kind"], p["msg"] if p["kind"] == "log" else "") for p in probs))
        if probs and sig != _mon["sig"]:
            _mon["sig"] = sig
            return json.dumps({"event": "problem", "problems": probs, **({"loop": d.get("loop"), "phase": d.get("phase"),
                               "decision_text": d.get("decision_text")} if d else {})}, ensure_ascii=False, default=str)
        if not probs:
            _mon["sig"] = None
        g = ((d or {}).get("loop") or {}).get("games_done")
        if on_game_end and g is not None and _mon["games"] is not None and g > _mon["games"]:
            _mon["games"] = g
            return json.dumps({"event": "game_end", "games_done": g, "loop": d.get("loop"),
                               "recent_actions": _recent_actions(12)}, ensure_ascii=False, default=str)
        if g is not None and (_mon["games"] is None or g < _mon["games"]):
            _mon["games"] = g           # 循环重开，计数归零
        time.sleep(1.0)
    d = _read_monitor()
    return json.dumps({"event": "timeout", "loop": (d or {}).get("loop"), "phase": (d or {}).get("phase")},
                      ensure_ascii=False, default=str)


@server.tool()
def click(x: int | None = None, y: int | None = None, name: str | None = None, why: str = "",
          confirm: bool = False) -> str:
    """接手卡住的界面：点一下。给按钮名 name（actions.TARGETS 里的，如 dismiss / settle_next / stash_next / match_ready /
    role_close / continue），或基准坐标 x、y（1280×720，和 screenshot 一样的坐标系）。经助手窗口（管理员）执行，
    遵守总开关（off 不点、dry 只演练）、紧急停止和「MCP 接手点击」开关。局内买线索/竞价/抢拍/出价按钮附近一律拒绝，
    那些用 do_action。先 screenshot 看清楚再点；点完再 screenshot 确认。总开关是 confirm 时要先问用户再传 confirm=true。"""
    r = actions.forward_to_gui({"kind": "click", "x": x, "y": y, "name": name, "why": why, "confirm": confirm})
    if r is None:
        return json.dumps({"ok": False, "msg": "连不上助手窗口：接手点击要经它执行（游戏是管理员进程）。先双击 启动助手_自动.bat"},
                          ensure_ascii=False)
    return json.dumps(r, ensure_ascii=False, default=str)


@server.tool()
def loop_control(action: str, role: str | None = None, max_games: int | None = None, session: str | None = None) -> str:
    """自动循环开关：stop 随时可以；start 只在用户已把总开关设为「自动点」、且没有紧急停止时可以（局数计数从 0 重算）。
    start 可带 role（这一轮选哪个角色，如 星见雅 / 推荐 / 不换）、session（大众 / 新贵 / 富豪）和 max_games（打几局就停）。
    接手解决了卡住的界面、循环因此停下后，用 start 让它接着打。"""
    r = actions.forward_to_gui({"kind": "loop", "action": action, "role": role, "max_games": max_games, "session": session})
    if r is None:
        return json.dumps({"ok": False, "msg": "连不上助手窗口"}, ensure_ascii=False)
    return json.dumps(r, ensure_ascii=False, default=str)


@server.tool()
def ask_llm(point: str) -> str:
    """让 Claude API（llm_advisor.py，凭据读项目根 .env）对当前局面给决定。point：clue / preempt / final。
    你自己就是 agent 时一般不需要它；用于对照直接 API 路线的输出。"""
    rep, src = _state()
    if not rep:
        return json.dumps({"error": src}, ensure_ascii=False)
    from llm_advisor import Advisor
    llm = actions.load_config().get("llm") or {}
    r = Advisor(llm.get("model") or None, llm.get("effort", "low"), llm.get("timeout", 12),
                llm.get("provider") or None, llm.get("base_url") or None).ask(point, rep)
    return json.dumps(r, ensure_ascii=False, default=str)


@server.tool()
def auto_status() -> str:
    """自动操作开关、紧急停止状态、本局已花的线索费。"""
    return json.dumps(_executor().status(), ensure_ascii=False, default=str)


@server.tool()
def set_mode(mode: str) -> str:
    """把自动点击总开关调低：off（关闭）或 dry（演练，只画出要点哪里不真点）。调高到 confirm/auto 只能由用户在助手窗口或 auto_config.json 改。"""
    if mode not in ("off", "dry"):
        return json.dumps({"ok": False, "msg": "agent 只能调到 off 或 dry；confirm/auto 请用户自己开"}, ensure_ascii=False)
    ex = _executor()
    ex.set_mode(mode)
    return json.dumps({"ok": True, **ex.status()}, ensure_ascii=False, default=str)


@server.tool()
def emergency_stop() -> str:
    """紧急停止：之后所有点击都被拒绝，直到用户在助手窗口点「恢复」或重启本服务。"""
    ex = _executor()
    ex.emergency_stop("MCP")
    return json.dumps(ex.status(), ensure_ascii=False, default=str)


if __name__ == "__main__":
    server.run("stdio")
