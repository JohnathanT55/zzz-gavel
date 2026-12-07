# -*- coding: utf-8 -*-
"""拍卖大亨 决策模块：出价上限、溢价返还判断、5 次出价规划、买线索排序、抢拍建议。

全部基于 engine.estimate() 给出的加权样本，不再用拍脑袋系数。
规则依据（方案文档）：
  * 成交价 > 盲盒价值时，另外 3 人各得超出部分的 25%（v3.4.12 正式文本）；
  * 入场费、已买线索费、抢拍费都是沉没成本，不影响此刻的出价；
  * 最终竞拍每人只有 5 次出价，加价按钮 −2 万 / +2 万 / +10 万；
  * 线索价格：BUY 每局同价（大众 1,000 / 新贵 3,000 / 富豪 6,000）；
    BID 起拍价 大众 400+100×星、新贵 600+400×星、富豪 1,000×星，每次加价 = 起拍价。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engine import QI, QUALITIES, CATEGORIES, CAT_CANON, Result, weighted_quantile

OVERFLOW_SHARE = 0.25
STEP_SMALL, STEP_BIG = 20_000, 100_000          # 大众场按钮 -2万 / +2万 / +10万
# 最终拍卖加价按钮（小步, 大步）。富豪场取自视频；新贵场未知时由读屏从按钮文字识别后传入 steps。
STEPS = {"大众": (20_000, 100_000), "新贵": (250_000, 1_000_000), "富豪": (500_000, 2_000_000)}   # 新贵：12-06 用户手动局截图
BUY_PRICE = {"大众": 1_000, "新贵": 3_000, "富豪": 6_000}
BID_START = {"大众": (400, 100), "新贵": (600, 400), "富豪": (0, 1_000)}   # 起拍价 = a + b×星
WAITING_ROLES = {"星见雅", "蕾米埃尔", "挽昼"}       # 越往后信息越多的角色
INFO_ROLES = {"叶瞬光", "南宫羽", "妮可", "艾莲", "卡芙卡", "赛维里安"}


def clue_price(session, channel, star):
    if channel == "BUY":
        return BUY_PRICE[session]
    a, b = BID_START[session]
    return a + b * star


# ---------------------------------------------------------------------------
# 出价上限
# ---------------------------------------------------------------------------
def bid_cap(res: Result, info_edge: float = 0.0, balance: float | None = None):
    """info_edge ∈ [0,1]：我比对手多掌握的信息（0 = 与对手相当，1 = 明显更多）。
    分位数从 P30（信息相当，防赢家诅咒）线性升到 P40；再不超过期望值和余额。"""
    p = 0.30 + 0.10 * float(np.clip(info_edge, 0, 1))
    cap = min(res.q(p), res.mean)
    if balance is not None:
        cap = min(cap, balance)
    return {"cap": round(cap), "quantile": p, "E": round(res.mean)}


def _ev_win(res: Result, price):
    return float(np.sum(res.weights * (res.values - price)))


def _ev_lose(res: Result, price):
    """别人以 price 成交时我拿到的溢价返还期望。"""
    return float(np.sum(res.weights * OVERFLOW_SHARE * np.maximum(price - res.values, 0)))


def walkaway_price(res: Result):
    """自己拿下与让别人拿下（并分溢价）期望相等的价格：超过它就不该再赢。"""
    lo, hi = 0.0, float(res.q(0.999))
    for _ in range(40):
        mid = (lo + hi) / 2
        if _ev_win(res, mid) > _ev_lose(res, mid):
            lo = mid
        else:
            hi = mid
    return round(lo)


def bid_jump(cur: float, ceiling: float, bids_left: int, small: int, start: float = 0) -> int:
    """最终拍卖每人只有 5 次出价：下一手出多少。
    把「到上限的剩余空间」按剩余次数平均摊开（向下对齐小步，至少一个小步），最后一次直接报到上限。
    一点点加会被对手反复超过，次数先用完；对手越激烈（新贵）越吃亏。cur=0（还没人出价）时从 start 起算。"""
    small = int(small) or 1
    top = int(ceiling) // small * small
    base = cur if cur > 0 else max(start - small, 0)
    if top <= base:
        return int(top)
    if bids_left <= 1:
        return int(top)
    # 剩余空间按剩余次数平均摊开（四舍五入到小步），剩 1 次报上限：只要每次被超都回应，就不会因为次数用完而输。
    # 12-06 19:44 新贵卡芙卡：原来「次数 ≥3 时除以 次数+1、向下取整」，在 25 万小步下每手都只 +25 万，
    # 被对手 +25 万一路跟，出了 100→150→200→275 万，最后一手 350 万没来得及确认，628 万的盒子被 397 万拿走
    div = bids_left
    jump = max(small, int(round((top - base) / div / small)) * small)
    return int(min(base + jump, top))


def final_auction_advice(res: Result, current_price: float, i_am_leading: bool, bids_left: int,
                         info_edge: float = 0.0, p_follow: float = 0.5, balance: float | None = None,
                         steps: tuple | None = None):
    """最终竞拍每一步的建议。
    p_follow：估计「对手会跟我再加一次」的概率（用于判断是否值得抬价吃溢价返还）。"""
    step_small, step_big = steps or (STEP_SMALL, STEP_BIG)
    capd = bid_cap(res, info_edge, balance)
    cap, walk = capd["cap"], walkaway_price(res)
    out = {"cap": cap, "walkaway": walk, "E": capd["E"], "bids_left": bids_left}
    if i_am_leading:
        out.update(action="hold", reason="我是当前最高价，不用动")
        return out
    if bids_left <= 0:
        out.update(action="stop", reason="出价次数用完")
        return out
    nxt_small = current_price + step_small
    if nxt_small <= cap:
        # 一局只有 5 次出价：按剩余次数把离上限的空间摊开，最后一次直接报到上限（不一点点加）
        target = bid_jump(current_price, cap, bids_left, step_small)
        if bids_left == 1:
            reason = "最后一次出价机会：直接报到上限"
        elif target - current_price > step_small:
            reason = f"只剩 {bids_left} 次出价：离上限 {cap - current_price:,.0f}，摊开跳到 {target:,}"
        else:
            reason = f"离上限很近，小步 +{step_small:,}"
        out.update(action="bid", target=round(min(target, cap)), reason=reason,
                   ev_if_win=round(_ev_win(res, min(target, cap))))
        return out
    # 超过上限：要么放弃（吃溢价返还），要么抬价诱导对手
    gain_push = p_follow * OVERFLOW_SHARE * step_small
    loss_push = (1 - p_follow) * float(np.sum(res.weights * np.maximum(nxt_small - res.values, 0)))
    if bids_left >= 2 and gain_push > loss_push and nxt_small <= walk:
        out.update(action="push", target=round(nxt_small),
                   reason=f"抬价有正期望：对手跟价时多分 {gain_push:,.0f}，砸手里的期望损失 {loss_push:,.0f}")
    else:
        out.update(action="stop", reason="已超过上限，放手；对手若高于盒子价值，我按 25% 分溢价",
                   ev_if_others_win=round(_ev_lose(res, current_price)))
    return out


def plan_bids(res: Result, start_price: float, bids=5, info_edge=0.0):
    """开拍前给出 5 次出价的计划价位（试探 -> 推进 -> 决定性跳价 -> 封顶）。"""
    cap = bid_cap(res, info_edge)["cap"]
    if cap <= start_price:
        return {"cap": cap, "plan": [], "note": "起拍价已高于上限，建议不参与，等待分溢价"}
    room = cap - start_price
    fr = [0.35, 0.6, 0.8, 0.92, 1.0][:bids]
    plan = [round(start_price + room * f, -4) for f in fr]
    plan[-1] = cap
    return {"cap": cap, "plan": plan, "note": "前两次试探对手，第 3~4 次推进，最后一次报到上限；对手加价快于计划时跳过中间步骤"}


# ---------------------------------------------------------------------------
# 买线索：按单位花费减少的估值不确定性排序
# ---------------------------------------------------------------------------
def _stat_for(stats, c):
    k = c.get("kind")
    if k in ("count_eq",):
        return stats[f"cnt_{c['quality']}"]
    if k == "cells_eq":
        return stats[f"cells_{c['quality']}"]
    if k == "value_sum":
        return stats[f"val_{c['quality']}"]
    if k == "max_quality":
        return stats["maxq"]
    if k == "cat_mean":
        return np.nan_to_num(stats[f"catmean_{CAT_CANON.get(c['category'], c['category'])}"])
    if k == "cat_sum":
        ck = CAT_CANON.get(c['category'], c['category'])
        return np.nan_to_num(stats[f"catmean_{ck}"]) * stats[f"catcnt_{ck}"]
    if k == "cat_count":
        return stats[f"catcnt_{CAT_CANON.get(c['category'], c['category'])}"]
    if k == "size_mean":
        x = stats.get(f"sizemean_{c['cells']}")
        return None if x is None else np.nan_to_num(x)
    if k == "top_quality_cells":
        return np.where(stats["_top_cells"] >= 0, stats["_top_cells"], 0).max(1)
    if k in ("top_quality_value", "max_cells_value"):
        arr = stats["_top_vals"] if k == "top_quality_value" else stats["_big_vals"]
        return np.where(arr >= 0, arr, 0).max(1)
    return None


def _posterior_var(V, w, s, bins=12):
    """按线索答案分箱，返回观察到答案后的期望方差。"""
    if s is None:
        return None
    s = np.asarray(s, float)
    uniq = np.unique(s)
    if len(uniq) <= bins:
        keys = s
    else:
        edges = np.quantile(s, np.linspace(0, 1, bins + 1)[1:-1])
        keys = np.searchsorted(edges, s)
    ev = 0.0
    for kv in np.unique(keys):
        m = keys == kv
        wm = w[m].sum()
        if wm <= 0:
            continue
        mu = np.sum(w[m] * V[m]) / wm
        ev += np.sum(w[m] * (V[m] - mu) ** 2)
    return ev


_FIELD_W = {"outline": 0.15, "quality": 0.55, "category": 0.15, "value": 1.0}


def rank_clues(res: Result, offers: list, session: str, known_texts=(), role: str | None = None, round_no=None):
    """offers: [{"text","kind",...constraint..., "channel","star","price"?}]
    返回按「每 1,000 花费减少的标准差」排序的列表。聚合类线索精确计算；揭示类按信息量启发式估计。
    role / round_no：我方角色和当前回合。角色技能已经给了（或之后几回合会免费给）的信息不再算价值；
    只显示轮廓/品质的线索按「品质还未知的藏品占比」打折（星见雅后期、蕾米埃尔第 4 回合几乎为 0）。"""
    V, w, st = res.values, res.weights, res.stats
    var0 = float(np.sum(w * (V - res.mean) ** 2))
    n_items = float(np.sum(w * st["n"])) if st else 40.0
    n_rev = float(st.get("n_rev", 0)) if st else 0.0
    unknown_frac = min(1.0, max(0.0, 1 - n_rev / max(n_items, 1))) if st else 1.0
    if role == "蕾米埃尔" and _round_int(round_no) >= 4:
        unknown_frac = 0.0
    out = []
    for o in offers:
        price = o.get("price") or clue_price(session, o.get("channel", "BUY"), o.get("star", 3))
        if o.get("text") in known_texts:
            out.append({**o, "price": price, "std_drop": 0, "score": 0, "note": "本局已知，不必再买"})
            continue
        pv = _posterior_var(V, w, _stat_for(st, o)) if st else None
        if pv is not None:
            drop = np.sqrt(var0) - np.sqrt(max(pv, 0))
            note = "精确计算"
        else:
            nf = o.get("n", 1)
            # 轮廓/品质只对「品质还未知」的藏品有用；品类、价值对已揭示块也有用
            fw = sum(_FIELD_W.get(f, 0.1) * (unknown_frac if f in ("outline", "quality") else 1.0)
                     for f in o.get("fields", [])) or 0.2 * unknown_frac
            if o.get("kind") == "reveal_all":
                nf = n_items
            elif o.get("kind") == "reveal_cats_all":
                nf = n_items / 5 * int(o.get("n", 1))
            elif o.get("kind") in ("reveal_cat_all", "reveal_quality_all"):
                nf = n_items / 5
            frac = min(1.0, nf / max(n_items, 1) * min(fw, 1.0) * 1.5)
            drop = np.sqrt(var0) * (1 - np.sqrt(1 - frac))
            note = "启发式估计"
        factor, rnote, extra = role_clue_view(o, role, round_no, var0, n_items)
        drop = float(drop) * factor + extra
        if rnote:
            note = f"{note}；{rnote}"
        out.append({**o, "price": price, "std_drop": round(drop),
                    "score": round(drop / price * 1000, 1), "note": note})
    return sorted(out, key=lambda x: -x["score"])


# ---------------------------------------------------------------------------
# 角色技能 → 买线索：已知 / 之后免费 / 额外收益
# ---------------------------------------------------------------------------
def _round_int(r):
    return 4 if r == "final" else (r if isinstance(r, int) else 0)


def role_knowledge(role: str | None):
    """角色技能免费给的信息：{标签: 第几回合开始知道}。标签见 _clue_tags。"""
    k = {}
    if role == "星见雅":                       # 第 1/2/3 回合开始依次显示全部 C/B/A 的轮廓与品质
        for r, q in ((1, "C"), (2, "B"), (3, "A")):
            for t in ("count", "cells", "qual_all"):
                k[(t, q)] = r
    elif role == "蕾米埃尔":                   # 第 4 回合开始显示全部藏品品质
        for q in QUALITIES:
            for t in ("count", "cells", "qual_all"):
                k[(t, q)] = 4
        k[("max_quality",)] = 4
    elif role == "卡芙卡":                     # 第 1 回合知道 Z 件数
        k[("count", "Z")] = 1
    elif role == "南宫羽":                     # 第 1 回合显示珠宝饰品、收藏纪念全部轮廓
        for c in ("珠宝饰品", "收藏纪念"):
            k[("cat_outline", c)] = 1
    elif role == "艾莲":                       # 收藏纪念：第1回合件数、第2回合轮廓、第3回合品质与品类
        k[("cat_count", "收藏纪念")] = 1
        k[("cat_outline", "收藏纪念")] = 2
        k[("cat_quality", "收藏纪念")] = 3
    return k


def _clue_tags(o):
    """这条线索提供的信息，用和 role_knowledge 一样的标签表示；全部被角色覆盖时就是白买。"""
    kind, q, fields = o.get("kind"), o.get("quality"), set(o.get("fields") or [])
    cat = CAT_CANON.get(o.get("category"), o.get("category"))
    if kind == "count_eq":
        return [("count", q)]
    if kind == "cells_eq":
        return [("cells", q)]
    if kind == "max_quality":
        return [("max_quality",)]
    if kind == "reveal_quality_all" and fields <= {"outline", "quality", "category"}:
        return [("qual_all", q)] if fields <= {"outline", "quality"} else []
    if kind == "cat_count":
        return [("cat_count", cat)]
    if kind == "reveal_cat_all":
        if fields <= {"outline"}:
            return [("cat_outline", cat)]
        if fields <= {"outline", "quality", "category"}:
            return [("cat_quality", cat)]
    return []


def role_clue_view(o, role, round_no, var0=0.0, n_items=40.0):
    """返回 (价值系数, 说明, 额外的标准差下降)。"""
    r = _round_int(round_no)
    know = role_knowledge(role)
    tags = _clue_tags(o)
    if tags and know:
        when = [know.get(t) for t in tags]
        if all(w is not None for w in when):
            last = max(when)
            if last <= r:
                return 0.0, f"{role}技能已经给了这条信息，不用买", 0.0
            if last <= 4:
                return 0.15, f"{role}第 {last} 回合会免费拿到，现在买只早知道 {last - r} 回合", 0.0
    if (role == "蕾米埃尔" and r < 4 and str(o.get("kind", "")).startswith("reveal")
            and set(o.get("fields") or []) and set(o.get("fields")) <= {"outline", "quality"}):
        return 0.15, "蕾米埃尔第 4 回合会免费看到全部品质，现在买只是早知道", 0.0
    if o.get("kind") == "max_quality" and role == "卡芙卡":
        return 0.3, "卡芙卡已知 Z 件数：Z>0 时最高品质就是 Z", 0.0
    if role == "赛维里安" and o.get("channel") == "BID":
        # 每拍得一条线索额外随机显示 2 件完整信息
        extra = float(np.sqrt(var0) * (1 - np.sqrt(1 - min(1.0, 2 / max(n_items, 1) * 1.5))))
        return 1.0, "赛维里安拍得线索额外显示 2 件完整信息（已计入）", extra
    if role == "佩洛伊斯" and o.get("channel") == "BUY":
        return 1.0, "佩洛伊斯还有免费选购次数时直接买（不花钱）", 0.0
    return 1.0, "", 0.0


VOI_RATE = 0.25   # 估值标准差每降 1 元，大约值多少钱（最终拍卖少出错的期望收益）；只用来判断买不买、拍卖最多出多少
RATE_FILE = __import__("pathlib").Path(__file__).with_name("clue_rate.json")


def voi_rate(role: str | None, session: str | None) -> float:
    """按「角色 × 场次」取折算系数（catalog/clue_rate.json，可手改）。有的角色在某些场次几乎不靠买线索（如星见雅大众场）。"""
    try:
        import json
        t = json.loads(RATE_FILE.read_text("utf-8"))
    except Exception:
        return VOI_RATE
    r = t.get(role) if role else None
    if isinstance(r, dict) and session in r:
        base = float(r[session])
    elif isinstance(r, (int, float)):
        base = float(r)
    else:
        base = float(t.get("默认", VOI_RATE))
    # 结算数据校准出的倍数（clue_rate.py 写入）：样本少时接近 1（以初值为主），样本多了以实测为主
    m = ((t.get("学习") or {}).get(f"{role or '未选'}|{session or '大众'}") or {}).get("m_用", 1.0)
    return round(base * float(m), 4)


def clue_plan(ranked: list, role: str | None = None, rate: float | None = None, session: str | None = None):
    """在排序结果上给出「买 / 不买」：信息价值 ≈ rate × 标准差下降，低于价格就这轮不买。
    BID（线索拍卖）给出最多出到多少。佩洛伊斯的 BUY 视为免费。rate 不给时按角色和场次查表。"""
    if rate is None:
        rate = voi_rate(role, session)
    if not ranked:
        return {"action": "none", "reason": "没有可买的线索"}
    best = ranked[0]
    worth = rate * best.get("std_drop", 0)
    price = best.get("price") or 0
    free = role == "佩洛伊斯" and best.get("channel") == "BUY"
    if best.get("channel") == "BID":
        max_bid = int(worth // 100 * 100)
        if max_bid < price:
            return {"action": "skip", "pick": best["text"], "worth": round(worth), "max_bid": max_bid, "rate": rate,
                    "reason": f"最有用的「{best['text']}」也只值约 {round(worth):,}，低于当前价 {price:,}：这轮线索拍卖不出价"}
        return {"action": "bid", "pick": best["text"], "worth": round(worth), "max_bid": max_bid, "rate": rate,
                "reason": f"竞拍「{best['text']}」，最多出到 {max_bid:,}（信息价值约 {round(worth):,}）"}
    if free or worth >= price:
        return {"action": "buy", "pick": best["text"], "worth": round(worth), "rate": rate,
                "reason": f"买「{best['text']}」（信息价值约 {round(worth):,}，价格 {price:,}{'，佩洛伊斯免费次数' if free else ''}）"}
    return {"action": "skip", "pick": best["text"], "worth": round(worth), "rate": rate,
            "reason": f"这轮不买：最有用的「{best['text']}」也只值约 {round(worth):,}，低于价格 {price:,}"}


# ---------------------------------------------------------------------------
# 抢拍
# ---------------------------------------------------------------------------
def preempt_advice(res: Result, round_no: int, opponents: list, my_role: str, preempt_cost: float,
                   start_price: float, info_edge: float):
    """规则化建议（理由透明，供 agent 再判断）。"""
    if round_no < 2:
        return {"preempt": False, "reason": "第 2 回合公共线索阶段起才能抢拍"}
    cap = bid_cap(res, info_edge)["cap"]
    reasons, score = [], 0.0
    waiting = [o for o in opponents if o in WAITING_ROLES]
    if waiting and round_no <= 3:
        score += 0.4; reasons.append(f"对手有等待型角色 {waiting}，越晚他们信息越全")
    if info_edge >= 0.5:
        score += 0.3; reasons.append("我的信息明显多于对手")
    if my_role == "菲欧妮":
        score += 0.2; reasons.append("菲欧妮抢拍额外得 2 条线索")
    margin = cap - start_price - preempt_cost
    if margin <= 0:
        return {"preempt": False, "reason": f"上限 {cap:,} 扣掉起拍价和抢拍费后没有利润空间"}
    score += min(0.3, margin / max(res.mean, 1))
    return {"preempt": score >= 0.6, "score": round(score, 2), "cap": cap, "margin": round(margin), "reasons": reasons}


# ---------------------------------------------------------------------------
# 博主「单格公式」交叉校验（进阶技巧视频，富豪场实战 4 局误差 4%~10%）
# 估值 = Σ 各品质占格数 × 单格价；保守出价 = 估值 × 0.8~0.9。
# 和引擎互为对照：两者差距大时，说明线索/板面读数可能有误，或这局分布偏离先验。
# ---------------------------------------------------------------------------
FORMULA_UNIT = {"Z": 400_000, "S": 100_000, "A": 80_000, "B": 10_000, "C": 0}   # 富豪场；S 博主口述 10~15 万，实战按 10 万算
CLUE_PRIORITY = ["Z/S 总价值", "Z/S 总占格数", "Z/S 件数", "A 总价值", "A 件数"]  # 博主的买线索优先级；轮廓、单件品质靠后


FORMULA_CALIBRATED = {"富豪"}   # 单价只在这些场次校准过；其他场次只显示参考，不参与报警


def formula_estimate(cells: dict, units: dict | None = None, known_values: float = 0.0, session: str = "富豪"):
    """cells: {"S": 43, "Z": 3, ...} 各品质的总占格数（线索给出或板面数出）。
    known_values: 已知确切价值的部分（如完整信息揭示的件），这部分的格子不要再计入 cells。
    session 不在 FORMULA_CALIBRATED 里时 calibrated=False：大众/新贵场品质结构不同，要等本场结算数据另行拟合单价。"""
    u = {**FORMULA_UNIT, **(units or {})}
    est = known_values + sum(u.get(q, 0) * c for q, c in cells.items())
    cal = session in FORMULA_CALIBRATED or bool(units)
    note = "单格公式：Z 40万 / S 10万 / A 8万 / B 1万；保守出价=估值×0.8~0.9"
    if not cal:
        note += f"（单价来自富豪场，{session}未校准，仅供参考）"
    return {"estimate": round(est), "bid_low": round(est * 0.8), "bid_high": round(est * 0.9),
            "calibrated": cal, "note": note}


def cross_check(res: Result, formula: dict, tol: float = 0.25):
    """引擎与单格公式差距超过 tol 时提示；公式未校准的场次不报警。"""
    gap = formula["estimate"] / max(res.q(0.5), 1) - 1
    warn = formula.get("calibrated", False) and abs(gap) > tol
    return {"gap": round(gap, 3), "warn": warn,
            "note": f"引擎中位数与单格公式相差 {gap:+.0%}" + ("，请核对板面和线索读数" if warn else "")}
