# -*- coding: utf-8 -*-
"""角色推荐：按场次模拟对局，比较「带着各角色技能到最终拍卖时，估值能估多准」。

做法（每个场次）：
  1. 按该场次先验随机生成 N 个真值盲盒（品质件数、藏品、总格数都随机）。
  2. 所有角色都假设买到同样多的普通线索（BASE_CLUES 条随机聚合线索），再叠加各自技能到第 4 回合为止能得到的信息。
  3. 用引擎估值，记录 P50 相对误差、P10~P90 宽度、真值落在后验的分位。
  4. 误差越小 = 最终拍卖时越不容易出错价 = 越推荐。

只模拟「信息量」。技能里和信息无关的部分（菲欧妮抢拍奖励、薇薇安让对手线索失效等）只在说明里提一句。
结果写到 catalog/role_rank.json，GUI 直接读。命令行：python role_rank.py [每场盒数，默认 40]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from engine import (QUALITIES, QI, CATEGORIES, Block, Catalog, GameState, Prior, _bucket, _draw,  # noqa: E402
                    estimate)

OUT = HERE / "role_rank.json"
BOARD_CELLS = 120
BASE_CLUES = 4          # 每人默认在 4 个回合里各拿到 1 条线索
KINDS = ["count_eq", "cells_eq", "value_sum", "max_quality"]

# 每个角色到第 4 回合为止的信息（模型假设写在 assume 里，GUI 会显示）
ROLE_MODEL = {
    "蕾米埃尔": "第 4 回合全部藏品品质和轮廓可见",
    "星见雅": "C、B、A 级全部藏品的轮廓和品质可见（S/Z 看不到），剩下没揭示的只可能是 S/Z 或空格",
    "叶瞬光": "随机 3 种品类的全部藏品轮廓和品质可见",
    "南宫羽": "珠宝饰品、收藏纪念两类全部藏品轮廓可见（不含品质）",
    "妮可": "随机 2 种品类全部藏品的品质、品类和轮廓可见",
    "艾莲": "收藏纪念类全部藏品的轮廓、品质可见，其中约一半完整信息",
    "卡芙卡": "知道 Z 级件数",
    "赛维里安": "假设拍得 2 条线索，共 4 件藏品完整信息",
    "佩洛伊斯": "多 3 条免费线索",
    "菲欧妮": "第 1 回合多买 1 条线索（抢拍奖励的 2 条不计）",
    "薇薇安": "偷到 2 条对手线索",
    "挽昼": "线索池只有 4★ 以上：按 4 条「高价值」线索算（S/A/Z 的件数、格数、总价值）",
}


# 读屏现在拿不到的技能信息（capture="live" 时去掉）。实测 / MCP 方案补上后从这里删掉对应项
LIVE_GAPS = {
    "叶瞬光": "不知道「该品类已全部显示」（没读技能告知的品类），隐藏区域仍按可能有该品类算",
    "妮可": "同上：没读出技能选中的品类",
    "南宫羽": "同上：没把珠宝饰品/收藏纪念标成已全部显示",
    "艾莲": "没读第 1 回合告知的收藏纪念总件数、没标「该类已全部显示」；第 4 回合完整信息只当普通块",
    "卡芙卡": "没读第 1 回合告知的 Z 级件数",
    "赛维里安": "拍得线索后显示的 2 件完整信息只当普通块（没认出具体藏品）",
    "薇薇安": "偷到的对手线索要点进已有线索才看得到，现在完全没读",
}


def gen_box(cat, prior, rng):
    """按场次先验生成一个真值盲盒：返回藏品下标数组。"""
    shares = prior.shares()
    shares = rng.dirichlet(prior.conc * shares + 1e-3) if prior.conc > 0 else shares
    buckets = [_bucket(cat, cat.mask(q), prior.beta) for q in QUALITIES]
    lo, hi = prior.cells
    T = int(rng.integers(lo, hi + 1))
    items, used = [], 0
    for _ in range(200):
        q = rng.choice(len(QUALITIES), p=shares / shares.sum())
        if buckets[q] is None:
            continue
        it = int(_draw(buckets[q], 1, rng)[0])
        c = int(cat.cells[it])
        if used + c > T:
            if T - used <= 1:
                break
            continue
        items.append(it); used += c
        if used >= T:
            break
    return np.array(items, dtype=np.int64)


def truth_stats(cat, box):
    q = cat.qual[box]
    return {"V": float(cat.value[box].sum()),
            "cnt": {Q: int((q == i).sum()) for i, Q in enumerate(QUALITIES)},
            "cells": {Q: int(cat.cells[box][q == i].sum()) for i, Q in enumerate(QUALITIES)},
            "val": {Q: float(cat.value[box][q == i].sum()) for i, Q in enumerate(QUALITIES)},
            "maxq": QUALITIES[int(q.max())]}


def rand_clues(ts, k, rng, session, strong=False):
    out = []
    qs = "ASZ" if strong else ("CBA" if session == "大众" else "CBAS")
    for _ in range(k):
        kind = ["count_eq", "cells_eq", "value_sum"][rng.integers(3)] if strong else KINDS[rng.integers(len(KINDS))]
        Q = qs[rng.integers(len(qs))]
        if kind == "count_eq":
            out.append({"kind": kind, "quality": Q, "value": ts["cnt"][Q]})
        elif kind == "cells_eq":
            out.append({"kind": kind, "quality": Q, "value": ts["cells"][Q]})
        elif kind == "value_sum":
            out.append({"kind": kind, "quality": Q, "value": ts["val"][Q]})
        else:
            out.append({"kind": "max_quality", "value": ts["maxq"]})
    return out


def blk(cat, it, quality=True, outline=True, category=True, full=False):
    if full:
        return Block(item_id=cat.items[it]["item_id"])
    return Block(h=int(cat.h[it]) if outline else None, w=int(cat.w[it]) if outline else None,
                 quality=QUALITIES[int(cat.qual[it])] if quality else None,
                 category=CATEGORIES[int(cat.cat[it])] if category else None)


def role_state(role, cat, box, ts, session, rng, clue_rng=None, capture="full"):
    """角色在最终拍卖时掌握的信息 → GameState。
    capture="full"：技能给的信息全用上（理论值）；"live"：只用读屏现在真能拿到的（见 LIVE_GAPS）。"""
    live = capture == "live"
    st = GameState(session=session, rotate_ok=False)      # 游戏里藏品不旋转（12-06 查明）
    k = BASE_CLUES
    cats_of = cat.cat[box]
    if role == "蕾米埃尔":
        st.blocks = [blk(cat, i, category=False) for i in box]
        st.full_qualities = list(QUALITIES)
    elif role == "星见雅":
        sel = [i for i in box if QUALITIES[int(cat.qual[i])] in "CBA"]
        st.blocks = [blk(cat, i, category=False) for i in sel]
        st.full_qualities = ["C", "B", "A"]
    elif role in ("叶瞬光", "妮可", "南宫羽", "艾莲"):
        if role == "叶瞬光":
            cs = list(rng.choice(len(CATEGORIES), 3, replace=False))
        elif role == "妮可":
            cs = list(rng.choice(len(CATEGORIES), 2, replace=False))
        elif role == "南宫羽":
            cs = [CATEGORIES.index("珠宝饰品"), CATEGORIES.index("收藏纪念")]
        else:
            cs = [CATEGORIES.index("收藏纪念")]
        sel = [i for i, c in zip(box, cats_of) if c in cs]
        if role == "南宫羽":
            st.blocks = [blk(cat, i, quality=False) for i in sel]
        elif role == "艾莲":
            st.blocks = [blk(cat, i, full=(j % 2 == 0) and not live) for j, i in enumerate(sel)]
        else:
            st.blocks = [blk(cat, i) for i in sel]
        if not live:
            st.full_categories = [CATEGORIES[c] for c in cs]
    elif role == "卡芙卡":
        if not live:
            st.known_counts = {"Z": ts["cnt"]["Z"]}
    elif role == "赛维里安":
        pick = rng.choice(len(box), min(4, len(box)), replace=False)
        st.blocks = [blk(cat, box[j], full=not live) for j in pick]
    elif role == "佩洛伊斯":
        k += 3
    elif role == "菲欧妮":
        k += 1
    elif role == "薇薇安":
        k += 0 if live else 2
    st.clues = rand_clues(ts, k, clue_rng or rng, session, strong=(role == "挽昼"))
    if st.blocks:      # 板面上没揭示的格子数是看得见的（含空格），隐藏藏品总格数不会超过它
        shown = sum((b.h or 0) * (b.w or 0) if b.item_id is None else int(cat.by_id[b.item_id]["cells"])
                    for b in st.blocks)
        st.black_cells = BOARD_CELLS - shown
    return st


def run(boxes=40, n=8000, seed=11, sessions=("大众", "新贵", "富豪"), roles=None, capture="full", out_path=None):
    cat = Catalog.load(str(HERE / "catalog.json"))
    roles = roles or list(ROLE_MODEL)
    out = {"made": time.strftime("%Y-%m-%d %H:%M"), "boxes": boxes, "base_clues": BASE_CLUES, "capture": capture,
           "assume": ROLE_MODEL, "live_gaps": LIVE_GAPS if capture == "live" else {}, "sessions": {}}
    for s in sessions:
        prior = Prior.for_session(s)
        rng = np.random.default_rng(seed)
        truths = [gen_box(cat, prior, rng) for _ in range(boxes)]
        res = {}
        for role in roles + ["（无技能）"]:
            errs, widths, qs = [], [], []
            for j, box in enumerate(truths):     # 同一组盒子、同样的随机线索（前 4 条相同），只差技能
                ts = truth_stats(cat, box)
                st = role_state(role, cat, box, ts, s, np.random.default_rng(seed * 7 + j),
                                np.random.default_rng(seed * 1000 + j), capture=capture)
                r = estimate(cat, st, n=n, seed=1, prior=prior)
                p50 = r.q(.5)
                errs.append(abs(p50 - ts["V"]) / max(ts["V"], 1))
                widths.append((r.q(.9) - r.q(.1)) / max(ts["V"], 1))
                qs.append(float(r.weights[r.values <= ts["V"]].sum()))
            res[role] = {"err": round(float(np.mean(np.minimum(errs, 1.0))), 3), "err_median": round(float(np.median(errs)), 3),
                         "width": round(float(np.median(widths)), 3),
                         "in_p10_p90": round(float(np.mean([(.1 <= q <= .9) for q in qs])), 2)}
            print(s, role, res[role], flush=True)
        base = res["（无技能）"]["err"]
        ranked = sorted(roles, key=lambda x: res[x]["err"])
        out["sessions"][s] = {"baseline": res["（无技能）"],
                              "ranking": [{"role": x, **res[x], "gain": round(1 - res[x]["err"] / max(base, 1e-9), 3)}
                                          for x in ranked]}
    Path(out_path or OUT).write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    return out


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
