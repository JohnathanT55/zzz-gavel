# -*- coding: utf-8 -*-
"""拍卖大亨 联合蒙特卡洛估值引擎

和 ZZZGG 的区别（详见方案文档「与 ZZZGG 判定逻辑对比」）：
  * 整箱联合采样，直接取整箱分布的分位数（不是把每块的分位数相加）；
  * 已揭示的块固定在样本里（按尺寸/品质/品类从图鉴筛候选，完整揭示的直接用真值）；
  * 线索（clue_lib 解析出的约束）、角色技能排除条件、游戏参考估值 [L, U]（= 已揭示块的价值区间，整箱下界）全部参与计算；
  * 约束用「软权重 + 自适应放宽」：先按精确值加权，有效样本太少时逐级放宽，保证不出空集。

用法：
    from engine import Catalog, GameState, Block, estimate
    cat = Catalog.load("catalog.json")
    st = GameState(session="大众", ref_range=(72500, 483850), black_cells=80,
                   blocks=[Block(h=1, w=2, quality="B"), Block(item_id=4150001)],
                   clues=[{"kind": "count_eq", "quality": "C", "value": 20}])
    res = estimate(cat, st)          # res.mean / res.q(0.3) / res.summary()
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

QUALITIES = "CBASZ"
QI = {q: i for i, q in enumerate(QUALITIES)}
CATEGORIES = ["战术装备", "工业物资", "收藏纪念", "日用服饰", "珠宝饰品", "音像文件"]
CAT_CANON = {"服饰日用": "日用服饰"}

# ---------------------------------------------------------------------------
# 场次先验（初始值，靠结算学习修正；见 Prior.learn）
#   items: 一局期望件数（按品质）。依据：大众场一局约 40 件、教学局 C 级 20 件（截图），
#          大众场几乎不出 Z、新贵场 Z 约 1~2 件（用户经验），富豪场偏高品质（视频）。
#   cells: 一局实际装多少格（ZZZGG 实测 96~120）。
#   conc : Dirichlet 集中度，越小先验越松，让线索和参考区间说话。
#   beta : 同品质内偏向便宜货的程度（抽中概率 ∝ 价值^-beta）。教学局实测：两件 S 的盒子
#          真值只有 34 万，按图鉴均值算会高估到 90 万；beta=1 时真值落在后验中位附近。
# ---------------------------------------------------------------------------
DEFAULT_PRIORS = {
    "大众": {"items": {"C": 20, "B": 15, "A": 4, "S": 0.5, "Z": 0.0}, "cells": (96, 120), "conc": 12, "beta": 1.0},
    "新贵": {"items": {"C": 12, "B": 12, "A": 8, "S": 4, "Z": 1.5}, "cells": (96, 120), "conc": 10, "beta": 1.0},
    "富豪": {"items": {"C": 8, "B": 10, "A": 9, "S": 6, "Z": 3}, "cells": (96, 120), "conc": 10, "beta": 1.0,
             "frozen": True},   # 用户没开富豪场：参数来自视频 4 局，冻结，不让别的场次数据改到它
}
# 各场次学到的参数存这里（按场次分键，互不影响）；不存在时用 DEFAULT_PRIORS
PRIORS_PATH = Path(__file__).with_name("priors.json")
SESSION_ALIAS = {"common": "大众", "newrich": "新贵", "rich": "富豪", "教学": "大众"}


@dataclass
class Prior:
    session: str
    items: dict
    cells: tuple
    conc: float
    beta: float = 0.0   # 同品质内的「偏向便宜货」程度：抽中概率 ∝ 价值^(-beta)
    frozen: bool = False  # True = 结算数据不更新这一场
    n_games: int = 0      # 已学习的结算局数

    @classmethod
    def for_session(cls, session, path=None):
        """读该场次参数：priors.json 里有就用学到的，否则用默认值。每个场次单独一份，互不污染。"""
        session = SESSION_ALIAS.get(session, session)
        d = dict(DEFAULT_PRIORS[session])
        path = Path(path) if path else PRIORS_PATH
        if path.exists():
            d.update(json.loads(path.read_text("utf-8")).get(session, {}))
        return cls(session, dict(d["items"]), tuple(d["cells"]), float(d["conc"]), float(d.get("beta", 0.0)),
                   bool(d.get("frozen", False)), int(d.get("n_games", 0)))

    def save(self, path=None):
        """只写回本场次这一键，其他场次原样保留。"""
        path = Path(path) if path else PRIORS_PATH
        data = json.loads(path.read_text("utf-8")) if path.exists() else {}
        data[self.session] = self.to_dict()
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")

    def shares(self):
        tot = sum(self.items.values())
        return np.array([self.items[q] / tot for q in QUALITIES])

    def learn(self, counts: dict, cells: int | None = None, alpha=0.15):
        """一局结算后用实际各品质件数做指数滑动平均（同 ZZZGG 的思路）。冻结的场次不更新，返回 False。"""
        if self.frozen:
            return False
        if cells:  # 实测总格数超出范围就放宽
            self.cells = (min(self.cells[0], int(cells)), max(self.cells[1], int(cells)))
        self.n_games += 1
        for q in QUALITIES:
            if q in counts:
                self.items[q] = (1 - alpha) * self.items[q] + alpha * counts[q]
        if self.session == "大众":
            self.items["Z"] = 0.0
        return True

    def to_dict(self):
        return {"items": {q: round(v, 3) for q, v in self.items.items()}, "cells": list(self.cells), "conc": self.conc,
                "beta": self.beta, "frozen": self.frozen, "n_games": self.n_games}


# ---------------------------------------------------------------------------
# 图鉴（按品质分桶，numpy 化）
# ---------------------------------------------------------------------------
class Catalog:
    def __init__(self, items):
        self.items = items
        self.by_id = {it["item_id"]: it for it in items}
        self.value = np.array([it["value"] for it in items], dtype=np.float64)
        self.cells = np.array([it["cells"] for it in items], dtype=np.int32)
        self.qual = np.array([QI[it["quality"]] for it in items], dtype=np.int8)
        self.cat = np.array([CATEGORIES.index(it["type"]) for it in items], dtype=np.int8)
        self.h = np.array([it["h"] for it in items], dtype=np.int16)
        self.w = np.array([it["w"] for it in items], dtype=np.int16)

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text("utf-8")))

    def mask(self, quality=None, category=None, h=None, w=None, rotate=False, exclude_cats=()):
        m = np.ones(len(self.items), bool)
        if quality is not None:
            m &= self.qual == QI[quality]
        if category is not None:
            m &= self.cat == CATEGORIES.index(CAT_CANON.get(category, category))
        if h is not None and w is not None:
            fit = (self.h == h) & (self.w == w)
            if rotate:
                fit |= (self.h == w) & (self.w == h)
            m &= fit
        elif h is not None or w is not None:
            n = (h or 1) * (w or 1)
            m &= self.cells == n
        for c in exclude_cats:
            m &= self.cat != CATEGORIES.index(CAT_CANON.get(c, c))
        return m


# ---------------------------------------------------------------------------
# 局面
# ---------------------------------------------------------------------------
@dataclass
class Block:
    """板面上一个已看到的块。知道多少填多少；item_id 表示完整揭示。"""
    h: int | None = None
    w: int | None = None
    quality: str | None = None
    category: str | None = None
    item_id: int | None = None
    cands: list | None = None        # 图片没认准时的候选 item_id（几件长得很像的）：只在这些里抽


@dataclass
class GameState:
    session: str = "大众"
    blocks: list = field(default_factory=list)      # [Block]
    clues: list = field(default_factory=list)       # clue_lib.parse() 的结果（已揭晓的）
    ref_range: tuple | None = None                  # 游戏「参考估值」(L, U)
    black_cells: int | None = None                  # 板面上未揭示的黑格数（未知非空）
    # 技能推出的事实
    full_categories: list = field(default_factory=list)   # 这些品类的全部藏品都已在 blocks 里（叶瞬光/南宫羽/妮可/艾莲）
    full_qualities: list = field(default_factory=list)    # 这些品质的全部藏品都已在 blocks 里（星见雅/蕾米埃尔）
    known_counts: dict = field(default_factory=dict)      # 例如卡芙卡：{"Z": 2}
    rotate_ok: bool = False                               # 轮廓是否可能旋转摆放


# ---------------------------------------------------------------------------
# 结果
# ---------------------------------------------------------------------------
@dataclass
class Result:
    values: np.ndarray
    weights: np.ndarray
    stats: dict
    ess: float
    relax: int
    ms: float
    notes: list

    @property
    def mean(self):
        return float(np.average(self.values, weights=self.weights))

    @property
    def std(self):
        m = self.mean
        return float(np.sqrt(np.average((self.values - m) ** 2, weights=self.weights)))

    def q(self, p):
        return float(weighted_quantile(self.values, self.weights, p))

    def summary(self):
        return {
            "E": round(self.mean), "std": round(self.std),
            "P10": round(self.q(.1)), "P30": round(self.q(.3)), "P40": round(self.q(.4)),
            "P50": round(self.q(.5)), "P70": round(self.q(.7)), "P90": round(self.q(.9)),
            "ess": round(self.ess), "relax_level": self.relax, "ms": round(self.ms), "notes": self.notes,
        }


def weighted_quantile(x, w, p):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    cw /= cw[-1]
    return x[o][min(np.searchsorted(cw, p), len(x) - 1)]


# ---------------------------------------------------------------------------
# 采样
# ---------------------------------------------------------------------------
MAX_HIDDEN = 64


def _bucket(cat: Catalog, m, beta=0.0):
    idx = np.flatnonzero(m)
    if not len(idx):
        return None
    p = cat.value[idx] ** (-beta)
    return idx, np.cumsum(p / p.sum())


def _draw(bucket, size, rng):
    idx, cdf = bucket
    return idx[np.minimum(np.searchsorted(cdf, rng.random(size)), len(idx) - 1)]


def simulate(cat: Catalog, st: GameState, prior: Prior, n=20000, rng=None):
    """生成 n 个完整盲盒样本。返回每个样本的若干统计量（供估值与线索价值计算）。"""
    rng = rng or np.random.default_rng()
    notes = []
    N = len(cat.items)

    # ---- 已揭示块：每块一个候选集合 ----
    fixed_ids, cand_sets, q_unknown = [], [], []
    for b in st.blocks:
        if b.item_id is not None:
            fixed_ids.append(b.item_id)
            continue
        if b.cands:
            idx = list(cat.by_id)
            cand_sets.append(np.array([idx.index(i) for i in b.cands if i in cat.by_id], dtype=np.int64))
            q_unknown.append(False)
            continue
        q_unknown.append(b.quality is None)
        m = cat.mask(b.quality, b.category, b.h, b.w, st.rotate_ok)
        if not m.any():  # 逐级放宽（同 ZZZGG）：先去类型，再去尺寸
            m = cat.mask(b.quality, None, b.h, b.w, st.rotate_ok)
        if not m.any():
            m = cat.mask(b.quality)
            notes.append(f"板面上一块 {b.w}×{b.h}（宽×高）{b.quality or ''} 级在图鉴里找不到同尺寸的，按只看品质算（多半是两块读成了一块）")
        cand_sets.append(np.flatnonzero(m))
    fixed_idx = np.array([list(cat.by_id).index(i) for i in fixed_ids], dtype=np.int64)

    # 揭示块抽样 -> (n, nb)
    nb = len(cand_sets)
    rev = np.empty((n, nb), dtype=np.int64)
    max_q0 = next((c["value"] for c in st.clues if c.get("kind") == "max_quality" and "value" in c), None)
    for j, cs in enumerate(cand_sets):
        if not q_unknown[j]:
            rev[:, j] = _draw(_bucket(cat, np.isin(np.arange(N), cs), prior.beta), n, rng)
            continue
        # 品质未知的块（南宫羽只显示轮廓、灰色虚线框）：先按先验件数比例抽品质，再在该品质里抽藏品。
        # 原来直接在所有品质的同尺寸藏品里抽，图鉴里 S/Z 种类多 → 把这种块当成很值钱（南宫羽模拟误差比无技能还大）
        qs = [qi for qi in range(len(QUALITIES)) if (cat.qual[cs] == qi).any()
              and (max_q0 is None or qi <= QI[max_q0])] or sorted(set(cat.qual[cs].tolist()))
        w = np.array([prior.shares()[qi] for qi in qs], float)
        w = w / w.sum() if w.sum() > 0 else np.full(len(qs), 1 / len(qs))
        qd = rng.choice(len(qs), n, p=w)
        for k, qi in enumerate(qs):
            sel = qd == k
            if sel.any():
                rev[sel, j] = _draw(_bucket(cat, np.isin(np.arange(N), cs[cat.qual[cs] == qi]), prior.beta), int(sel.sum()), rng)
    rev_all = np.concatenate([np.broadcast_to(fixed_idx, (n, len(fixed_idx))), rev], axis=1) if len(fixed_idx) else rev

    rev_q_counts = np.zeros((n, 5), np.int32)
    for j in range(rev_all.shape[1]):
        np.add.at(rev_q_counts, (np.arange(n), cat.qual[rev_all[:, j]]), 1)
    rev_cells = cat.cells[rev_all].sum(1) if rev_all.shape[1] else np.zeros(n, np.int32)

    # ---- 隐藏部分 ----
    # 品质级别的硬事实：件数已知 / 全部已揭示 / 本场最高品质
    fixed_count = {}  # 品质 -> 全场总件数
    for q, c in st.known_counts.items():
        fixed_count[q] = c
    for q in st.full_qualities:
        fixed_count[q] = None  # None = 隐藏部分为 0
    max_q = None
    for c in st.clues:
        if c.get("kind") == "count_eq" and "value" in c:
            fixed_count[c["quality"]] = c["value"]
        if c.get("kind") == "max_quality" and "value" in c:
            max_q = c["value"]
    exclude_cats = list(st.full_categories)

    buckets = []
    for q in QUALITIES:
        m = cat.mask(q, exclude_cats=exclude_cats)
        buckets.append(_bucket(cat, m, prior.beta))
    shares = prior.shares().copy()
    if max_q is not None:
        shares[QI[max_q] + 1:] = 0
    for qi, q in enumerate(QUALITIES):
        if q in fixed_count or buckets[qi] is None:
            shares[qi] = 0  # 这些品质不参与自由填充
    if shares.sum() == 0:
        shares[:] = 0
        shares[0] = 1e-9

    # 目标占格
    lo, hi = prior.cells
    T = rng.integers(lo, hi + 1, n)
    hidden_budget = np.maximum(T - rev_cells, 0)
    if st.black_cells is not None:
        hidden_budget = np.minimum(hidden_budget, st.black_cells)

    hid = np.full((n, MAX_HIDDEN), -1, dtype=np.int64)
    pos = np.zeros(n, np.int32)
    used = np.zeros(n, np.int32)

    # (1) 件数已知的品质：强制放入 k = 总数 - 已揭示数 件
    for q, total in fixed_count.items():
        qi = QI[q]
        if total is None or buckets[qi] is None:
            continue
        k = np.maximum(total - rev_q_counts[:, qi], 0)
        kmax = int(k.max()) if n else 0
        for t in range(kmax):
            sel = k > t
            pick = _draw(buckets[qi], n, rng)
            hid[sel, pos[sel]] = pick[sel]
            used[sel] += cat.cells[pick[sel]]
            pos[sel] += 1

    # (2a) 有品质已「全部可见」（星见雅/蕾米埃尔）：剩下的格子不一定装满（可能是空格），
    #      其余品质按先验件数（泊松）放，不按占格预算硬塞——否则大众场会把空格子全当成 S 级。
    if st.full_qualities and shares.sum() > 1e-6:
        for qi, q in enumerate(QUALITIES):
            if shares[qi] == 0 or buckets[qi] is None:
                continue
            k = rng.poisson(max(prior.items.get(q, 0.0), 0.0), n)
            for t in range(int(k.max()) if n else 0):
                sel = (k > t) & (pos < MAX_HIDDEN)
                pick = _draw(buckets[qi], n, rng)
                fits = sel & (used + cat.cells[pick] <= hidden_budget)
                hid[fits, pos[fits]] = pick[fits]
                used[fits] += cat.cells[pick[fits]]
                pos[fits] += 1
        shares = shares * 0
    # (2) 其余品质按 Dirichlet 比例自由填充，直到占满预算
    if shares.sum() > 1e-6:
        alpha = np.maximum(shares / shares.sum() * prior.conc, 1e-3)
        alpha[shares == 0] = 1e-9
        P = rng.dirichlet(alpha, n)
        P[:, shares == 0] = 0
        P /= P.sum(1, keepdims=True)
        cum = np.cumsum(P, 1)
        open_ = np.ones(n, bool)
        for _ in range(MAX_HIDDEN):
            open_ &= pos < MAX_HIDDEN
            if not open_.any():
                break
            u = rng.random(n)
            qsel = (u[:, None] > cum).sum(1).clip(0, 4)
            pick = np.full(n, -1, np.int64)
            for qi in range(5):
                if buckets[qi] is None or shares[qi] == 0:
                    continue
                s = qsel == qi
                if s.any():
                    pick[s] = _draw(buckets[qi], int(s.sum()), rng)
            ok = open_ & (pick >= 0)
            fits = ok & (used + np.where(pick >= 0, cat.cells[np.maximum(pick, 0)], 0) <= hidden_budget)
            hid[fits, pos[fits]] = pick[fits]
            used[fits] += cat.cells[pick[fits]]
            pos[fits] += 1
            # 放不下就关闭（近似「装到预算为止」）
            open_ &= ~(ok & ~fits)
    if max_q is not None:
        # 保证最高品质至少一件：没有的话由权重处理（见 _weights）
        pass

    allidx = np.concatenate([rev_all, hid], axis=1)
    valid = allidx >= 0
    safe = np.where(valid, allidx, 0)
    val = np.where(valid, cat.value[safe], 0.0)
    cel = np.where(valid, cat.cells[safe], 0)
    qua = np.where(valid, cat.qual[safe], -1)
    cty = np.where(valid, cat.cat[safe], -1)

    stats = {"V": val.sum(1), "cells": cel.sum(1), "n": valid.sum(1), "hidden_cells": used,
             "V_rev": (cat.value[rev_all].sum(1) if rev_all.shape[1] else np.zeros(n)), "n_rev": rev_all.shape[1]}
    for qi, q in enumerate(QUALITIES):
        mq = qua == qi
        stats[f"cnt_{q}"] = mq.sum(1)
        stats[f"cells_{q}"] = np.where(mq, cel, 0).sum(1)
        stats[f"val_{q}"] = np.where(mq, val, 0).sum(1)
    # 「所有 X 级藏品的总价值」已揭晓、且 X 级已全部在板面上（星见雅/蕾米埃尔技能）：这部分价值是确定数，直接换进去，
    # 不再靠抽样去凑（12-05 晚第 3 局：11 个 B 块随机抽中合计恰好 198,150 的样本太少，容差被放宽到第 4 级，估值掉到下限以下）。
    # 游戏的「参考估值」也是这样算的：已揭示块按品质 + 轮廓（不旋转）取图鉴最小/最大值求和，有总价值线索的品质换成那个数。
    exact = set()
    for c in st.clues:
        q, v = c.get("quality"), c.get("value")
        if c.get("kind") == "value_sum" and v is not None and q in st.full_qualities:
            d = v - stats[f"val_{q}"]
            stats["V"] = stats["V"] + d
            stats["V_rev"] = stats["V_rev"] + d
            stats[f"val_{q}"] = np.full(n, float(v))
            exact.add(q)
    if exact:
        notes.append(f"{'/'.join(sorted(exact))} 级全部可见且总价值已知：这部分按线索给的数算")
    stats["maxq"] = qua.max(1)
    for ci, c in enumerate(CATEGORIES):
        mc = cty == ci
        cnt = mc.sum(1)
        stats[f"catcnt_{c}"] = cnt
        stats[f"catmean_{c}"] = np.where(cnt > 0, np.where(mc, val, 0).sum(1) / np.maximum(cnt, 1), np.nan)
    for k in (1, 2, 4, 6, 9, 12):
        mk = cel == k
        cnt = mk.sum(1)
        stats[f"sizemean_{k}"] = np.where(cnt > 0, np.where(mk, val, 0).sum(1) / np.maximum(cnt, 1), np.nan)
    # 最高品质块的占格与价值（随机 1 件 -> 用所有最高品质块的集合做匹配）
    top = qua == stats["maxq"][:, None]
    stats["_top_cells"] = np.where(top, cel, -1)
    stats["_top_vals"] = np.where(top, val, -1)
    maxcell = cel.max(1)
    big = (cel == maxcell[:, None]) & valid
    stats["_big_vals"] = np.where(big, val, -1)
    return stats, notes


# ---------------------------------------------------------------------------
# 约束 -> 权重
# ---------------------------------------------------------------------------
def _gauss(x, target, sigma):
    return np.exp(-0.5 * ((x - target) / sigma) ** 2)


def _weights(stats, st: GameState, level: int):
    """level 0 最严格；每升一级把各软约束的容差放大 2.5 倍。"""
    k = 2.5 ** level
    w = np.ones(len(stats["V"]))
    for c in st.clues:
        kind, v = c.get("kind"), c.get("value")
        if v is None:
            continue
        if kind == "cells_eq":
            w *= _gauss(stats[f"cells_{c['quality']}"], v, 0.5 * k)
        elif kind == "count_eq":
            w *= _gauss(stats[f"cnt_{c['quality']}"], v, 0.4 * k)
        elif kind == "value_sum":
            w *= _gauss(stats[f"val_{c['quality']}"], v, max(1.0, 0.01 * v) * k)
        elif kind == "max_quality":
            w *= np.where(stats["maxq"] == QI[v], 1.0, 0.02 * k)
        elif kind == "qual_mean":   # 所有 X 级藏品的平均单件价值
            cnt = stats[f"cnt_{c['quality']}"]
            x = np.where(cnt > 0, stats[f"val_{c['quality']}"] / np.maximum(cnt, 1), np.nan)
            w *= np.where(np.isnan(x), 0.02 * k, _gauss(np.nan_to_num(x), v, 0.03 * v * k))
        elif kind == "cat_mean":
            x = stats[f"catmean_{CAT_CANON.get(c['category'], c['category'])}"]
            w *= np.where(np.isnan(x), 0.02 * k, _gauss(np.nan_to_num(x), v, 0.03 * v * k))
        elif kind == "cat_sum":     # X 类藏品的总价值 = 该类平均单件价值 × 件数
            ck = CAT_CANON.get(c['category'], c['category'])
            x = np.nan_to_num(stats[f"catmean_{ck}"]) * stats[f"catcnt_{ck}"]
            w *= _gauss(x, v, max(1.0, 0.01 * v) * k)
        elif kind == "cat_count":
            w *= _gauss(stats[f"catcnt_{CAT_CANON.get(c['category'], c['category'])}"], v, 0.4 * k)
        elif kind == "size_mean":
            x = stats.get(f"sizemean_{c['cells']}")
            if x is not None:
                w *= np.where(np.isnan(x), 0.02 * k, _gauss(np.nan_to_num(x), v, 0.03 * v * k))
        elif kind == "top_quality_cells":
            hit = (stats["_top_cells"] == v).any(1)
            w *= np.where(hit, 1.0, 0.02 * k)
        elif kind == "top_quality_value":
            hit = (np.abs(stats["_top_vals"] - v) <= max(1, 0.005 * v) * k).any(1)
            w *= np.where(hit, 1.0, 0.02 * k)
        elif kind == "max_cells_value":
            hit = (np.abs(stats["_big_vals"] - v) <= max(1, 0.005 * v) * k).any(1)
            w *= np.where(hit, 1.0, 0.02 * k)
    if st.ref_range:
        # 游戏「参考估值」= 板面上已显示的块各自候选价值的 [min, max] 之和，只覆盖已揭示部分，不是整箱区间。
        # 证据（进阶教学视频）：空板 0~0；只亮出 1 件完整信息的 Z（1,500,000）时一直是 1,500,000~1,500,000，结算真值 3,349,800；
        # 只亮出 1 件 1×1 紫色完整信息时 55,000~55,000。
        # 所以：有揭示块时约束「揭示块合计」落在 [L, U]（图鉴版本差异留 5% 容差）；整箱只用 V >= L 这一条下界。
        L, U = st.ref_range
        V = stats["V"]
        under = np.maximum(L - V, 0) / (0.03 * max(L, 1) * k)
        w *= np.exp(-0.5 * under ** 2)
        if stats.get("n_rev", 0):
            R = stats["V_rev"]
            o2 = np.maximum(R - U, 0) / (0.05 * max(U, 1) * k)
            u2 = np.maximum(L - R, 0) / (0.05 * max(L, 1) * k)
            w *= np.exp(-0.5 * (o2 ** 2 + u2 ** 2))
    return w


def revealed_range(cat: Catalog, st: GameState):
    """按游戏的算法自己算「参考估值」：已揭示块按品质 + 轮廓（+ 已知品类）取图鉴最小 / 最大值求和；
    完整揭示的块取确定值；「所有 X 级总价值」已揭晓的品质整体换成那个数。和游戏显示的对不上 = 读屏把块读错了。"""
    idx = list(cat.by_id)
    lo = {}; hi = {}
    for b in st.blocks:
        if b.item_id is not None and b.item_id in cat.by_id:
            v = cat.value[idx.index(b.item_id)]; mn = mx = v
        else:
            m = cat.mask(b.quality, b.category, b.h, b.w, st.rotate_ok)
            if not m.any():
                m = cat.mask(b.quality, None, b.h, b.w, st.rotate_ok)
            if not m.any():
                return None
            mn, mx = cat.value[m].min(), cat.value[m].max()
        lo[b.quality] = lo.get(b.quality, 0) + mn
        hi[b.quality] = hi.get(b.quality, 0) + mx
    for c in st.clues:
        if c.get("kind") == "value_sum" and c.get("value") is not None and c.get("quality") in lo:
            lo[c["quality"]] = hi[c["quality"]] = c["value"]
    return int(sum(lo.values())), int(sum(hi.values()))


def estimate(cat: Catalog, st: GameState, n=20000, min_ess=400, seed=None, prior: Prior | None = None,
             keep_stats=False, box_prior=None):
    """box_prior=(均值, 标准差)：本场次实测盲盒总价的分布。给了就把样本权重乘上这个正态密度（见下面说明）。"""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    prior = prior or Prior.for_session(st.session)
    stats, notes = simulate(cat, st, prior, n, rng)
    for level in range(6):
        w = _weights(stats, st, level)
        s = w.sum()
        ess = (s * s / (w * w).sum()) if s > 0 else 0.0
        if ess >= min_ess:
            break
    if level > 0:
        notes.append(f"约束与先验冲突或样本不足，容差已放宽到第 {level} 级（有效样本 {ess:.0f}）")
    V = stats["V"]
    wn = w / max(w.sum(), 1e-300)
    if box_prior:
        # 12-06 用 31 局大众场实测发现：盲盒总价很稳（均值约 32 万、标准差约 4.8 万），游戏像是按目标总价配盒子；
        # 逐件模型的 P50 平均差 47%，直接猜本场均值只差 14%。所以把逐件样本按「本场盒子总价」分布重新加权。
        m, sd = box_prior
        w2 = wn * np.exp(-0.5 * ((V - m) / sd) ** 2)
        ess2 = float(w2.sum() ** 2 / max((w2 * w2).sum(), 1e-300))
        if w2.sum() > 0 and ess2 >= 50:
            wn = w2 / w2.sum()
            ess = ess2
            notes.append(f"按本场实测盒子总价 {m:,.0f}±{sd:,.0f} 校正")
        else:
            notes.append(f"读到的局面和本场盒子总价 {m:,.0f}±{sd:,.0f} 对不上（有效样本 {ess2:.0f}），没校正")
    if st.ref_range and st.ref_range[0] > 0:
        # 参考估值下限是真实的硬下限（盲盒价值 ≥ 已揭示块候选价值最小值之和）。先验和线索冲突时容差会放宽，
        # 样本可能大半落在下限以下（12-05 第 3 局：下限 246,350，估值 E 只有 17.4 万，真值 364,950）：低于下限的样本抬到下限。
        L = float(st.ref_range[0])
        below = float(wn[V < L].sum())
        if below > 0:
            V = np.maximum(V, L)
            if below >= 0.05:
                notes.append(f"{below:.0%} 的样本低于游戏参考估值下限 {L:,.0f}，已按硬下限抬到 {L:,.0f}（先验偏低的信号）")
    res = Result(V, wn, stats if keep_stats else {}, ess, level,
                 (time.perf_counter() - t0) * 1000, notes)
    if keep_stats:
        res.stats = stats
    return res
