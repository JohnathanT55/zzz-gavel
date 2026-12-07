# -*- coding: utf-8 -*-
"""板面 12×10 读格：每格判成 空 / 品质色块 / 灰块（只知轮廓）/ 虚线框（只知品质和位置），再把同一件藏品的格子拼成块。
纯 OpenCV 规则，单次 < 30 ms。"""
import cv2
import numpy as np
from pathlib import Path

CELL = 48                      # 板面统一缩放到每格 48 px 再判断，和分辨率无关
COLS, ROWS = 12, 10
Q_BY_HUE = [(10, 35, "S"), (35, 90, "C"), (90, 122, "B"), (122, 165, "A")]  # 其余（红）为 Z


def _q_of_hue(h):
    for a, b, q in Q_BY_HUE:
        if a <= h < b:
            return q
    return "Z"


def _hue_mode(hsv_px):
    """饱和像素的色相众数（按品质区间投票），返回品质字母和票数占比。"""
    if len(hsv_px) == 0:
        return None, 0.0
    votes = {}
    for h in hsv_px[:, 0]:
        q = _q_of_hue(int(h))
        votes[q] = votes.get(q, 0) + 1
    q, n = max(votes.items(), key=lambda x: x[1])
    return q, n / len(hsv_px)


def classify_cells(board_bgr):
    """返回 10×12 的格状态：'.' 空，'G' 灰块，'Q'（C/B/A/S/Z）实心品质块，'q'（小写）虚线框。"""
    b = cv2.resize(board_bgr, (COLS * CELL, ROWS * CELL), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)
    grid = []
    for r in range(ROWS):
        row = []
        for c in range(COLS):
            cell = hsv[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL]
            inner = cell[9:39, 9:39].reshape(-1, 3)
            ring = np.concatenate([cell[2:7, 2:46].reshape(-1, 3), cell[41:46, 2:46].reshape(-1, 3),
                                   cell[7:41, 2:7].reshape(-1, 3), cell[7:41, 41:46].reshape(-1, 3)])
            sat_in = inner[(inner[:, 1] > 80) & (inner[:, 2] > 70)]
            sat_ring = ring[(ring[:, 1] > 80) & (ring[:, 2] > 90)]
            f_in = len(sat_in) / len(inner)
            dark_in = float((inner[:, 2] < 55).mean())
            grey_in = float(((inner[:, 1] < 45) & (inner[:, 2] > 110) & (inner[:, 2] < 235)).mean())
            if f_in > 0.30:
                # 实心块：优先用外圈色相（完整揭示的藏品中间是图片，外圈仍是底色）
                q, share = _hue_mode(sat_ring if len(sat_ring) > 40 else sat_in)
                row.append(q)
            elif grey_in > 0.55:
                row.append("G")
            elif dark_in > 0.5 and len(sat_ring) / len(ring) > 0.12:
                q, _ = _hue_mode(sat_ring)
                row.append(q.lower())
            else:
                row.append(".")
        grid.append(row)
    return grid, b


def _seam(v, r, c, dr, dc):
    """原分辨率上看相邻两格之间有没有「缝」：不同藏品之间是一条贯穿整条边的暗线，同一件内部没有。
    带宽 ±12% 格；暗像素 = 比所在行（列）中位数暗 45% 以上或 < 60。返回最暗那条直线上暗像素占比。
    只看「贯穿整条边的直线」，藏品图里的黑描边、品类图标都不会被当成缝。"""
    H, W = v.shape
    ch, cw = H / ROWS, W / COLS
    if dc:
        x = int((c + 1) * cw); hb = max(3, int(0.12 * cw))
        band = v[int(r * ch + 0.1 * ch):int((r + 1) * ch - 0.1 * ch), x - hb:x + hb]
        med = np.median(band, 1, keepdims=True)
        return float(((band < 0.55 * med) | (band < 60)).mean(0).max())
    y = int((r + 1) * ch); hb = max(3, int(0.12 * ch))
    band = v[y - hb:y + hb, int(c * cw + 0.1 * cw):int((c + 1) * cw - 0.1 * cw)]
    med = np.median(band, 0, keepdims=True)
    return float(((band < 0.55 * med) | (band < 60)).mean(1).max())


SEAM = 0.85


def _gradient(v, r0, c0, h, w):
    """「完整信息」揭示的藏品底板是上暗下亮的渐变（约 +40~80），普通色块上下一样亮（±3）。
    取块左右两条内侧竖条，比较底部 20% 和顶部 20% 的亮度中位数。"""
    H, W = v.shape
    ch, cw = H / ROWS, W / COLS
    y0, y1 = int(r0 * ch + 0.12 * ch), int((r0 + h) * ch - 0.12 * ch)
    x0, x1 = int(c0 * cw + 0.12 * cw), int((c0 + w) * cw - 0.12 * cw)
    sw = max(3, int(0.08 * cw))
    st = np.concatenate([v[y0:y1, x0:x0 + sw], v[y0:y1, x1 - sw:x1]], 1)
    n = max(2, int(0.2 * (y1 - y0)))
    return float(np.median(st[-n:]) - np.median(st[:n]))


REVEALED_GRAD = 20


def _is_dashed(v, r0, c0, h, w):
    """虚线框：外框亮线是断续的。沿块的外框内侧 3 px 取一圈亮度，数亮/暗切换次数。"""
    y0, x0, y1, x1 = r0 * CELL + 3, c0 * CELL + 3, (r0 + h) * CELL - 4, (c0 + w) * CELL - 4
    line = np.r_[v[y0, x0 + 6:x1 - 6], v[y1, x0 + 6:x1 - 6], v[y0 + 6:y1 - 6, x0], v[y0 + 6:y1 - 6, x1]]
    if len(line) < 20:
        return False
    thr = (np.percentile(line, 90) + np.percentile(line, 10)) / 2
    bright = line > thr
    flips = int(np.count_nonzero(bright[1:] != bright[:-1]))
    contrast = np.percentile(line, 90) - np.percentile(line, 10)
    return contrast > 40 and flips >= 3 * (h + w)


def read_board(board_bgr):
    """返回 (grid, blocks)。block = {r, c, h, w, kind: 'fill'|'grey'|'dashed'|'item', quality, cells, rect}
    kind 'item' = 完整信息揭示的藏品（底板渐变 + 藏品图），可再用 item_cv.identify 认出是哪一件。"""
    grid, b = classify_cells(board_bgr)
    v = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2HSV)[..., 2].astype(np.float32)   # 原分辨率：缝只有 2~3 px
    vb = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)[..., 2].astype(np.float32)          # 48 px/格（虚线框判断用）
    H, W = v.shape
    ch, cw = H / ROWS, W / COLS
    # 「.」但不是空槽（揭示藏品的图是黑/灰色时会这样）：记成「?」，可以并进相邻的块
    for r in range(ROWS):
        for c in range(COLS):
            if grid[r][c] == ".":
                cell = v[int(r * ch + 0.15 * ch):int((r + 1) * ch - 0.15 * ch), int(c * cw + 0.15 * cw):int((c + 1) * cw - 0.15 * cw)]
                if (cell < 60).mean() < 0.9 and (cell > 90).mean() > 0.5:
                    grid[r][c] = "?"
    parent = {(r, c): (r, c) for r in range(ROWS) for c in range(COLS)}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in range(ROWS):
        for c in range(COLS):
            s = grid[r][c]
            if s == ".":
                continue
            for dr, dc in ((0, 1), (1, 0)):
                r2, c2 = r + dr, c + dc
                if r2 >= ROWS or c2 >= COLS or grid[r2][c2] == ".":
                    continue
                s2 = grid[r2][c2]
                if s.islower() and s2.islower():
                    ok = s == s2                       # 虚线框同色相邻视为同一个框
                else:
                    ok = _seam(v, r, c, dr, dc) < SEAM  # 实心/灰/揭示块：没有缝就是同一件
                if ok:
                    parent[find((r2, c2))] = find((r, c))
    comps = {}
    for r in range(ROWS):
        for c in range(COLS):
            if grid[r][c] != ".":
                comps.setdefault(find((r, c)), []).append((r, c))
    blocks = []
    for cells in comps.values():
        rs = [x[0] for x in cells]; cs = [x[1] for x in cells]
        r0, c0 = min(rs), min(cs); h, w = max(rs) - r0 + 1, max(cs) - c0 + 1
        letters = [grid[r][c] for r, c in cells]
        if all(x == "?" for x in letters):
            continue                                   # 孤立的「?」：多半是遮挡/特效，不当成藏品
        qs = [x for x in letters if x not in "G?"]
        s = max(set(qs), key=qs.count) if qs else "G"
        if s.islower():
            kind = "dashed"
        elif s == "G":
            kind = "grey"
            if _is_dashed(vb, r0, c0, h, w):
                # 灰色虚线小框 + 品类图标 = 只揭示了品类和位置，尺寸未知（不是 1×1 的灰块）
                blocks.append({"r": r0, "c": c0, "h": h, "w": w, "kind": "grey", "dashed": True, "quality": None,
                               "cells": len(cells), "rect": len(cells) == h * w})
                continue
        elif _gradient(v, r0, c0, h, w) >= REVEALED_GRAD:
            kind = "item"
        else:
            kind = "dashed" if _is_dashed(vb, r0, c0, h, w) else "fill"
        blocks.append({"r": r0, "c": c0, "h": h, "w": w, "kind": kind,
                       "quality": None if s == "G" else s.upper(), "cells": len(cells),
                       "rect": len(cells) == h * w})
    for blk in blocks:
        if blk["kind"] in ("fill", "grey", "dashed"):      # 虚线框里也有品类图标（「已揭示 X 品类下全部藏品的品质与品类」）
            cat, _ = block_category(board_bgr, blk)
            if cat:
                blk["category"] = cat
    blocks.sort(key=lambda x: (x["r"], x["c"]))
    return grid, blocks


def to_engine_blocks(blocks):
    """转成 engine.Block：实心块知道尺寸和品质；灰块只知尺寸；虚线框只知品质（尺寸未知）。"""
    from engine import Block
    out = []
    for b in blocks:
        if b["kind"] == "item" and b.get("item_id"):
            out.append(Block(h=b["h"], w=b["w"], quality=b["quality"], item_id=b["item_id"]))
        elif b["kind"] in ("fill", "item"):
            blk = Block(h=b["h"], w=b["w"], quality=b["quality"]) if b["rect"] else Block(quality=b["quality"])
            blk.category = b.get("category")
            if b.get("cands"):
                blk.cands = b["cands"]
            out.append(blk)
        elif b["kind"] == "grey":
            if b.get("dashed"):
                out.append(Block(category=b.get("category")))      # 尺寸未知
            else:
                out.append(Block(h=b["h"], w=b["w"], category=b.get("category")))
        else:
            out.append(Block(quality=b["quality"], category=b.get("category")))
    return out


def draw(board_bgr, blocks):
    b = cv2.resize(board_bgr, (COLS * CELL, ROWS * CELL))
    for k in blocks:
        x0, y0 = k["c"] * CELL, k["r"] * CELL
        col = (255, 255, 255) if k["rect"] else (0, 0, 255)
        cv2.rectangle(b, (x0 + 2, y0 + 2), (x0 + k["w"] * CELL - 3, y0 + k["h"] * CELL - 3), col, 2)
        cv2.putText(b, f"{k['quality'] or 'G'}{'d' if k['kind']=='dashed' else ''}", (x0 + 5, y0 + 18), 0, 0.5, (255, 255, 255), 2)
    return b


# ---------------------------------------------------------------------------
# 品类图标（板面块中间的灰白小图标）：模板来自游戏「筛选藏品」面板，见 cat_icons/*.png
# ---------------------------------------------------------------------------
_ICONS = None


def _norm_mask(m, S=48):
    ys, xs = np.where(m > 0)
    if len(ys) < 30:
        return None
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = m.shape
    sc = S / max(h, w)
    m = cv2.resize(m, (max(1, round(w * sc)), max(1, round(h * sc))), interpolation=cv2.INTER_AREA)
    out = np.zeros((S, S), bool)
    y0, x0 = (S - m.shape[0]) // 2, (S - m.shape[1]) // 2
    out[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] = m > 127
    return out


def _icons(kind=""):
    """kind="" 彩色块用的模板（cat_icons/）；kind="grey" 灰色虚线小框用的模板（cat_icons_grey/，从实拍截下来的）。"""
    global _ICONS
    if _ICONS is None:
        _ICONS = {}
    if kind == "grey_synth" and kind not in _ICONS:
        # 还没实拍到的品类：灰色虚线框里的图标只露出上面约 3/4（下半截被框里的暗底吃掉），
        # 用彩色模板截上面 70% / 75% / 80% 当替身。用已有的 3 类实拍图验证过：自己那类 0.62~0.91，别的类最高 0.55。
        d = {}
        for k, ts in _icons("").items():
            for f in (Path(__file__).resolve().parent / "cat_icons").glob(f"{k}*.png"):
                a = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_GRAYSCALE)
                if a is None:
                    continue
                ys, xs = np.where(a > 127)
                a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                d[k] = d.get(k, []) + [_norm_mask(a[:max(2, round(a.shape[0] * fr))]) for fr in (0.7, 0.75, 0.8)]
        _ICONS[kind] = d
    if kind not in _ICONS:
        d = {}
        for f in (Path(__file__).resolve().parent / ("cat_icons" + (f"_{kind}" if kind else ""))).glob("*.png"):
            m = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                d[f.stem.split("_")[0]] = d.get(f.stem.split("_")[0], []) + [_norm_mask(m)]
        _ICONS[kind] = d
    return _ICONS[kind]


def icon_mask(board_bgr, blk):
    """块中间的图标像素（二值图，原尺寸）；没有返回 None。"""
    H, W = board_bgr.shape[:2]
    ch, cw = H / ROWS, W / COLS
    y0, y1 = int(blk["r"] * ch + 0.1 * ch), int((blk["r"] + blk["h"]) * ch - 0.1 * ch)
    x0, x1 = int(blk["c"] * cw + 0.1 * cw), int((blk["c"] + blk["w"]) * cw - 0.1 * cw)
    hsv = cv2.cvtColor(board_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    if blk.get("kind") == "grey":
        m = hsv[..., 2] > np.median(hsv[..., 2]) + 40
    else:
        m = (hsv[..., 1] < 70) & (hsv[..., 2] > 120)
    m = m.astype(np.uint8) * 255
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None
    cy, cx = m.shape[0] / 2, m.shape[1] / 2
    keep = np.zeros_like(m)
    for i in range(1, n):
        bx, by, bw, bh, a = st[i]
        if a >= 0.002 * m.size and abs(by + bh / 2 - cy) < 0.35 * cw and abs(bx + bw / 2 - cx) < 0.35 * cw:
            keep[lab == i] = 255
    if (keep > 0).sum() < 0.03 * cw * cw:
        return None
    return keep


ICON_IOU, ICON_MARGIN = 0.65, 0.15


def block_category(board_bgr, blk):
    """块中间的品类图标 → (品类, 分数)；没有图标或认不准返回 (None, 分数)。
    彩色块：图标 = 低饱和亮像素；灰块（只知轮廓）：图标 = 比底色亮很多的像素。只取靠近块中心的连通块。
    灰色虚线小框（只揭示品类）的图标画法不同，先和 cat_icons_grey/ 里实拍的模板比。"""
    keep = icon_mask(board_bgr, blk)
    if keep is None:
        return None, 0.0
    nm = _norm_mask(keep)
    if nm is None:
        return None, 0.0
    dashed = blk.get("kind") == "grey" and blk.get("dashed")
    sets = ([("grey", 0.7, 0.1), ("grey_synth", 0.6, 0.1)] if dashed else []) + [("", ICON_IOU, ICON_MARGIN)]
    best = 0.0
    for kind, iou, margin in sets:
        if kind == "grey_synth":
            # 实拍模板已有的品类不再用替身（免得实拍认不出时被替身硬凑上）
            real = set(_icons("grey"))
            pool = {k: v for k, v in _icons("grey_synth").items() if k not in real}
            allk = _icons("grey_synth")
        else:
            pool = allk = _icons(kind)
        sc = sorted(((max((nm & t).sum() / max(1, (nm | t).sum()) for t in ts if t is not None), k)
                     for k, ts in allk.items() if any(t is not None for t in ts)), reverse=True)
        if kind == "grey_synth":
            if sc and sc[0][1] in pool:
                (s1, k1), s2 = sc[0], (sc[1][0] if len(sc) > 1 else 0.0)
                if s1 >= iou and s1 - s2 >= margin:
                    blk["cat_src"] = "替身模板"
                    return k1, float(s1)
            continue
        if not sc:
            continue
        (s1, k1), s2 = sc[0], (sc[1][0] if len(sc) > 1 else 0.0)
        if s1 >= iou and s1 - s2 >= margin:
            return k1, float(s1)
        best = max(best, float(s1))
    return None, best
