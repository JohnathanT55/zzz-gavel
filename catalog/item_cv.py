# -*- coding: utf-8 -*-
"""认出板面上「完整信息」揭示的藏品是哪一件：把块里的藏品图和图鉴图片做带透明遮罩的模板匹配。

  * 候选只在同品质、同尺寸（允许旋转）的藏品里找，一般 5~40 件。
  * 图鉴图片是 RGBA，按不透明部分裁边；板面上藏品图的长边约为一格边长的 0.6~0.95 倍，逐个尺度试。
  * 分数用去均值的归一化相关（TM_CCOEFF_NORMED，带遮罩），比不去均值的区分度高得多。
  * 最高分够高、且明显高于第二名才采用；否则返回 None（这块按「已知品质+尺寸」处理，不会更糟）。
"""
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SCALES = np.linspace(0.55, 1.0, 8)
MIN_SCORE = 0.55
MIN_MARGIN = 0.06

_tmpl = {}


def _template(item):
    iid = item["item_id"]
    if iid not in _tmpl:
        im = cv2.imdecode(np.fromfile(str(HERE / item["image"]), np.uint8), cv2.IMREAD_UNCHANGED)
        if im is None:
            _tmpl[iid] = None
            return None
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGRA)
        if im.shape[2] == 3:
            im = np.dstack([im, np.full(im.shape[:2], 255, np.uint8)])
        ys, xs = np.where(im[..., 3] > 40)
        _tmpl[iid] = im[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(ys) else None
    return _tmpl[iid]


def candidates(cat, qualities, h, w):
    qs = list(qualities)          # "B" 或 "CBASZ" 或 ["B", "A"]
    out = []
    for it in cat.items:
        if it["quality"] not in qs or not it.get("image"):
            continue
        if (it["h"], it["w"]) == (h, w) or (it["h"], it["w"]) == (w, h):
            out.append(it)
    return out


def score(crop, item, h, w):
    """crop：块的原分辨率截图（BGR）；h、w：块的格数。图鉴图按「放进块里」缩放，再乘 0.55~1.0 逐个尺度试。
    图鉴尺寸和块方向相反（旋转摆放）时，模板也转 90°。返回最好的匹配分数。"""
    t0 = _template(item)
    if t0 is None:
        return -1.0
    if (item["h"], item["w"]) != (h, w) and h != w:
        t0 = cv2.rotate(t0, cv2.ROTATE_90_CLOCKWISE)
    fit = min(crop.shape[0] / t0.shape[0], crop.shape[1] / t0.shape[1])
    best = -1.0
    for f in SCALES:
        sc = f * fit
        t = cv2.resize(t0, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        if t.shape[0] > crop.shape[0] or t.shape[1] > crop.shape[1] or min(t.shape[:2]) < 8:
            continue
        m = (t[..., 3] > 128).astype(np.uint8)
        if m.mean() < 0.15:
            continue
        res = cv2.matchTemplate(crop, np.ascontiguousarray(t[..., :3]), cv2.TM_CCOEFF_NORMED, mask=cv2.merge([m, m, m]))
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        best = max(best, float(res.max()))
    return best


def identify(board_bgr, block, cat, qualities=None, cols=12, rows=10):
    """block：board_cv 的块（r, c, h, w, quality）。qualities 不给就只在块的品质里找。
    返回 dict(item_id 或 None, score, second, note)。同一张图的多个条目（变体）不算互相竞争。"""
    H, W = board_bgr.shape[:2]
    cw, ch = W / cols, H / rows
    x0, y0 = int(block["c"] * cw) + 3, int(block["r"] * ch) + 3
    x1, y1 = int((block["c"] + block["w"]) * cw) - 3, int((block["r"] + block["h"]) * ch) - 3
    crop = board_bgr[y0:y1, x0:x1]
    cands = candidates(cat, qualities or block["quality"], block["h"], block["w"])
    if not cands or crop.size == 0:
        return {"item_id": None, "score": -1.0, "second": -1.0, "note": "图鉴里没有同品质同尺寸的藏品"}
    sc = sorted(((score(crop, it, block["h"], block["w"]), it) for it in cands), key=lambda x: -x[0])
    s1, it1 = sc[0]
    s2 = max([s for s, it in sc[1:] if it["image"] != it1["image"]] or [-1.0])
    same = [it for s, it in sc if it["image"] == it1["image"]]          # 同一张图的变体（如 Lv.40 / Lv.50）
    if s1 >= MIN_SCORE and s1 - s2 >= MIN_MARGIN:
        if len(same) > 1:
            return {"item_id": None, "cands": [it["item_id"] for it in same], "score": s1, "second": s2,
                    "note": f"{it1['name']} 等 {len(same)} 个同图变体（{'/'.join(format(it['value'], ',') for it in same)}，匹配 {s1:.2f}）"}
        return {"item_id": it1["item_id"], "score": s1, "second": s2,
                "note": f"{it1['name']}（{it1['value']:,}，匹配 {s1:.2f}，次高 {s2:.2f}）"}
    if s1 >= MIN_SCORE:
        # 几件长得很像（比如几种药剂瓶）：只在分数接近第一名的几件里抽，比「同品质同尺寸随便哪件」准得多
        near = [it for s, it in sc if s >= s1 - MIN_MARGIN]
        vals = sorted({it["value"] for it in near})
        return {"item_id": None, "cands": [it["item_id"] for it in near], "score": s1, "second": s2,
                "note": f"像 {'、'.join(it['name'] for it in near[:3])}{' 等' if len(near) > 3 else ''}"
                        f"（{vals[0]:,}{'~' + format(vals[-1], ',') if len(vals) > 1 else ''}，匹配 {s1:.2f}）"}
    return {"item_id": None, "score": s1, "second": s2, "note": f"没认出：最像 {it1['name']} {s1:.2f}"}
