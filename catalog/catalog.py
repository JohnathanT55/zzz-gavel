"""拍卖大亨藏品图鉴加载与查询（对应方案第 6 节接口）。
依赖：Pillow、numpy。数据来自 dukezzz.com 拍卖图鉴（3.4.0，355 件）。
"""
import csv, json, os
import numpy as np
from PIL import Image

QUALITIES = ["C", "B", "A", "S", "Z"]
_HERE = os.path.dirname(os.path.abspath(__file__))


def _dhash(img, size=16):
    """差值哈希：对透明背景先铺黑底，再缩放到 (size+1)×size 灰度。"""
    img = img.convert("RGBA")
    bg = Image.new("RGBA", img.size, (0, 0, 0, 255))
    bg.alpha_composite(img)
    g = np.asarray(bg.convert("L").resize((size + 1, size), Image.LANCZOS), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()


class Catalog:
    def __init__(self, items, root):
        self.items = items
        self.root = root
        self.by_id = {it["item_id"]: it for it in items}
        self._hash = {}

    @classmethod
    def load(cls, path=None):
        path = path or os.path.join(_HERE, "catalog.json")
        with open(path, encoding="utf-8") as f:
            items = json.load(f)
        return cls(items, os.path.dirname(os.path.abspath(path)))

    def footprint_ok(self, it, w, h, rotate=False):
        """尺寸匹配。w=宽（列数），h=高（行数）。图鉴原始 size_raw 写作“高×宽”，已用结算截图确认。"""
        return (it["w"], it["h"]) == (w, h) or (rotate and (it["h"], it["w"]) == (w, h))

    def candidates(self, w=None, h=None, quality=None, type_=None, mode=None):
        """返回 [(item, prob)]。mode 为 public/rising/rich 时读对应掉率列，空则均匀分布。"""
        out = []
        for it in self.items:
            if w and h and not self.footprint_ok(it, w, h):
                continue
            if quality and it["quality"] != quality:
                continue
            if type_ and it["type"] != type_:
                continue
            out.append(it)
        col = {"public": "weight_public", "rising": "weight_rising", "rich": "weight_rich"}.get(mode)
        ws = [float(it.get(col) or 0) if col else 0.0 for it in out]
        if sum(ws) <= 0:
            ws = [1.0] * len(out)
        s = sum(ws)
        return [(it, wv / s) for it, wv in zip(out, ws)]

    def _item_hash(self, it):
        if it["item_id"] not in self._hash:
            self._hash[it["item_id"]] = _dhash(Image.open(os.path.join(self.root, it["image"])))
        return self._hash[it["item_id"]]

    def match_image(self, crop, w=None, h=None, quality=None, top_k=3):
        """把板面上一件藏品的截图与候选藏品图比对，返回 [(item, 汉明距离)]，距离越小越像。
        注意：部分藏品共用同一张图（例如同系列装备），需要结合尺寸和品质区分。"""
        q = _dhash(crop if isinstance(crop, Image.Image) else Image.open(crop))
        cands = [it for it, _ in self.candidates(w, h, quality)] or self.items
        scored = sorted(((it, int((self._item_hash(it) != q).sum())) for it in cands), key=lambda x: x[1])
        return scored[:top_k]


if __name__ == "__main__":
    cat = Catalog.load()
    print(len(cat.items), "件")
    for it, p in cat.candidates(2, 2, "Z")[:5]:
        print(it["name"], it["value"], round(p, 3))
