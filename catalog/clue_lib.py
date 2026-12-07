# -*- coding: utf-8 -*-
"""拍卖大亨 线索库

前提（用户判定）：不同场次只有价格区别，线索的星级和正文各场一致，所以线索库全局一份。
线索身份 = 归一化后的正文，揭晓值（"为?" 处的数字/品质）替换成 "?"。
"随机显示N件" 里的 N 和 "所有X级" 里的 X 属于身份的一部分，因为它们决定星级。

唯一数据源是 线索合集统计\线索.csv，三列：线索等级,线索正文,出现渠道（多个渠道用 / 连接）。

用法：
    lib = ClueLibrary.load(r"线索合集统计\线索.csv")
    r = lib.check("所有B级藏品的总占格数为12格", channel="BID", star=3)   # star 来自 clue_card_cv
    r["status"]         # known=库里有  new=第一次见（已追加一行）
    r["star_conflict"]  # 识别到的星级和库里不一致（OCR/CV 出错或游戏改版）
    r["constraint"]     # {"kind":"cells_eq","quality":"B","value":12}
    if lib.dirty: lib.save()

    m = MatchClues()                  # 每局一个
    m.redundant(r)                    # 选购前：这条聚合线索本局是否已知（已知就不必再买）
    m.add(r, source="个人选购", round_no=2)
"""
import csv, json, re, time, unicodedata, hashlib
from pathlib import Path

CATEGORIES = ["战术装备", "工业物资", "收藏纪念", "日用服饰", "服饰日用", "珠宝饰品", "音像文件"]
CAT_CANON = {"服饰日用": "日用服饰"}  # 游戏线索写「服饰日用」，图鉴写「日用服饰」
SYNONYMS = {  # OCR 与口语别名 -> 游戏正文用词
    "藏片": "藏品", "产品": "藏品", "产物": "藏品", "战格": "占格", "站格": "占格", "线案": "线索",
    "与": "和", "、": "和", "，": ",",
    "一件": "1件", "两件": "2件", "二件": "2件", "三件": "3件", "四件": "4件", "五件": "5件", "六件": "6件",
    "两种": "2种", "一种": "1种",
}
VAL = r"(?P<v>[\d.,]+)(?P<u>[kKmM万]?)"
REVEALED = re.compile(r"为([CBASZ]|[\d.,]+[kKmM万]?)(?=[格件]?$|[格件]?[,。])")


def to_number(v, u=""):
    return int(round(float(v.replace(",", "")) * {"k": 1e3, "K": 1e3, "m": 1e6, "M": 1e6, "万": 1e4}.get(u, 1)))


def normalize(text):
    t = unicodedata.normalize("NFKC", text)
    t = re.sub(r"^公共线索[:：]?", "", re.sub(r"\s+", "", t))
    for a, b in sorted(SYNONYMS.items(), key=lambda kv: -len(kv[0])):
        t = t.replace(a, b)
    t = t.rstrip("。.!！")
    return t + "?" if t.endswith("为") else t  # 表里漏写 "?" 的情况


def display_text(text):
    """入库用的正文：保留游戏原文措辞，只把揭晓值换成 ?，去掉句号和「公共线索：」前缀。"""
    t = re.sub(r"\s+", "", unicodedata.normalize("NFC", text))
    t = re.sub(r"^公共线索[:：]?", "", t).rstrip("。.!！")
    return re.sub(r"为([CBASZ]|[\d.,，]+[kKmM万]?)(?=[格件]?$)", "为?", t)


def key_of(norm):
    """把揭晓值换成 '?'，得到线索身份。"""
    return REVEALED.sub("为?", norm)


def revealed_value(norm):
    m = REVEALED.search(norm)
    return m.group(1) if m else None


def _fields(s):
    if "完整" in s: return ["outline", "quality", "category", "value"]
    return [f for w, f in (("轮廓", "outline"), ("品质", "quality"), ("品类", "category"), ("种类", "category")) if w in s]


RULES = [  # (kind, 正则) 按顺序匹配；作用在归一化后的正文上（揭晓前是 '?'，揭晓后是具体值）
    ("count_eq",   r"所有(?P<q>[CBASZ])级藏品的?总数量为(?P<x>\?|\d+)件?"),
    ("cells_eq",   r"所有(?P<q>[CBASZ])级藏品的?总占格数为(?P<x>\?|\d+)格?"),
    ("value_sum",  r"所有(?P<q>[CBASZ])级藏品的?总价值为(?P<x>\?|[\d.,]+[kKmM万]?)"),
    ("max_quality", r"本场藏品的?最高品质为(?P<x>\?|[CBASZ])"),
    ("top_quality_cells", r"随机(?P<n>\d+)件最高品质藏品的?占格数为(?P<x>\?|\d+)格?"),
    ("top_quality_value", r"随机(?P<n>\d+)件最高品质藏品的?价值为(?P<x>\?|[\d.,]+[kKmM万]?)"),
    ("max_cells_value", r"随机(?P<n>\d+)件占格最多藏品的?价值为(?P<x>\?|[\d.,]+[kKmM万]?)"),
    ("size_mean",  r"所有占格恰好为(?P<cells>\d+)格的藏品,?其平均单件价值为(?P<x>\?|[\d.,]+[kKmM万]?)"),
    ("qual_mean",  r"所有(?P<q>[CBASZ])级藏品的?平均单件价值为(?P<x>\?|[\d.,]+[kKmM万]?)"),
    ("cat_mean",   r"(?P<cat>" + "|".join(CATEGORIES) + r")类?藏品的?平均单件价值为(?P<x>\?|[\d.,]+[kKmM万]?)"),
    ("cat_sum",    r"(?P<cat>" + "|".join(CATEGORIES) + r")类?藏品的?总价值为(?P<x>\?|[\d.,]+[kKmM万]?)"),
    ("cat_count",  r"(?P<cat>" + "|".join(CATEGORIES) + r")类?藏品的?总数量为(?P<x>\?|\d+)"),
    ("reveal_cats_all", r"随机选择(?P<n>\d+)种品类,显示(?:所选|该)品类(?:全部|的所有)藏品的(?P<f>[轮廓品质类和完整信息]+)"),
    ("reveal_cat_all", r"(?:已揭示|显示)(?P<cat>" + "|".join(CATEGORIES) + r")(?:品类下全部|类?)藏品的(?P<f>[轮廓品质类和完整信息]+)"),
    ("reveal_quality_all", r"显示所有(?P<q>[CBASZ])级藏品的(?P<f>[轮廓品质类和完整信息]+)"),
    ("reveal_all", r"显示所有藏品的(?P<f>[轮廓品质类和完整信息]+)"),
    ("reveal_max_cells", r"随机显示(?P<n>\d+)件占格最多的?藏品的(?P<f>[轮廓品质类和完整信息]+)"),
    ("reveal_top_quality", r"随机显示(?P<n>\d+)件最高品质的?藏品的(?P<f>[轮廓品质类和完整信息]+)"),
    ("reveal_top_value", r"随机显示(?P<n>\d+)件最高价值的?藏品的(?P<f>[轮廓品质类和完整信息]+)"),
    ("reveal_random", r"随机显示(?P<n>\d+)件藏品的(?P<f>[轮廓品质类和完整信息]+)"),
]
AGGREGATE = {"count_eq", "cells_eq", "value_sum", "qual_mean", "max_quality", "cat_count", "cat_mean", "cat_sum", "size_mean"}


def parse(norm):
    for kind, pat in RULES:
        m = re.search(pat, norm)
        if not m: continue
        g, c = m.groupdict(), {"kind": kind}
        if g.get("q"): c["quality"] = g["q"]
        if g.get("cat"): c["category"] = CAT_CANON.get(g["cat"], g["cat"])
        if g.get("n"): c["n"] = int(g["n"])
        if g.get("cells"): c["cells"] = int(g["cells"])
        if g.get("f"): c["fields"] = _fields(g["f"])
        x = g.get("x")
        if x and x != "?":
            if kind == "max_quality": c["value"] = x
            else:
                mm = re.fullmatch(VAL, x); c["value"] = to_number(mm["v"], mm["u"])
        return c
    return {"kind": "unknown"}


CH_ORDER = ["BUY", "BID", "GIVEN"]
FIELDS = ["线索等级", "线索正文", "出现渠道"]


def merge_channels(*vals):
    chs = {c.strip().upper() for v in vals if v for c in re.split(r"[/、,，\s]+", v) if c.strip()}
    return "/".join([c for c in CH_ORDER if c in chs] + sorted(chs - set(CH_ORDER)))


class ClueLibrary:
    """唯一数据源：线索合集统计\\线索.csv（线索等级,线索正文,出现渠道）。
    一条线索一行；同一条线索在多个渠道出现过时，渠道用 / 连接，例如 BUY/BID。
    运行中遇到新线索会追加一行；见到已有线索的新渠道会合并进该行。"""

    def __init__(self, path, rows=None):
        self.path = Path(path)
        self.rows = rows or []            # [{"线索等级","线索正文","出现渠道"}]
        self.index = {}
        for i, r in enumerate(self.rows):
            self.index[key_of(normalize(r["线索正文"]))] = i
        self.dirty = False

    @classmethod
    def load(cls, path):
        p = Path(path)
        rows = []
        if p.exists():
            with open(p, encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    if r.get("线索正文"):
                        rows.append({k: (r.get(k) or "").strip() for k in FIELDS})
        return cls(p, rows)

    def save(self):
        with open(self.path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            w.writeheader(); w.writerows(self.rows)
        self.dirty = False

    def check(self, text, channel=None, star=None, add=True):
        """status: known=库里有；new=第一次见（add=True 时已追加，等你确认）。
        star_conflict: 识别到的星级与库里不一致。"""
        norm = normalize(text); key = key_of(norm); cons = parse(norm)
        i = self.index.get(key)
        if i is None:
            status = "new"
            if add:
                self.rows.append({"线索等级": "" if star is None else str(star), "线索正文": display_text(text),
                                  "出现渠道": merge_channels(channel)})
                self.index[key] = len(self.rows) - 1; self.dirty = True
            lib_star = star
        else:
            status = "known"; r = self.rows[i]
            lib_star = int(r["线索等级"]) if r["线索等级"].isdigit() else None
            if lib_star is None and star is not None:
                r["线索等级"] = str(star); lib_star = star; self.dirty = True
            if channel:
                m = merge_channels(r["出现渠道"], channel)
                if m != r["出现渠道"]: r["出现渠道"] = m; self.dirty = True
        conflict = star is not None and lib_star is not None and star != lib_star
        return {"status": status, "text": key, "star": lib_star, "star_conflict": conflict, "constraint": cons}

    def merge_csv(self, path):
        """把另一份同格式的表合并进来（同一条线索合并渠道，星级以库里为准，冲突返回）。"""
        other = ClueLibrary.load(path); conflicts = []
        for r in other.rows:
            st = int(r["线索等级"]) if r["线索等级"].isdigit() else None
            res = self.check(r["线索正文"], channel=r["出现渠道"], star=st)
            if res["star_conflict"]: conflicts.append((res["text"], res["star"], st))
        return conflicts


class MatchClues:
    """单局线索。聚合类线索（数量/占格/总价/均价/最高品质）一局只有一个答案，再买就是浪费；
    随机揭示类每次揭示的是不同藏品，不去重，由格位识别去重。"""
    def __init__(self):
        self.items, self.known = [], {}

    def redundant(self, r):
        return r["constraint"]["kind"] in AGGREGATE and r["text"] in self.known

    def add(self, r, source="", round_no=None):
        if self.redundant(r): return False
        if r["constraint"]["kind"] in AGGREGATE: self.known[r["text"]] = r["constraint"]
        self.items.append({**r, "source": source, "round": round_no}); return True

    def constraints(self):
        return [i["constraint"] for i in self.items if "value" in i["constraint"] or i["constraint"]["kind"].startswith("reveal")]


if __name__ == "__main__":
    import sys
    lib = ClueLibrary.load(sys.argv[1])          # python clue_lib.py 线索.csv [要合并的表.csv ...]
    for p in sys.argv[2:]:
        print("merge", p, "conflicts:", lib.merge_csv(p))
    if lib.dirty: lib.save()
    print(len(lib.rows), "clues;", sum(1 for r in lib.rows if not r["线索等级"]), "without star")
