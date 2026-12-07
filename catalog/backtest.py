# -*- coding: utf-8 -*-
"""真实对局回测：博主教学局（视频第 1 集 3:00~4:30）与用户大众场结算截图。
用法：python backtest.py"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from engine import Catalog, GameState, Block, Prior, estimate
from decision import bid_cap, walkaway_price

cat = Catalog.load(os.path.join(HERE, "catalog.json"))
# 教学局终局：参考估值 152,200~2,719,100；线索 C 级 20 件、最高品质 S、S 级 2 件；
# 「随机显示5件品质和品类」+ 公共线索揭示的块（只知品质/品类，不知尺寸）。真值 340,650，博主 280,000 拍下。
blocks = [Block(quality="S", category="日用服饰"), Block(quality="C", category="战术装备"),
          Block(quality="B", category="音像文件"), Block(quality="B"), Block(quality="A"), Block(quality="C")]
clues = [{"kind": "count_eq", "quality": "C", "value": 20}, {"kind": "max_quality", "value": "S"},
         {"kind": "count_eq", "quality": "S", "value": 2}]
CASES = [
    ("教学局终局", GameState(session="大众", ref_range=(152200, 2719100), blocks=blocks, clues=clues), 340650),
    ("教学局开局（只有区间）", GameState(session="大众", ref_range=(6000, 336000)), 340650),
    ("大众场 A（只有开局区间）", GameState(session="大众", ref_range=(72500, 483850)), 299600),
    ("大众场 B（只有开局区间）", GameState(session="大众", ref_range=(72500, 483850)), 313950),
]
# 富豪场 4 局（进阶技巧视频，2026-12 版）：板面块按截图人工读出，线索为当局已揭晓的聚合线索；
# 参考估值取最终拍卖时的数值（= 已揭示块的价值区间）。最后一列是博主用单格公式口算的估值。
B=lambda h,w,q: Block(h=h,w=w,quality=q)
M1=GameState(session="富豪", ref_range=(3020250,5394500), rotate_ok=True,
  blocks=[B(2,1,'Z'),B(1,1,'Z'),B(1,1,'S'),B(2,1,'S'),B(1,1,'S'),B(2,1,'S'),
          B(1,2,'A'),B(1,2,'A'),B(1,1,'A'),B(1,2,'A'),B(1,1,'A'),B(2,1,'A'),B(2,1,'C'),B(1,1,'C'),B(1,2,'B')],
  clues=[{"kind":"cells_eq","quality":"S","value":43},{"kind":"cat_mean","category":"战术装备","value":98000}])
M2=GameState(session="富豪", ref_range=(4194200,12381000), rotate_ok=True,
  blocks=[B(2,3,'Z'),B(2,3,'S'),B(1,2,'S'),B(3,2,'S'),B(3,4,'S'),B(2,1,'S'),B(1,2,'S'),B(1,2,'S'),
          B(1,2,'A'),B(1,1,'A'),B(1,1,'A'),B(1,1,'A'),B(3,2,'A'),B(2,1,'A'),B(1,1,'A'),B(1,1,'A'),B(1,1,'A'),B(2,1,'C'),B(1,1,'B'),
          Block(h=2,w=2),Block(h=2,w=2)],
  clues=[{"kind":"count_eq","quality":"A","value":15},{"kind":"size_mean","cells":2,"value":88776.67},{"kind":"cat_mean","category":"珠宝饰品","value":9212.5}])
M3=GameState(session="富豪", ref_range=(1500000,1500000), rotate_ok=True,
  blocks=[Block(h=2,w=1,quality='Z')],
  clues=[{"kind":"max_cells_value","n":1,"value":300},{"kind":"cat_mean","category":"珠宝饰品","value":1010},{"kind":"max_quality","value":"Z"}])
M4=GameState(session="富豪", ref_range=(1252550,13567500), rotate_ok=True,
  clues=[{"kind":"cells_eq","quality":"S","value":16},{"kind":"cells_eq","quality":"Z","value":2},{"kind":"cells_eq","quality":"B","value":3},
         {"kind":"count_eq","quality":"A","value":20},{"kind":"count_eq","quality":"Z","value":1},{"kind":"cat_mean","category":"工业物资","value":16691.67}])
RICH_CASES=[("富豪1 博主拍下(5,212,000)",M1,5079900,5600000),("富豪2 博主拍下(5,230,000)",M2,5968400,5500000),
       ("富豪3 他人5,200,000拍下",M3,3349800,3500000),("富豪4 他人4,247,000拍下",M4,3475350,3700000)]

if __name__ == "__main__":
    for name, st, truth in CASES:
        r = estimate(cat, st, seed=3)
        cap = bid_cap(r, 0.3)["cap"]
        print(f"{name}: E={r.mean:,.0f} P30={r.q(.3):,.0f} P50={r.q(.5):,.0f} 上限={cap:,} "
              f"真值={truth:,} 真值分位={r.weights[r.values <= truth].sum():.2f} 用时={r.ms:.0f}ms")
    # 对照：ZZZGG 式（图鉴均值、不用参考区间）
    pr = Prior.for_session("大众"); pr.beta = 0
    z = estimate(cat, GameState(session="大众", blocks=blocks, clues=clues), seed=3, prior=pr)
    print(f"对照 ZZZGG 式（教学局终局，学习前）：E={z.mean:,.0f}，期望×0.8 上限={z.mean*0.8:,.0f}，真值 340,650")
    print("富豪场（进阶技巧视频）")
    for name, st, truth, blog in RICH_CASES:
        r = estimate(cat, st, seed=3)
        cap = bid_cap(r, 0.3)["cap"]
        print(f"{name}: E={r.mean:,.0f} P50={r.q(.5):,.0f} 上限={cap:,} 真值={truth:,} "
              f"真值分位={r.weights[r.values <= truth].sum():.2f} 博主公式={blog:,}（误差 {blog/truth-1:+.0%}）")
