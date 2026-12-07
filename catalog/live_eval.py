# -*- coding: utf-8 -*-
"""读屏准确率/耗时统计：读 live.py 写的 jsonl（可只取第 N 行之后），按阶段汇总。
用法：python live_eval.py 实测日志\\live_20261205.jsonl [起始行号] [--truth 5079900,5968400,...]"""
import json
import sys
from collections import defaultdict

import numpy as np


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    truth = []
    if "--truth" in sys.argv:
        truth = [int(x) for x in sys.argv[sys.argv.index("--truth") + 1].split(",")]
        args = [a for a in args if a != sys.argv[sys.argv.index("--truth") + 1]]
    path, start = args[0], int(args[1]) if len(args) > 1 else 0
    rows = [json.loads(l) for i, l in enumerate(open(path, encoding="utf-8")) if i >= start and l.strip()]
    ms = defaultdict(lambda: defaultdict(list))
    n = defaultdict(int)
    ref_ok = ref_n = 0
    price_ok = price_n = 0
    match = defaultdict(int)
    fallback = 0
    settles = []
    unm = []
    finals = defaultdict(int)
    for r in rows:
        ph = r.get("phase"); n[ph] += 1
        for k, v in (r.get("ms") or {}).items():
            if isinstance(v, (int, float)):
                ms[ph][k].append(v)
        if ph == "error":
            n["error"] += 0
        if ph in ("round", "final"):
            ref_n += 1
            ocr_ref = (r.get("ocr") or {}).get("ref", "")
            from live import parse_range
            ref_ok += parse_range(ocr_ref) is not None
            fallback += bool(r.get("fallback"))
            if (r.get("ms") or {}).get("ocr_n"):
                ms[ph]["ocr_main(实际读了)"].append(r["ms"]["ocr_main"])
            for c in r.get("cards") or []:
                if c.get("status") == "hidden":
                    match["hidden"] += 1
                    continue
                price_n += 1
                p = c.get("price")
                price_ok += bool(p) and p % 100 == 0 and 100 <= p <= 100_000
                match[c.get("status", "?")] += 1
                if c.get("status") == "unmatched" and len(unm) < 12:
                    unm.append(c.get("ocr"))
            if ph == "final":
                f = r.get("final") or {}
                finals["读到最高出价>0"] += max(f.get("bids") or [0]) > 0
                finals["读到我的出价>0"] += (f.get("my_bid") or 0) > 0
                finals["可出价次数 1..5"] += 1 <= (f.get("bids_left") or 0) <= 5
        if ph == "settle" and not r.get("pending") and r.get("box_value"):
            settles.append((r.get("box_value"), r.get("paid")))
    print("帧数：", dict(n))
    print("耗时（ms，平均/P90/最大）：")
    for ph, d in ms.items():
        print(" ", ph, "  ".join(f"{k}={np.mean(v):.0f}/{np.percentile(v, 90):.0f}/{max(v):.0f}" for k, v in d.items()))
    if ref_n:
        print(f"参考估值解析成功 {ref_ok}/{ref_n} = {ref_ok / ref_n:.0%}；估值触发兜底 {fallback}/{ref_n} = {fallback / ref_n:.0%}")
    if price_n:
        print(f"线索卡价格合理 {price_ok}/{price_n} = {price_ok / price_n:.0%}；卡片状态 {dict(match)}")
    if n.get("final"):
        print("最终竞拍：", {k: f"{v}/{n['final']}" for k, v in finals.items()})
    print("未匹配的卡片原文（前 12 条）：", unm)
    print("结算（确认后的读数）：", sorted(set(settles)))
    if truth:
        got = {b for b, _ in settles}
        print("结算真值命中：", {t: (t in got) for t in truth})


if __name__ == "__main__":
    main()
