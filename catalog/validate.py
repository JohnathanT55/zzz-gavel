# -*- coding: utf-8 -*-
"""引擎自检：模拟对局校准 + 耗时。真值盒子按场次先验生成，从真值推出线索，再看真值落在后验的哪个分位。"""
import sys, time, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from engine import *

import os
cat = Catalog.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'catalog.json'))
rng = np.random.default_rng(7)
KINDS = ["count_eq", "cells_eq", "value_sum", "max_quality"]

def truth_boxes(session, n):
    stats, _ = simulate(cat, GameState(session=session), Prior.for_session(session), n, rng)
    return stats

def run(session, trials=150, nclues=(0, 3)):
    T = truth_boxes(session, trials)
    ranks, widths, ms = [], [], []
    for i in range(trials):
        V = T["V"][i]
        clues = []
        k = rng.integers(nclues[0], nclues[1] + 1)
        for _ in range(k):
            kind = KINDS[rng.integers(len(KINDS))]
            q = "CBASZ"[rng.integers(0, 4 if session == "大众" else 5)]
            if kind == "count_eq": clues.append({"kind": kind, "quality": q, "value": int(T[f"cnt_{q}"][i])})
            if kind == "cells_eq": clues.append({"kind": kind, "quality": q, "value": int(T[f"cells_{q}"][i])})
            if kind == "value_sum": clues.append({"kind": kind, "quality": q, "value": float(T[f"val_{q}"][i])})
            if kind == "max_quality": clues.append({"kind": kind, "value": "CBASZ"[T["maxq"][i]]})
        r = estimate(cat, GameState(session=session, clues=clues), n=20000)
        ranks.append(float(np.sum(r.weights[r.values <= V])))
        widths.append((r.q(.9) - r.q(.1)) / max(r.mean, 1))
        ms.append(r.ms)
    ranks = np.array(ranks)
    return {"session": session, "P(V<=P30)": round(float((ranks <= .3).mean()), 3),
            "P(V<=P50)": round(float((ranks <= .5).mean()), 3), "P(V<=P90)": round(float((ranks <= .9).mean()), 3),
            "rel_width_P10_P90": round(float(np.median(widths)), 2), "ms_median": round(float(np.median(ms))),
            "ms_max": round(float(np.max(ms)))}

if __name__ == "__main__":
    for s in ["大众", "新贵", "富豪"]:
        print("无线索", run(s, 80, (0, 0)))
        print("1~3 条聚合线索", run(s, 150, (1, 3)))
