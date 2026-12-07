# -*- coding: utf-8 -*-
"""看 AI（第二评判员）这几局表现：和规则意见一致多少、哪里不同、被硬约束压了几次、回答要多久。

    python catalog\\llm_review.py              今天的日志
    python catalog\\llm_review.py 20261206     指定日期
    python catalog\\llm_review.py 20261206 -v  另外逐条列出和规则不同的决定
数据来自 实测日志\\llm_<日期>.jsonl（每次问 AI 都会记一条），结算结果来自 实测日志\\<场次>.jsonl。
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

LOG = Path(__file__).resolve().parent.parent / "实测日志"


def _rule_and_ai(r):
    c, d = r.get("ctx") or {}, r.get("decision") or {}
    p = r.get("point")
    if p == "final":
        return (c.get("rule_advice") or {}).get("action"), d.get("action")
    if p == "clue":
        ra = (c.get("rule_plan") or {}).get("action")
        return ("skip" if ra == "done" else ra), d.get("action")
    return bool((c.get("rule_preempt") or {}).get("preempt")), bool(d.get("preempt"))


def review(day=None, verbose=False):
    day = day or time.strftime("%Y%m%d")
    p = LOG / f"llm_{day}.jsonl"
    if not p.exists():
        print(f"没有 {p.name}")
        return
    rows = [json.loads(l) for l in p.read_text("utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r.get("ok") and (r.get("ctx") or {}).get("session")]
    if not rows:
        print("这天没有成功的 AI 决定")
        return
    agree, total, guarded, ms = Counter(), Counter(), Counter(), []
    diffs = []
    for r in rows:
        pt = r["point"]
        rule, ai = _rule_and_ai(r)
        total[pt] += 1
        if rule == ai:
            agree[pt] += 1
        else:
            diffs.append(r)
        if (r.get("decision") or {}).get("guard"):
            guarded[pt] += 1
        ms.append(r.get("ms") or 0)
    name = {"clue": "选线索", "preempt": "提前竞拍", "final": "最终出价"}
    print(f"{day}：AI 共回答 {len(rows)} 次，平均 {sum(ms) / len(ms) / 1000:.1f} 秒，最慢 {max(ms) / 1000:.1f} 秒")
    for pt in ("clue", "preempt", "final"):
        if total[pt]:
            print(f"  {name[pt]}：{total[pt]} 次，和规则一致 {agree[pt]}（{agree[pt] / total[pt]:.0%}），"
                  f"不同 {total[pt] - agree[pt]}，被硬约束压过 {guarded[pt]}")
    if verbose and diffs:
        print("\n和规则不同的决定：")
        for r in diffs:
            rule, ai = _rule_and_ai(r)
            d = r.get("decision") or {}
            extra = f" 到 {d['target']:,}" if isinstance(d.get("target"), int) else ""
            extra += f"，最多跟到 {d['max_bid']:,}" if isinstance(d.get("max_bid"), int) else ""
            print(f"  {r.get('time')} {name[r['point']]}：规则 {rule} → AI {ai}{extra}（把握 {d.get('confidence')}）")
            print(f"      {d.get('reason', '')}" + (f"［硬约束：{'；'.join(d['guard'])}］" if d.get("guard") else ""))
    # 当天的结算：AI 决定的局输赢如何
    for s in ("大众", "新贵", "富豪"):
        f = LOG / f"{s}.jsonl"
        if not f.exists():
            continue
        g = [json.loads(l) for l in f.read_text("utf-8").splitlines() if l.strip()]
        d2 = f"{day[:4]}-{day[4:6]}-{day[6:]}"
        g = [x for x in g if str(x.get("time", "")).startswith(d2)]
        if g:
            print(f"\n{s}场当天 {len(g)} 局结算：")
            for x in g:
                e = x.get("est") or {}
                print(f"  {x['time'][11:16]} 盲盒 {x.get('box_value') or 0:,} 成交 {x.get('price') or 0:,}"
                      f"  我们上限 {e.get('cap') or 0:,}  真值分位 {e.get('truth_q')}  胜者 {x.get('winner') or '—'}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    review(args[0] if args else None, verbose="-v" in sys.argv)
