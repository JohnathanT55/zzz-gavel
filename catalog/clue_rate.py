# -*- coding: utf-8 -*-
"""买线索折算系数的校准：用实测日志里「线索揭晓前后估值误差的实际变化」修正 clue_rate.json 的初值。

思路
  * 排序时每条线索有一个预测值 std_drop（买了它估值标准差会降多少）。
  * 结算后知道真值，就能算这条线索揭晓前后 |估值 − 真值| 实际降了多少。
  * 估值近似正态时，标准差降 d，平均绝对误差约降 0.8×d。实际降幅 / (0.8×预测降幅) 的中位数 = 倍数 m：
    m < 1 说明这类局面里线索没预测的那么有用（该少买），m > 1 说明更有用。
  * 每个「角色|场次」单独统计，和初值（m = 1，即你的感觉）按样本数加权：
    m_用 = (n×m_实测 + K×1) / (n + K)，K = 8。样本越多越以实测为准。
用法：python clue_rate.py            # 读 实测日志\\live_*.jsonl，写回 clue_rate.json 的「学习」段并打印
"""
import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG_DIR = HERE.parent / "实测日志"
RATE_FILE = HERE / "clue_rate.json"
K_PRIOR = 8          # 初值相当于多少条实测样本
M_CLIP = (0.0, 3.0)


def _games(paths):
    """把逐帧日志切成一局一局：遇到读数确认过的结算（有 truth_quantile 或连续两帧同值）就结束一局。"""
    cur, last_settle = [], None
    for p in paths:
        for line in open(p, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            ph = r.get("phase")
            if ph in ("round", "final") and "estimate" in r:
                cur.append(r)
            elif ph == "settle" and r.get("box_value"):
                key = (r.get("box_value"), r.get("paid"))
                if cur and ("truth_quantile" in r or key == last_settle):
                    yield cur, r["box_value"]
                    cur = []
                last_settle = key
            elif ph == "lobby":
                cur = []


def _revealed(r):
    return {c.get("text"): c.get("channel") for c in r.get("cards", []) if c.get("status") == "revealed" and c.get("text")}


def samples(paths):
    """每条揭晓的线索一个样本：(角色|场次, 预测 std_drop, 实际 |误差| 降幅)。"""
    out, dup = [], set()
    for reps, truth in _games(paths):
        seen, pred = set(), {}
        for i, r in enumerate(reps):
            for o in r.get("clue_rank", []):
                if o.get("text") and o.get("std_drop") is not None:
                    pred[o["text"]] = o["std_drop"]
            for t, ch in _revealed(r).items():
                if t in seen:
                    continue
                seen.add(t)
                if t not in pred or i == 0:
                    continue          # 没出现在可买列表里（多半是公示）：没有预测值，不计
                before = [x["estimate"]["mean"] for x in reps[max(0, i - 3):i]]
                after = [x["estimate"]["mean"] for x in reps[i:i + 3]]
                if not before or not after:
                    continue
                eb = abs(sum(before) / len(before) - truth)
                ea = abs(sum(after) / len(after) - truth)
                if (truth, t) in dup:
                    continue          # 同一局视频反复回放测试会重复出现
                dup.add((truth, t))
                role = (r.get("reason") or {}).get("role") or "未选"
                out.append({"key": f"{role}|{r.get('session') or '大众'}", "text": t, "channel": ch,
                            "pred": float(pred[t]), "real": eb - ea})
    return out


def calibrate(paths=None, write=True):
    paths = paths or sorted(glob.glob(str(LOG_DIR / "live_*.jsonl")))
    S = samples(paths)
    learned = {}
    for key in sorted({s["key"] for s in S}):
        xs = [s for s in S if s["key"] == key]
        # 每条样本的比值先截到 [-3, 3] 再取中位数：同一帧里板面也在变，单条噪声很大，用中位数抗异常值
        ratios = sorted(min(max(s["real"] / (0.8 * s["pred"]), -3.0), 3.0) for s in xs if s["pred"] > 0)
        if not ratios:
            continue
        mid = len(ratios) // 2
        m = ratios[mid] if len(ratios) % 2 else (ratios[mid - 1] + ratios[mid]) / 2
        m = min(max(m, M_CLIP[0]), M_CLIP[1])
        n = len(xs)
        learned[key] = {"n": n, "m_实测": round(m, 3), "m_用": round((n * m + K_PRIOR) / (n + K_PRIOR), 3)}
    if write:
        t = json.loads(RATE_FILE.read_text("utf-8")) if RATE_FILE.exists() else {"默认": 0.25}
        t["学习"] = learned
        t["学习说明"] = (f"m_用 = (n×m_实测 + {K_PRIOR}) / (n + {K_PRIOR})；实际用的系数 = 初值 × m_用。"
                       "m_实测 = 各条线索「揭晓前后 |估值−真值| 实际降幅 ÷ (0.8 × 预测的标准差降幅)」的中位数。由 clue_rate.py 自动写入，别手改。")
        RATE_FILE.write_text(json.dumps(t, ensure_ascii=False, indent=2), "utf-8")
    return learned, S


if __name__ == "__main__":
    learned, S = calibrate(sys.argv[1:] or None)
    print(f"样本 {len(S)} 条")
    for k, v in learned.items():
        print(f"  {k}: n={v['n']}  实测倍数 {v['m_实测']}  采用倍数 {v['m_用']}")
