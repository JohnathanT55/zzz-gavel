# -*- coding: utf-8 -*-
"""实测结算日志：每个场次一个文件，参数只按本场次学习。

    from settle_log import log_settlement, summary
    log_settlement("大众", box_value=313950, price=280000, winner="我", my_role="叶瞬光",
                   counts={"C": 20, "B": 12, "A": 6, "S": 2}, cells=104,
                   est={"p50": 290000, "cap": 260000, "truth_q": 0.62}, formula=300000,
                   shots="实测截图/大众/第1局")
    summary("大众")

规则：
  * 日志写到 zzz拍卖/实测日志/<场次>.jsonl，场次之间不混。
  * 给了 counts（结算各品质件数）就更新该场次的先验（engine.Prior.learn），写回 catalog/priors.json 的该场次键。
  * 富豪场先验冻结（用户没开富豪场，参数来自视频），记录照写但不学习。
命令行：python settle_log.py summary 大众
"""
import json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from engine import Prior, SESSION_ALIAS  # noqa: E402

LOG_DIR = HERE.parent / "实测日志"


def log_settlement(session, box_value, price=None, winner=None, my_role=None, counts=None, cells=None,
                   est=None, formula=None, shots=None, note="", learn=True):
    session = SESSION_ALIAS.get(session, session)
    LOG_DIR.mkdir(exist_ok=True)
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "session": session, "box_value": box_value,
           "price": price, "winner": winner, "my_role": my_role, "counts": counts, "cells": cells,
           "est": est, "formula": formula, "shots": shots, "note": note, "learned": False}
    pr = Prior.for_session(session)
    if est is not None and "beta" not in est:
        rec["est"] = est = {**est, "beta": pr.beta}        # 记下这局估值用的 beta，自动校准只看同一 beta 下的局
    if learn and counts:
        if pr.learn(counts, cells):
            pr.save()
            rec["learned"] = True
    with open(LOG_DIR / f"{session}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if learn:
        msg = tune_beta(session)
        if msg:
            rec["beta_tuned"] = msg
    return rec


BETA_WINDOW, BETA_STEP, BETA_RANGE = 6, 0.1, (0.0, 1.5)


def tune_beta(session):
    """估值整体偏低 / 偏高时自动调 beta（同品质内偏向便宜货的程度）。
    看最近 6 局、用当前 beta 估的真值分位：平均 > 0.68（真值老在估值高处 = 低估）就把 beta 降 0.1，< 0.32 就升 0.1。
    换了 beta 之后旧局不再算数，要重新攒 6 局才会再动，不会来回抖。"""
    pr = Prior.for_session(session)
    if pr.frozen:
        return None
    qs = [r["est"]["truth_q"] for r in load(session)
          if (r.get("est") or {}).get("truth_q") is not None and abs(r["est"].get("beta", -1) - pr.beta) < 1e-6]
    qs = qs[-BETA_WINDOW:]
    if len(qs) < BETA_WINDOW:
        return None
    m = sum(qs) / len(qs)
    new = pr.beta - BETA_STEP if m > 0.68 else pr.beta + BETA_STEP if m < 0.32 else pr.beta
    new = round(min(max(new, BETA_RANGE[0]), BETA_RANGE[1]), 2)
    if new == pr.beta:
        return None
    old, pr.beta = pr.beta, new
    pr.save()
    return f"最近 {len(qs)} 局真值平均在估值 {m:.0%} 分位，beta {old} → {new}"


BOX_MIN_GAMES, BOX_SD_FLOOR, BOX_SD_INFLATE = 8, 30_000, 1.15


def box_prior(session):
    """本场次实测盲盒总价 (均值, 标准差)：不到 8 局返回 None。标准差放大 15%、至少 3 万，免得太自信。富豪场（冻结）不用。"""
    if Prior.for_session(session).frozen:
        return None
    v = [r["box_value"] for r in load(session) if isinstance(r.get("box_value"), (int, float)) and r["box_value"] > 0]
    if len(v) < BOX_MIN_GAMES:
        return None
    m = sum(v) / len(v)
    sd = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5
    return round(m), round(max(sd * BOX_SD_INFLATE, BOX_SD_FLOOR)), len(v)


def load(session):
    p = LOG_DIR / f"{SESSION_ALIAS.get(session, session)}.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text("utf-8").splitlines() if l.strip()]


def summary(session):
    rows = load(session)
    out = {"session": session, "games": len(rows)}
    qs = [r["est"]["truth_q"] for r in rows if r.get("est") and r["est"].get("truth_q") is not None]
    e = [r["est"]["p50"] / r["box_value"] - 1 for r in rows if r.get("est") and r["est"].get("p50")]
    fe = [r["formula"] / r["box_value"] - 1 for r in rows if r.get("formula")]
    if qs:
        out["truth_quantile_mean"] = round(sum(qs) / len(qs), 2)       # 校准良好时约 0.5
        out["below_cap_share"] = None
    if e:
        out["engine_p50_mae"] = round(sum(abs(x) for x in e) / len(e), 3)
    if fe:
        out["formula_mae"] = round(sum(abs(x) for x in fe) / len(fe), 3)
    caps = [(r["est"]["cap"], r["box_value"]) for r in rows if r.get("est") and r["est"].get("cap")]
    if caps:
        out["below_cap_share"] = round(sum(c <= v for c, v in caps) / len(caps), 2)  # 按上限出价不亏的比例
    pr = Prior.for_session(session)
    out["prior"] = pr.to_dict()
    return out


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "summary":
        print(json.dumps(summary(sys.argv[2]), ensure_ascii=False, indent=2))
    else:
        print(__doc__)
