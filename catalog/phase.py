# -*- coding: utf-8 -*-
"""界面阶段判别：固定 UI 字样做模板匹配（灰度、按 1280×720 基准缩放），单次 < 10 ms。
阶段：lobby（选场）/ round（回合：线索选购、线索拍卖、公共线索）/ final（最终拍卖）/ settle（结算）/ other（过场动画、弹窗）。"""
from pathlib import Path
import cv2
import numpy as np
from layout import ROI, crop, fit_169, BASE_W

REF_DIR = Path(__file__).with_name("live_ref")
# 模板名 -> (搜索区域, 阈值)。搜索区域比模板四周各放宽 12 px，容忍轻微偏移。
CHECKS = {
    "settle": ("settle_label.png", (283, 284, 407, 328), 0.55),
    "final": ("final_label.png", (906, 592, 1044, 642), 0.6),   # 「可出价次数」
    "round": ("ref_label.png", (383, 74, 517, 122), 0.55),
    "lobby": ("lobby_header.png", (328, 102, 442, 150), 0.55),
}
SESSIONS = {"大众": (195, 460), "新贵": (505, 775), "富豪": (815, 1090)}
_tpl = {}


def _gray_base(img):
    """把客户区 16:9 部分缩放到 1280×720 灰度。"""
    x0, y0, w, h = fit_169(img.shape[1], img.shape[0])
    g = cv2.cvtColor(img[y0:y0 + h, x0:x0 + w], cv2.COLOR_BGR2GRAY)
    if w != BASE_W:
        g = cv2.resize(g, (1280, 720), interpolation=cv2.INTER_AREA)
    return g


def _load():
    if not _tpl:
        for k, (f, _, _) in CHECKS.items():
            t = cv2.imdecode(np.fromfile(str(REF_DIR / f), np.uint8), cv2.IMREAD_GRAYSCALE)   # 中文路径下 cv2.imread 会返回 None
            _tpl[k] = t
    return _tpl


def detect(img):
    """返回 (phase, scores)。按 settle > final > round > lobby 的优先级取第一个过阈值的。"""
    tpl = _load(); g = _gray_base(img); scores = {}
    for k, (_, (a, b, c, d), thr) in CHECKS.items():
        res = cv2.matchTemplate(g[b:d, a:c], tpl[k], cv2.TM_CCOEFF_NORMED)
        scores[k] = float(res.max())
    for k in ("settle", "final", "round", "lobby"):
        if scores[k] >= CHECKS[k][2]:
            return k, scores
    return "other", scores


def lobby_session(img):
    """选场界面：被选中的场次卡片有黄绿色描边。"""
    x0, y0, w, h = fit_169(img.shape[1], img.shape[0])
    base = cv2.resize(img[y0:y0 + h, x0:x0 + w], (1280, 720))
    hsv = cv2.cvtColor(base, cv2.COLOR_BGR2HSV)
    lime = cv2.inRange(hsv, (28, 120, 150), (45, 255, 255))
    best, n = None, 0
    for s, (a, b) in SESSIONS.items():
        k = int(lime[190:600, a - 8:b + 8].sum() // 255)
        if k > n:
            best, n = s, k
    return best if n > 400 else None
