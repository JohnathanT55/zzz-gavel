# -*- coding: utf-8 -*-
"""拍卖大亨 实时读屏 pipeline（只读）：抓屏 → 阶段 → 板面/线索卡/数字 → 估值 → 建议，每一步计时。

用法（在 catalog 目录下）：
    python live.py --watch                 # 实机：每秒看一次游戏窗口，画面变化才重算
    python live.py --image 截图.png        # 单张截图
    python live.py --video 视频.mp4 --step 30   # 离线回放视频（每 30 帧取一帧）
常用选项：--session 大众|新贵|富豪（不填则从选场界面或线索价格自动判断）  --no-cloud（不用云端 OCR 兜底）
          --save-frames（把每次分析的原图存到 实测截图\\自动\\，供标定 ROI）
输出：控制台看板 + 实测日志\\live_<日期>.jsonl（每次分析的识别结果、建议和各步耗时）。
"""
import argparse
import difflib
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from layout import ROI, crop, card_rois, final_row, fit_169, BOARD_COLS, BOARD_ROWS  # noqa: E402
from phase import detect, lobby_session                               # noqa: E402
from gamepad_input import lobby_session as lobby_session_strict       # noqa: E402
from board_cv import read_board, to_engine_blocks, _q_of_hue          # noqa: E402
from item_cv import identify as identify_item                          # noqa: E402
from clue_lib import ClueLibrary, normalize, key_of, parse            # noqa: E402
from clue_card_cv import classify_card                                # noqa: E402
from engine import Catalog, GameState, estimate                       # noqa: E402
from decision import (bid_cap, rank_clues, clue_plan, final_auction_advice, formula_estimate, cross_check,  # noqa: E402
                      BUY_PRICE, STEPS)
from ocr import make_ocr                                              # noqa: E402

LOG_DIR = HERE.parent / "实测日志"
CLUE_CSV = HERE.parent / "线索合集统计" / "线索.csv"
TOK = re.compile(r"\d[\d,]*")
TILDE = re.compile(r"[~～〜∼一-]")
WELL = re.compile(r"\d+|\d+(?:,(?:\d{3})+)+")   # 1–3 位，或带逗号且每个逗号后都是整组 3 位（容忍漏掉中间的逗号）


def _norm_ocr(text):
    """OCR 原文归一：全角→半角（NFKC）；去空格；数字旁的 O/o 当 0；「5.079.900」里的点当千分位逗号。"""
    import unicodedata
    t = unicodedata.normalize("NFKC", text or "").replace(" ", "")
    for a, b in (("殊宝", "珠宝"), ("珠室", "珠宝"), ("硃宝", "珠宝")):   # 12-06 叶瞬光「已揭示珠宝饰品品类…」读成「殊宝饰品」，品类没认出来
        t = t.replace(a, b)
    t = re.sub(r"(?<=[\d,])[()（）\[\]|]+(?=[\d,])", "", t)   # 「1,(000」里混进的括号竖线
    for _ in range(3):   # 「8OO」这种连着的 O 要多替换几轮
        t = re.sub(r"(?<=[\d,])[Oo]|[Oo](?=[\d,])", "0", t)
    return re.sub(r"(?<=\d)[.](?=\d{3}(?!\d))", ",", t)


def _strip_coin(tok):
    """左侧货币图标常被读成 0 粘在数字前（「03100,000」「0500,000」）：去掉前导 0。"""
    s = tok.lstrip("0").lstrip(",")
    return s or "0"


def _val(tok):
    return int(_strip_coin(tok).replace(",", "") or 0)


def nums(text):
    """文本里所有数字（逗号整段去掉，不按 3 位切，避免「5,079900」被切成 5079）。"""
    return [_val(x) for x in TOK.findall(_norm_ocr(text))]


def well_formed(tok):
    s = _strip_coin(tok).rstrip(",")
    return bool(WELL.fullmatch(s))


def num_ok(text, mult=50, lo=0):
    """读一个「千分位完整、是 mult 的倍数、不小于 lo」的数；读数可疑返回 None。"""
    toks = [x.rstrip(",") for x in TOK.findall(_norm_ocr(text))]
    toks = [x for x in toks if well_formed(x)]
    if not toks:
        return None
    v = _val(max(toks, key=len))
    return v if v % mult == 0 and v >= lo else None


def parse_range(text):
    """「2,717,750 ~ 4,860,500」→ (2717750, 4860500)。两边都必须是千分位完整的数，且是 50 的倍数。"""
    t = _norm_ocr(text)
    parts = [p for p in TILDE.split(t) if TOK.search(p)]
    if len(parts) >= 2:
        sides = [max((x.rstrip(",") for x in TOK.findall(p)), key=len) for p in (parts[0], parts[-1])]
    else:   # 波浪号没读出来：「2,717,7504,860,500」按千分位规整切成两个数
        sides = [m.group(0) for m in re.finditer(r"\d{1,3}(?:,\d{3})+", t)]
        if len(sides) != 2 or sum(c.isdigit() for x in sides for c in x) != sum(c.isdigit() for c in t.lstrip("0")):
            return None     # 两个数必须正好覆盖全部数字，有多余数字说明读乱了
    if not all(well_formed(x) for x in sides):
        return None
    lo, hi = (_val(x) for x in sides)
    if lo > hi or (hi > 0 and lo < 1000):      # 参考估值不一定是 50 的倍数（实测有 98,836）
        return None
    return lo, hi


def dhash(img):
    """画面指纹：只看板面 + 右侧面板（避开字幕、水印、摄像头），灰度缩到 129×66。"""
    H, W = img.shape[:2]
    x0, y0, w, h = fit_169(W, H); s = w / 1280
    r = img[int(y0 + 80 * s):int(y0 + 610 * s), int(x0 + 178 * s):int(x0 + 1210 * s)]
    return cv2.resize(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY), (129, 66), interpolation=cv2.INTER_AREA).astype(np.int16)


def badge(c):
    """玩家圆标：红底白人像 = 我（"me"）；其余按颜色认 2P 橙 / 3P 紫 / 4P 蓝 / 1P 红（无白人像）。没有圆标返回 None。"""
    if c is None or c.size == 0:
        return None
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    col = (S > 120) & (V > 110)
    red = (col & ((H < 8) | (H > 170))).mean()
    white = ((S < 40) & (V > 200)).mean()
    if red > 0.08 and white > 0.06:
        return "me"
    share = {"2P": (col & (H >= 10) & (H <= 25)).mean(), "3P": (col & (H >= 135) & (H <= 170)).mean(),
             "4P": (col & (H >= 95) & (H <= 125)).mean(), "1P": red}
    k = max(share, key=share.get)
    return k if share[k] > 0.08 else None


CHAR_W = 15.5     # 线索正文每个汉字约 15.5 基准像素宽


def _qpos(t):
    """OCR 正文里「所有」的位置（第几个字）。没有返回 None。"""
    m = re.search(r"[所斯]有", t or "")
    if not m:
        return None
    return len(re.sub(r"\s", "", t[:m.start()]))


def text_quality(tc, idx=0):
    """线索正文里「所有X级」的品质字母颜色（C 青绿 / B 蓝 / A 紫 / S 金 / Z 红）。idx = 「所」是第几个字
    （「所有C级…」是 0，「显示所有C级…」是 2）。Windows OCR 常把彩色的「C级」整个丢掉，库里就会错配成别的品质。
    看「所有」后面两个字宽（字母 + 级）的位置；彩色像素太少返回 None。"""
    if tc is None or tc.size == 0 or idx is None:
        return None
    s = tc.shape[1] / 307
    x0, x1 = int((idx + 2) * CHAR_W * s), int((idx + 4) * CHAR_W * s)
    if x1 > tc.shape[1]:
        return None
    z = cv2.cvtColor(tc[int(5 * s):int(30 * s), x0:x1], cv2.COLOR_BGR2HSV).reshape(-1, 3)
    sat = z[(z[:, 1] > 70) & (z[:, 2] > 110)]
    if len(sat) < 20 * s * s:
        return None
    return _q_of_hue(int(np.median(sat[:, 0])))


def fix_quality(t, q):
    """OCR 正文里的「所有?级」用颜色认出的品质字母替换/补上（字母和「级」都丢了也补）。"""
    if not t or not q:
        return t
    m = re.search(r"[所斯]有([CBASZcbasz]?)([级集是及极吸]?)", t)
    if not m:
        return t
    nxt = t[m.end():m.end() + 1]
    if not (m.group(1) or m.group(2) or nxt in "品藏癥减激赢撼臧"):
        return t            # 「所有占格恰好为…」这类不是品质槽位
    return t[:m.start()] + f"所有{q}级" + t[m.end():]


def bid_leader(img, i):
    """线索拍卖第 i 张卡当前领先者（价格行上方最左边的圆标）。"""
    top = 165 + 145 * i
    return badge(crop(img, (898, top + 64, 928, top + 90)))


def my_row(img):
    """最终拍卖排名里「我」在第几行（0 起）：每行右端的圆标，红底白人像 = 我。找不到返回 None。"""
    for i in range(4):
        y0 = 165 + 70 * i
        if badge(crop(img, (1155, y0 + 14, 1190, y0 + 46))) == "me":
            return i
    return None


def emote_box(img):
    """对手发的表情气泡（头像右侧的白色圆角框，会盖住板面第 1 列）。返回 1280×720 基准下的框，没有返回 None。"""
    x0, y0, x1, y1 = 148, 150, 245, 560
    c = crop(img, (x0, y0, x1, y1))
    if c is None or c.size == 0:
        return None
    sx, sy = (x1 - x0) / c.shape[1], (y1 - y0) / c.shape[0]
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] < 45) & (hsv[..., 2] > 205)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if w * sx >= 40 and h * sy >= 35 and a / (w * h) > 0.45:
            return (x0 + x * sx, y0 + y * sy, x0 + (x + w) * sx, y0 + (y + h) * sy)
    return None


# 头像和板面之间那条竖缝（x 150~176）平时的样子：每行 (亮度中位数, 亮度标准差, 饱和度中位数)，12-05 实测 160+ 帧非常稳定
BANNER_GAP_BASE = [(94, 47, 7), (78, 30, 47), (105, 15, 59), (120, 25, 67)]


def skill_banner_rows(img):
    """角色技能横幅（任何角色发动技能都会有，从该玩家头像那一行横着盖到板面第 1、2 列）：头像和板面之间那条竖缝变了样。
    返回被盖住的行号列表（0..3）。12-05 第 4 局第 1 回合星见雅「逐级揭示」的金色被读成一个 Z 级块，参考估值下限凭空多 20 万。"""
    rows = []
    for i, (bv, bs, bsat) in enumerate(BANNER_GAP_BASE):
        cy = 145 + 113 * i
        c = crop(img, (150, cy - 40, 176, cy + 40))
        if c is None or c.size == 0:
            continue
        h = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
        v, sd, sat = float(np.median(h[..., 2])), float(h[..., 2].std()), float(np.median(h[..., 1]))
        if abs(v - bv) > 22 or abs(sd - bs) > 18 or abs(sat - bsat) > 25:
            rows.append(i)
    return rows


def skill_banner_box(img):
    """兼容旧调用：有横幅时返回盖住区域（多行合并成一个框），没有返回 None。"""
    rows = skill_banner_rows(img)
    if not rows:
        return None
    return (0, 145 + 113 * min(rows) - 52, 232, 145 + 113 * max(rows) + 54)


def mask_emote(img, grid, blocks, prev_grid, prev_blocks, box=None, what="表情气泡"):
    """表情气泡（或技能横幅）盖住的板面格子沿用上一帧的读数（否则会读出不存在的块，估值跳到上百万）。"""
    box = box or emote_box(img)
    if box is None or not grid:
        return grid, blocks, None
    bx0, by0, bx1, by1, = ROI["board"]
    cw, ch = (bx1 - bx0) / BOARD_COLS, (by1 - by0) / BOARD_ROWS
    hit = set()
    for r in range(BOARD_ROWS):
        for c in range(BOARD_COLS):
            ox = min(box[2], bx0 + (c + 1) * cw) - max(box[0], bx0 + c * cw)
            oy = min(box[3], by0 + (r + 1) * ch) - max(box[1], by0 + r * ch)
            if ox > 0.3 * cw and oy > 0.3 * ch:
                hit.add((r, c))
    if not hit:
        return grid, blocks, None

    def covers(b):
        return any((r, c) in hit for r in range(b["r"], b["r"] + b["h"]) for c in range(b["c"], b["c"] + b["w"]))
    keep = [b for b in blocks if not covers(b)]
    # 气泡盖住了缝，被盖的块可能和旁边的块连成一大块：这些块占的格子都改用上一帧
    area = set(hit) | {(r, c) for b in blocks if covers(b)
                       for r in range(b["r"], b["r"] + b["h"]) for c in range(b["c"], b["c"] + b["w"])}
    old = [b for b in (prev_blocks or [])
           if any((r, c) in area for r in range(b["r"], b["r"] + b["h"]) for c in range(b["c"], b["c"] + b["w"]))]
    seen = {(b["r"], b["c"]) for b in keep}
    keep += [b for b in old if (b["r"], b["c"]) not in seen]
    g = [list(row) for row in grid]
    for r, c in hit:
        if prev_grid and r < len(prev_grid) and c < len(prev_grid[r]):
            g[r][c] = prev_grid[r][c]
    return ["".join(row) if isinstance(grid[0], str) else row for row in g], keep, f"{what}盖住 {len(hit)} 格，沿用上一帧"


_AVATARS = None


def _avatar_pyramid():
    """角色头像（avatars/*.png）按多种宽度缩放好，用来和游戏里左侧的圆形头像做模板匹配。"""
    global _AVATARS
    if _AVATARS is None:
        _AVATARS = {}
        for p in sorted((HERE / "avatars").glob("*.png")):
            r = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
            if r is not None:
                _AVATARS[p.stem] = [cv2.resize(r, (w, int(r.shape[0] * w / r.shape[1]))) for w in range(160, 420, 20)]
    return _AVATARS


_LIVE_AVATARS = None


def _live_avatars():
    """游戏里实际截下来、人工标过名字的头像（avatars_live/<角色>/*.png，含皮肤）：取景和读屏完全一致，直接比。"""
    global _LIVE_AVATARS
    if _LIVE_AVATARS is None:
        _LIVE_AVATARS = {}
        for p in sorted((HERE / "avatars_live").glob("*/*.png")):
            r = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
            if r is not None:
                _LIVE_AVATARS.setdefault(p.parent.name, []).append(cv2.resize(r, (60, 68), interpolation=cv2.INTER_AREA))
    return _LIVE_AVATARS


def avatars_clear(img):
    """4 个头像都看得清：每个座位的圆标（红底白人像 / 2P / 3P / 4P）都认得出来，头像不糊。
    弹窗、技能动画（如「品类揭示」）盖住头像，或画面整体模糊时返回 False，这帧不做头像识别。"""
    bs = [badge(crop(img, (54, 145 + 113 * i - 48, 84, 145 + 113 * i - 22))) for i in range(4)]
    if None in bs or bs.count("me") != 1 or len(set(bs)) != 4:     # 正常是「我 + 另外三个各不相同的 P 号」
        return False
    for i in range(4):
        cy = 145 + 113 * i
        face = crop(img, (72, cy - 30, 132, cy + 38))
        if face is None or face.size == 0 or cv2.Laplacian(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() < 200:
            return False
    return True


def seat_roles(img, rows=range(4)):
    """左侧 4 个玩家头像：返回 [{seat, me, role, score, margin}]。头像中心约 (100, 145+113i)，左上角圆标红底白人像 = 我。
    先和游戏内实拍头像库（avatars_live，含皮肤）比，再和官方立绘（avatars/*.png，多尺度）比，每个角色取较高分。"""
    out = []
    live = _live_avatars()
    for i in rows:
        cy = 145 + 113 * i
        face = crop(img, (72, cy - 30, 132, cy + 38))
        if face is None or face.size == 0:
            continue
        face = cv2.resize(face, (60, 68), interpolation=cv2.INTER_AREA)
        sc = {}
        for n, L in _avatar_pyramid().items():
            sc[n] = max(float(cv2.matchTemplate(r, face, cv2.TM_CCOEFF_NORMED).max()) for r in L if r.shape[0] >= 68)
        # 实拍头像只比脸部中间（去掉圆框和背景，否则谁和谁都很像），允许上下左右错开 4 像素
        for n, L in live.items():
            sc[n] = max([sc.get(n, -1.0)] + [float(cv2.matchTemplate(face[6:62, 6:54], t[10:58, 10:50], cv2.TM_CCOEFF_NORMED).max())
                                             for t in L])
        top = sorted(sc.items(), key=lambda x: -x[1])
        out.append({"seat": i, "me": badge(crop(img, (54, cy - 48, 84, cy - 22))) == "me", "role": top[0][0],
                    "score": round(top[0][1], 3), "margin": round(top[0][1] - top[1][1], 3)})
    return out


MATCH_SLOTS = (391, 556, 722, 887)   # 「匹配成功」弹窗 4 个头像中心 x（1280 基准），y = 422；从左到右 = 1P（我）2P 3P 4P
MATCH_PENDING = None                  # (时间, [4 个 {role, score, margin}])：自动循环在匹配成功时写，新一局第一帧读
LOOP_ROLE = None                      # (时间, 角色)：自动循环刚选好（并 OCR 核对过名字）的我方角色；头像认不出时用它


def match_roles(img):
    """「匹配成功」弹窗里 4 个头像 → [{slot, role, score, margin}]。头像和局内左侧头像是同一套图，只是小一圈（约 0.8 倍）：
    把这块放大回局内尺寸，再和实拍头像库比脸部中间（同 seat_roles）。"""
    L = _live_avatars()
    out = []
    for i, cx in enumerate(MATCH_SLOTS):
        reg0 = crop(img, (cx - 45, 377, cx + 45, 472))
        if reg0 is None or reg0.size == 0:
            continue
        sc = {}
        for s in (0.76, 0.8, 0.84):
            reg = cv2.resize(reg0, (int(90 / s), int(95 / s)), interpolation=cv2.INTER_AREA)
            for n, T in L.items():
                v = max(float(cv2.matchTemplate(reg, t[10:58, 10:50], cv2.TM_CCOEFF_NORMED).max()) for t in T)
                sc[n] = max(sc.get(n, -1.0), v)
        top = sorted(sc.items(), key=lambda x: -x[1])
        out.append({"slot": i, "role": top[0][0], "score": round(top[0][1], 3),
                    "margin": round(top[0][1] - (top[1][1] if len(top) > 1 else 0), 3)})
    return out


def match_found(img):
    """「匹配成功」：画面中部一条黄色横幅（同 autoloop.is_match_found）。"""
    c = crop(img, (0, 205, 1280, 330))
    if c is None or c.size == 0:
        return False
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    y = ((hsv[..., 0] >= 15) & (hsv[..., 0] <= 35) & (hsv[..., 1] > 70) & (hsv[..., 2] > 150)).mean()
    return float(y) > 0.6


def set_match_roles(roles):
    global MATCH_PENDING
    MATCH_PENDING = (time.time(), roles)


def is_banner(img):
    """「第x/4回合 线索购买→线索公示→线索拍卖」横幅：板面中部被一条米黄色横条盖住。"""
    c = crop(img, (200, 290, 700, 340))
    if c is None or c.size == 0:
        return False
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    tan = (hsv[..., 0] >= 10) & (hsv[..., 0] <= 32) & (hsv[..., 1] >= 30) & (hsv[..., 1] <= 150) & (hsv[..., 2] >= 140)
    return float(tan.mean()) > 0.6


def after_icon(c):
    """数字左边的货币图标（蓝灰色、有饱和度）会被 OCR 读成 0/9/@：找到图标右缘，只留右边的白字。"""
    if c is None or c.size == 0:
        return c
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    # 图标是蓝色调（色相约 85~135）；第 1 名那行有金/红色描边，不按色相限定会把描边当图标，切掉数字首位
    icon = (hsv[..., 1] > 70) & (hsv[..., 2] > 90) & (hsv[..., 0] >= 85) & (hsv[..., 0] <= 135)
    cols = np.where(icon.mean(axis=0) > 0.12)[0]
    cols = cols[cols < c.shape[1] * 0.45]          # 图标只会在左半边
    if len(cols) == 0:
        return c
    x = int(cols.max()) + 2
    white = ((hsv[..., 2] > 170) & (hsv[..., 1] < 60)).mean(axis=0) > 0.04   # 白色数字
    w = np.where(white[x:])[0]
    if len(w):                       # 从第一列白字往左留一点空
        x = max(x, x + int(w[0]) - max(3, c.shape[1] // 40))
    return c[:, x:] if x < c.shape[1] - 10 else c


def _crop_sig(c):
    if c is None or c.size == 0:
        return None
    return cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (48, 12), interpolation=cv2.INTER_AREA).astype(np.int16)


def moved(a, b):
    """两张指纹之间明显变化的像素比例（灰度差 > 25）。视频实测：静止 ≤ 0.016，过场 ≥ 0.03。"""
    return float((np.abs(a - b) > 25).mean())


TIMER_ROI = (612, 20, 664, 68)     # 顶部中间倒计时圆圈（1280 基准）


def final_secs(trk, text):
    """最终拍卖剩余秒数。OCR 读到 0~30 就用并记下；读不出（个位数常读成 # / ? / 空）时
    用上次读数减去经过的时间（只在 3 秒内有效；有人出价会把倒计时往回拉，所以估出来的只会偏小 = 偏向早出手，安全）。"""
    now = time.time()
    m = re.search(r"\d{1,2}", text or "")
    last = getattr(trk, "secs_at", None)
    if m and 0 <= int(m.group()) <= 30:
        v = int(m.group())
        # 「11」常被读成「1」（12-06 两局都是 12 → 1 → 10）：比上次读数推算的值一下少了 3 秒以上不可能
        # （有人出价只会把倒计时往回拉长），当读错，用推算值
        if last and now - last[1] <= 3 and v < last[0] - (now - last[1]) - 3:
            return max(0, int(last[0] - (now - last[1])))
        trk.secs_at = (v, now)
        return v
    if last and now - last[1] <= 3:
        return max(0, int(last[0] - (now - last[1])))
    return None


class Tracker:
    """一局之内累积的状态。回到选场界面或进结算后重置。"""

    def __init__(self, session=None):
        self.fixed_session = session
        self.reset()

    def reset(self):
        self.session = self.fixed_session
        self.clues = {}          # 线索身份 -> 已揭晓的约束
        self.blocks = []
        self.ref = None
        self.last_res = None
        self.last_est = None
        self.settled = False
        self.round = None
        self.settle_seen = None
        self.settle_tq = None
        self.min_bid = None
        self.steps = None
        self.secs_at = None            # 最终拍卖加价按钮上读到的 (小步, 大步)
        self.got = {}            # 本局已揭晓的线索（公示 GIVEN / 我买的 BUY / 拍到的 BID）：正文 -> {round, channel, value}
        self.preempt = None      # 没到第 4 回合就进最终拍卖 = 有人提前竞拍：记下是第几回合
        self.max_blocks = 0      # 本局板面最多读到的块数（揭示只增不减，骤降 = 横幅/弹窗帧）
        self.skipped = 0
        self.grid = None
        self.auto_role = None    # 头像识别出的我方角色
        self.opponents = None    # 头像识别出的对手角色
        self.role_tries = 0
        self.role_from_match = False
        self.role_from_loop = False
        self.seen_round_board = False    # 本局读到过回合阶段的板面（进最终拍卖后就沿用它，不再读）
        self.final_reads = 0
        self.items = {}          # 完整信息藏品的图片识别结果：(行, 列, 高, 宽, 品质) -> identify 的结果
        self.full_cats = set()   # 这些品类的藏品已全部显示在板面上（「显示X类藏品的轮廓…」线索 / 叶瞬光、妮可、南宫羽、艾莲技能）
        self.log = []            # 「已有线索」记录面板读到的条目 [{text, ocr, mine, cons}]（卡芙卡/艾莲技能、薇薇安偷到的线索都只在这里）
        self.carry = {}


# 区分线索种类的关键词（宽松识别，容忍 OCR 错字）。OCR 里出现了库条目没有的关键词 = 不是同一条线索。
CLUE_WORDS = {"平均": r"平均|均单", "总价值": r"总价值", "占格": r"占", "数量": r"数量|数重|总数", "完整信息": r"完整|信息",
              "轮廓": r"轮|廓", "品质": r"质", "品类": r"类", "最高": r"最高", "最多": r"最多",
              "品质级": r"[CBASZ]级|所有.?级"}


def _words(t):
    return {w for w, p in CLUE_WORDS.items() if re.search(p, t)}


_CAT_RE = "战术装备|工业物资|收藏纪念|日用服饰|服饰日用|珠宝饰品|音像文件"
CLUE_SLOTS = (r"显示(\d+)件", r"所有([CBASZ])级", r"选择(\d+)[个种]", r"(\d+)个品类",
              r"恰好为(\d+)格", r"(?:^|显示)(" + _CAT_RE + r")类?藏?品",    # 「藏」常读丢（「工业物资品的总价值」）   # 品类也是槽位：库里只有「珠宝饰品类平均」时不能把「服饰日用类」配过去
              r"示(" + _CAT_RE + r")品类")      # 「揭」常读错（「损示」）      # 12-06 妮可「已揭示工业物资品类下…」原来配成库里的珠宝饰品，品类错了


# Windows OCR 在这个字体上的固定错字（视频实测）
OCR_FIX = [("髓机", "随机"), ("胚机", "随机"), ("鸵廓", "轮廓"), ("驼廓", "轮廓"), ("轮扇", "轮廓"), ("轮屋", "轮廓"),
           ("起示", "显示"), ("量示", "显示"), ("斯有", "所有"), ("占相", "占格"), ("值息", "信息"), ("撼品", "藏品"),
           ("减品", "藏品"), ("音像件", "音像文件"), ("音像文文件", "音像文件"), ("激品", "藏品"), ("赢品", "藏品"), ("癥品", "藏品"), ("总数0", "总数量"), ("数0为", "数量为"),
           # 12-05/06 两天日志里高频的错字
           ("工韭", "工业"), ("战术装类", "战术装备类"), ("裝备", "装备"), ("服饰日类", "服饰日用类"), ("紀念", "纪念"),
           ("的均件价值", "的平均单件价值"), ("像件类", "像文件类"), ("像文文件", "像文件"), ("菰品", "藏品"), ("品类不全部", "品类下全部")]

_CATS = {"战术装备": "战术装备", "工业物资": "工业物资", "收藏纪念": "收藏纪念", "日用服饰": "服饰日用", "服饰日用": "服饰日用",
         "珠宝饰品": "珠宝饰品", "音像文件": "音像文件"}


# 每个品类在线索文字里独有的字（「饰」两类共用、「藏」「件」「品」到处都有，不算）
_CAT_CHARS = {"战术装备": "战术装备", "工业物资": "工业物资", "收藏纪念": "收纪念", "服饰日用": "服日用",
              "珠宝饰品": "珠宝", "音像文件": "音像"}


def _cat_hint(t):
    """文本里像哪个品类（OCR 常只读对一半，如「工韭物资」「战*装0类」）：品类名任意两个连续字出现，
    或这个品类独有的字出现两个以上。返回规范品类名集合。"""
    out = {canon for name, canon in _CATS.items() if any(name[i:i + 2] in t for i in range(len(name) - 1))}
    out |= {c for c, chars in _CAT_CHARS.items() if len({ch for ch in chars if ch in t}) >= 2}
    return out


def _fix_ocr(t):
    for a, b in OCR_FIX:
        t = t.replace(a, b)
    t = re.sub(r"所有([cbaszCBASZ])[级集是及极吸]", lambda m: "所有" + m.group(1).upper() + "级", t)
    t = re.sub(r"(占格[^为]*为\d+)相", r"\1格", t)
    # 平均单件价值带两位小数：小数点常被读成逗号（「8，731，25」），逗号后只剩 1~2 位数字的就是小数部分
    t = re.sub(r"(\d)[,，](\d{1,2})(?=\D|$)", r"\1.\2", t)
    return t


def match_clue(lib, ocr_text):
    """OCR 正文 → 库里最接近的线索；返回 (正文, 约束, 相似度)。
    * 「？？？」占多数 = 隐藏卡（仅抢拍者可见）→ ("hidden", None, 0)
    * 关键词（平均/总价值/轮廓/品质…）和库条目不一致 → 不匹配，宁缺毋错
    * 件数、品质字母等「槽位」以 OCR 为准：库里只有「显示 4 件」时，OCR 读到「显示 5 件」就把 5 填回去
    * 揭晓值从 OCR 文本里取。"""
    raw = _fix_ocr(_norm_ocr(ocr_text))
    if "出价" in raw or not re.search(r"[\u4e00-\u9fff]", raw):   # 最终竞拍面板的字或纯数字，不是线索卡
        return None, None, 0.0
    q = sum(c in "?？" for c in raw)
    if "抢拍者" in raw or "搶拍者" in raw or "仅抢" in raw or "仅搶" in raw or (raw and q >= 3 and q >= 0.4 * len(raw)):
        return "hidden", None, 0.0
    norm = normalize(raw)
    if len(norm) < 6:
        return None, None, 0.0
    key = key_of(norm)
    cands = difflib.get_close_matches(key, list(lib.index), n=6, cutoff=0.0)
    ok = [c for c in cands if not (_words(key) - _words(c))]   # 取第一个关键词不冲突的候选
    kh = _cat_hint(key)
    if kh:
        # OCR 里有品类的字（哪怕只读对两个字，如「工韭物资」「战术装类」）：候选必须是同一品类的线索。
        # 12-05/06 日志：「工韭物资癥品的总价值为？」配成了「所有C级藏品的总价值」，「战术装类…总价值」配成了「服饰日用类…」
        same = [c for c in ok if _cat_hint(c) & kh]
        # 库里没有这个品类的这种线索、但 OCR 把品类名读全了：用别的品类的同种线索，下面按槽位换成 OCR 的品类
        # （12-06 薇薇安偷到「工业物资藏品的总价值为104,050」，库里只有服饰日用类的总价值）
        ok = same or ([c for c in ok if re.search(_CAT_RE, c)] if re.search(_CAT_RE, key) else [])
    elif re.search(r"为\d", norm):
        ok = [c for c in ok if not _cat_hint(c)]     # 读到了值却认不出是哪个品类：别猜品类
    if not ok:
        # 库里没有这种线索：OCR 原文本身能按规则解析就直接用（库里缺的条目之后补进 线索.csv）
        try:
            cons = parse(norm)
        except (ValueError, TypeError, KeyError):
            cons = {"kind": "unknown"}
        if cons.get("kind") != "unknown":
            return key, _sane(cons), 0.75
        return None, None, 0.0
    k = ok[0]
    row = lib.rows[lib.index[k]]
    text = row["线索正文"]
    for pat in CLUE_SLOTS:               # 槽位以 OCR 为准
        mo, ml = re.search(pat, norm), re.search(pat, text)
        if mo and ml and mo.group(1) != ml.group(1):
            text = text[:ml.start(1)] + mo.group(1) + text[ml.end(1):]
    ratio = difflib.SequenceMatcher(None, key, key_of(normalize(text))).ratio()
    if re.search(r"所有[CBASZ]级", text) and not re.search(r"所有[CBASZ]级", norm) and re.search(r"为[\d]", norm):
        return None, None, 0.0      # 已揭晓的值却没读到是哪个品质：宁缺毋错
    ident = text
    m = list(re.finditer(r"为([CBASZ]|[\d][\d.,]*)", norm))
    if m and "?" in text and "?" not in norm:
        text = text.replace("?", m[-1].group(1), 1)
    try:
        cons = parse(normalize(text))
    except (ValueError, TypeError, KeyError):   # 揭晓值读乱了（如「88.776.67」）：当作没读到值
        cons = parse(normalize(ident))
    return ident, _sane(cons), ratio


VALUE_KINDS = {"value_sum", "cat_mean", "cat_sum", "qual_mean", "size_mean", "top_quality_value", "max_cells_value"}


def _sane(cons):
    """揭晓值合理性：价值类 < 1,000 多半是「98,000」被截成「98」；件数/格数 > 120 不可能。不合理就当作没揭晓。"""
    if not cons or "value" not in cons:
        return cons
    v = cons["value"]
    if isinstance(v, (int, float)) and ((cons["kind"] in VALUE_KINDS and v < 1000) or
                                        (cons["kind"] in ("count_eq", "cells_eq", "cat_count") and v > 120)):
        cons = {k: x for k, x in cons.items() if k != "value"}
    return cons


def card_channel(card):
    """卡片左侧图标框：金色 = BID，银灰 = BUY。"""
    H, W = card.shape[:2]
    s = W / 440
    strip = card[int(13 * s):int(133 * s), int(8 * s):int(20 * s)]
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    gold = cv2.inRange(hsv, (12, 70, 120), (35, 255, 255))
    return "BID" if gold.mean() / 255 > 0.3 else "BUY"


def _last_colored_number(row, ocr):
    """线索记录一行里最后一段橙色字（「0件」）单独放大再 OCR，取数字。读不出返回 None。"""
    h = cv2.cvtColor(row, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(h, (8, 110, 140), (32, 255, 255))
    cols = np.where(m.sum(0) > 0)[0]
    if cols.size == 0:
        return None
    runs, s = [], cols[0]
    for a, b in zip(cols[:-1], cols[1:]):
        if b - a > 6:
            runs.append((s, a))
            s = b
    runs.append((s, cols[-1]))
    x0, x1 = runs[-1]
    x1 -= 17                    # 去掉最后的「件」（约 16 像素宽）；只留数字，单独一个数字更好认
    if x1 - x0 < 3:
        return None
    piece = row[:, x0: min(row.shape[1], x1 + 3)]             # 从橙色起点切（左边紧挨着的白字「为」不要）
    bw = np.where(piece.max(axis=2) > 140, 0, 255).astype(np.uint8)   # 黑字白底
    bw = cv2.copyMakeBorder(bw, 10, 10, 16, 16, cv2.BORDER_CONSTANT, value=255)
    big = cv2.cvtColor(cv2.resize(bw, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
    for eng in (ocr, getattr(ocr, "rapid", None)):
        if eng is None:
            continue
        t = eng.read_many({"n": big}).get("n", "") or ""
        # 孤零零一个「0」两种 OCR 都读成句号「。」（12-06 艾莲「收藏纪念类藏品的总数量为0件」）：这里只可能是数字
        t = re.sub(r"[。○〇oO°]", "0", t)
        t = re.sub(r"[^0-9]", "", t)
        if t:
            return int(t)
    return None


def _log_rows(img):
    """「已有线索」面板里每条记录的上下边（1280 基准）。条目是浅灰圆角底（灰度约 43），条目之间是黑缝（约 17）；
    薇薇安「随机获得1名其他玩家…」这类说明占两行，条目更高，所以不能按固定行距切（原来按 45.7 像素一条，两行的条目把后面全切歪了）。"""
    c = crop(img, (700, 108, 712, 668))
    if c is None or c.size == 0:
        return []
    # 原始分辨率的帧（12-06 GUI 传进来的是 2560×1440 原图）要换回 1280 基准坐标，不然后面按基准裁剪全裁歪、OCR 读成乱码
    s = c.shape[0] / 560.0
    prof = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32).mean(axis=1)
    on = prof > 30
    rows, y = [], 0
    while y < len(on):
        if on[y]:
            y0 = y
            while y < len(on) and on[y]:
                y += 1
            if y - y0 >= 22 * s:
                rows.append((108 + int(round(y0 / s)), 108 + int(round(y / s))))
        y += 1
    return rows


def _yellow(img, box):
    c = crop(img, box)
    if c is None or c.size == 0:
        return 0.0
    # 页签颜色在黄色和黄绿色之间呼吸闪烁（12-06 薇薇安：黄色那几帧色相约 25，原来 28 起判成「没打开」，面板一直开着没关）
    return cv2.inRange(cv2.cvtColor(c, cv2.COLOR_BGR2HSV), (18, 120, 120), (50, 255, 255)).mean() / 255


def clue_log_tab(img):
    """「已有线索」面板开着时返回当前页签：「记录」(1280 基准 (700,30)~(850,56)) 或「表格」((860,30)~(1000,56))，
    选中的页签是黄色；右上角有红色 ×。没开返回 None。
    12-06 新贵叶瞬光：面板打开时停在「表格」页（总件数/总价值/平均单价/总占格数），原来只认「记录」页 → 当成没开、面板晾到最后。"""
    x = crop(img, (1160, 28, 1210, 58))
    red = cv2.inRange(cv2.cvtColor(x, cv2.COLOR_BGR2HSV), (0, 120, 120), (10, 255, 255)).mean() / 255 if x is not None and x.size else 0
    if red <= 0.15:
        return None
    rec, tab = _yellow(img, (700, 30, 850, 56)), _yellow(img, (860, 30, 1000, 56))
    if rec > 0.5 and rec >= tab:
        return "记录"
    if tab > 0.5:
        return "表格"
    return None


def clue_log_open(img):
    """「已有线索」面板开着（哪个页签都算）。"""
    return clue_log_tab(img) is not None


def apply_role(st, role, rnd):
    """我方角色技能推出的硬事实（板面读到的块已经包含技能揭示的内容，这里只补「某品质已全部可见」这类结论）。"""
    r = 4 if rnd == "final" else (rnd if isinstance(rnd, int) else 0)
    if role == "星见雅" and r >= 1:
        st.full_qualities = list("CBA"[:min(r, 3)])
        return f"星见雅：第 {min(r, 3)} 回合起 {'/'.join(st.full_qualities)} 级已全部可见；S/Z 技能看不到，未揭示的格子里只可能是更高品质或空格"
    if role == "蕾米埃尔" and r >= 4:
        st.full_qualities = list("CBASZ")
        return "蕾米埃尔：第 4 回合起全部藏品品质可见"
    return ""


def card_checked(card):
    """已揭晓的卡右侧有一个大的绿色对勾。"""
    W = card.shape[1]
    hsv = cv2.cvtColor(card[:, int(.75 * W):], cv2.COLOR_BGR2HSV)
    g = ((hsv[..., 0] >= 40) & (hsv[..., 0] <= 85) & (hsv[..., 1] > 120) & (hsv[..., 2] > 120)).mean()
    return bool(g > 0.05)


def card_label(card):
    """图标框底部的渠道字样（BUY / BID / GIVEN）。颜色只能分出 BID（金框），BUY 和 GIVEN 都是银框，要读字。"""
    H, W = card.shape[:2]
    return card[int(.80 * H):int(.97 * H), int(.03 * W):int(.27 * W)]


def label_channel(text, fallback):
    t = (text or "").upper().replace("0", "O").replace("1", "I")
    if "GIV" in t or "IVEN" in t or "VEN" in t:
        return "GIVEN"
    if "BID" in t or "ID" == t[-2:]:
        return "BID"
    if "BUY" in t or "UY" in t:
        return "BUY"
    return fallback


def card_present(card):
    hsv = cv2.cvtColor(card, cv2.COLOR_BGR2HSV)
    return float((hsv[..., 2] > 200).mean()) > 0.01


class Pipeline:
    def __init__(self, session=None, cloud=True, save_frames=False, n_samples=10000, ocr="hybrid"):
        t = time.perf_counter()
        self.cat = Catalog.load(str(HERE / "catalog.json"))
        self.lib = ClueLibrary.load(str(CLUE_CSV)) if CLUE_CSV.exists() else ClueLibrary.load(str(HERE / "线索.csv"))
        self.ocr, self.ocr_fb, self.notes = make_ocr(prefer=ocr, cloud=cloud)
        self.trk = Tracker(session)
        self.n = n_samples
        self.auto_log = True         # 结算自动记一条（不学习）；GUI 的截图测试会关掉
        self.my_role = None          # GUI 里选的我方角色：星见雅/蕾米埃尔的技能事实会加进估值；没选时用头像自动识别的
        self.save_frames = save_frames
        self.ocr_cache = {}
        self.prev_phase, self.stable_phase, self.last_hash, self.grab_hash = None, None, None, None
        LOG_DIR.mkdir(exist_ok=True)
        self.log = open(LOG_DIR / f"live_{time.strftime('%Y%m%d')}.jsonl", "a", encoding="utf-8")
        self.init_ms = (time.perf_counter() - t) * 1000

    # ---------------- 「已有线索」记录面板 ----------------
    def read_clue_log(self, img):
        """面板开着时读每一条记录（1280×720 基准：第 i 条中心 y ≈ 133 + 45.7i，正文 x 742~1205）。
        「公共线索：」开头的是公示；其它是我买的/拍到的、我的技能给的（卡芙卡 Z 件数、艾莲收藏纪念件数、叶瞬光等告知的品类）、
        薇薇安偷到的对手线索。有值的约束并进 trk.clues，「显示X类…」记进 trk.full_cats。返回读到的条目（面板没开返回 None）。"""
        if clue_log_tab(img) != "记录":          # 「表格」页没有条目可读
            return None
        crops, lines = {}, {}
        for i, (y0, y1) in enumerate(_log_rows(img)):
            c = crop(img, (742, y0 + 2, 1205, y1 - 1))
            if c is None or c.size == 0:
                break
            g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
            if (g > 170).mean() < 0.01:        # 没字 = 后面没有条目了
                break
            k = f"log{i}"
            crops[k] = c
            if y1 - y0 >= 42:
                # 两行的条目（12-06 薇薇安局「所有占格恰好为4格的藏品，其平均单件价值为 / 14,250。」）：
                # OCR 整块只读出第一行，值在第二行丢了 → 按行切开分别读再拼起来
                mid = (y0 + y1) // 2
                lines[k] = [crop(img, (742, y0 + 2, 1205, mid + 1)), crop(img, (742, mid - 1, 1205, y1 - 1))]

        def read_rows(eng, keys):
            req = {}
            for k in keys:
                if k in lines:
                    req.update({f"{k}_{j}": c for j, c in enumerate(lines[k])})
                else:
                    req[k] = crops[k]
            got = eng.read_many(req) if req else {}
            return {k: ("".join(got.get(f"{k}_{j}", "") for j in range(len(lines[k]))) if k in lines else got.get(k, ""))
                    for k in keys}

        keys = list(crops)
        txt = read_rows(self.ocr, keys)
        out, trk = [], self.trk
        for k in keys:
            raw = _norm_ocr(txt.get(k, ""))
            # 「公共线索：」前缀偶尔读花（「公,线家:」）：开头是「公」、几个字内跟着冒号/逗号就当公共线索，前缀统一改回来
            raw = re.sub(r"^公[^:：]{0,3}?[:：,，]", "公共线索:", raw)
            mine = bool(re.match(r"个人线[索素]?[:：]", raw))     # 「个人线索：…」是我自己买的/拍到的
            if not mine and re.search(r"其他玩|获得\d|仅限|线[索素]结果|不含公", raw):
                # 薇薇安技能本身的说明（「随机获得1名其他玩家的1条线索结果…」）：不是信息，偷到的结果是它上面单独的一条
                out.append({"ocr": raw, "public": False, "text": None, "match": 0, "cons": None, "skill_note": True})
                continue
            public = raw.startswith("公共线索") or raw.startswith("公共线")
            body = re.sub(r"^(?:公共|个人|竞拍)线[索素]?[:：]?", "", raw)
            lib_text, cons, ratio = match_clue(self.lib, body)
            rapid = getattr(self.ocr, "rapid", None)
            if lib_text is None and re.search(r"为[件格]", body):
                # 两种 OCR 都会把单独一个彩色数字（「为0件」的 0）丢掉：把最后一段橙色字（数字+件）单独切出来再读
                d = _last_colored_number(crops[k], self.ocr)
                if d is not None:
                    b2 = re.sub(r"为([件格])", rf"为{d}\1", body, count=1)
                    l2, c2, r2 = match_clue(self.lib, b2)
                    if l2 is not None:
                        body, lib_text, cons, ratio = b2, l2, c2, r2
            if (lib_text is None or ratio < 0.6) and rapid is not None:
                # Windows OCR 常丢掉彩色（橙色）的数字/字母：「总数量为0件」读成「总数量为件」→ RapidOCR 再读一次
                t2 = re.sub(r"^公[^:：]{0,3}?[:：,，]", "公共线索:", _norm_ocr(read_rows(rapid, [k]).get(k, "")))
                b2 = re.sub(r"^(?:公共|个人|竞拍)线[索素]?[:：]?", "", t2)
                l2, c2, r2 = match_clue(self.lib, b2)
                if l2 is not None and r2 > ratio:
                    raw, body, lib_text, cons, ratio = t2, b2, l2, c2, r2
            e = {"ocr": raw, "public": public, "text": lib_text, "match": round(ratio, 2), "cons": cons}
            out.append(e)
            if lib_text in (None, "hidden") or ratio < 0.6 or not cons:
                continue
            if "value" in cons:
                trk.clues[key_of(normalize(lib_text))] = cons
            if cons.get("kind") == "reveal_cat_all" and cons.get("category"):
                trk.full_cats.add(cons["category"])
            if cons.get("kind") == "cat_count" and cons.get("value") == 0 and cons.get("category"):
                trk.full_cats.add(cons["category"])          # 某类 0 件：隐藏区域也不会有
            g = trk.got.setdefault(lib_text, {"round": trk.round, "channel": "GIVEN" if public else "LOG"})
            if "value" in cons:
                g["value"] = cons["value"]
        trk.log = out
        trk.est_key = None          # 约束变了：下一帧重算估值
        return out

    # ---------------- OCR：主 OCR 读一遍，解析失败的交给云端 ----------------
    def read(self, crops, need):
        t = time.perf_counter()
        out, todo = {}, {}
        for k, c in crops.items():      # 小图和上次一样就直接用上次的读数（静止画面下 OCR 几乎不花时间）
            sig = _crop_sig(c)
            hit = self.ocr_cache.get(k)
            if hit is not None and hit[0] is not None and sig is not None and np.abs(hit[0] - sig).max() <= 24:
                out[k] = hit[1]
            else:
                todo[k] = (c, sig)
        if todo:
            got = self.ocr.read_many({k: v[0] for k, v in todo.items()}, need)
            for k, (c, sig) in todo.items():
                out[k] = got.get(k, "")
                self.ocr_cache[k] = (sig, out[k])
        ms = {"ocr_main": (time.perf_counter() - t) * 1000, "ocr_n": len(todo)}
        bad = {k: crops[k] for k in crops if not need.get(k, lambda s: bool(s))(out.get(k, ""))}
        if bad and self.ocr_fb is not None:
            t = time.perf_counter()
            try:
                fix = self.ocr_fb.read_many(bad, need)
                out.update({k: v for k, v in fix.items() if v})
                for k, v in fix.items():
                    if v and k in self.ocr_cache:
                        self.ocr_cache[k] = (self.ocr_cache[k][0], v)
            except Exception as e:   # 云端超时或失败：保留本地结果
                out["_cloud_error"] = str(e)[:120]
            ms["ocr_cloud"] = (time.perf_counter() - t) * 1000
            ms["ocr_cloud_n"] = len(bad)
        return out, ms

    # ---------------- 主入口 ----------------
    @property
    def role(self):
        """实际用的我方角色：GUI 里手选的优先，没选就用头像自动识别的。"""
        return self.my_role or self.trk.auto_role

    def peek(self, img):
        """只更新「上一帧」的阶段和画面指纹，不做分析（离线回放视频时模拟连续抓屏用）。"""
        self.prev_phase = detect(img)[0]
        self.grab_hash = dhash(img)

    def step(self, img, force=False):
        T = {}
        t0 = time.perf_counter()
        phase, _ = detect(img)
        T["phase"] = (time.perf_counter() - t0) * 1000
        stable = phase == self.prev_phase
        self.prev_phase = phase
        h = dhash(img)
        still = self.grab_hash is not None and moved(h, self.grab_hash) <= 0.02   # 和上一次抓图几乎一样 = 过场动画已结束
        self.grab_hash = h
        changed = self.last_hash is None or moved(h, self.last_hash) > 0.002
        busy = phase in ("round", "final") or (phase == "settle" and not self.trk.settled)  # 这些阶段画面静止也要继续读（出价会变、结算要两次确认）
        if not force and (not stable or not still or (not changed and not busy)):
            return None
        if phase in ("round", "final") and is_banner(img):     # 阶段横幅：不分析，也不动本局状态
            return None
        self.last_hash, self.stable_phase = h, phase
        rep = {"time": time.strftime("%H:%M:%S"), "phase": phase}
        if phase == "lobby":
            # 12-06 23:30：「匹配成功」弹窗盖在选场界面上时，弹窗的黄绿色被认成「富豪」，佩洛伊斯（个人选购免费、
            # 读不到 3,000 的线索价来纠正）整局按富豪估值和步长出价。弹窗帧不认场次，沿用之前选场界面认出的
            # 也改用严格版（选中卡片描边 > 3000 像素、且是其它卡片的 3 倍以上；phase 版只要 > 400 像素）
            s = None if match_found(img) else lobby_session_strict(img)
            if s and not self.trk.fixed_session:
                self.trk.session = s
            self.trk.reset() if self.trk.settled else None
            if s and not self.trk.fixed_session:
                self.trk.session = s
            rep["session"] = self.trk.session
            if match_found(img) and (MATCH_PENDING is None or time.time() - MATCH_PENDING[0] > 20):
                # 「匹配成功」弹窗：新的一局要开始了。这里就认出 4 个人（开局左侧头像常被技能横幅挡住）
                s0 = self.trk.session
                self.trk.reset()
                self.trk.session = s0
                mr = match_roles(img)
                set_match_roles(mr)
                rep["match_roles"] = mr
        elif phase in ("round", "final"):
            if self.trk.settled:
                # 结算后没经过大厅画面就直接开了下一局（连续匹配）：也当新的一局，清掉上一局的状态
                sess = self.trk.session
                self.trk.reset()
                self.trk.session = sess              # 场次沿用（大厅识别的或手选的）
            r = self._round_or_final(img, phase, T)
            if "skipped" in r:           # 过场帧：不输出建议，界面保持上一帧
                return None
            rep.update(r)
        elif phase == "settle":
            rep.update(self._settle(img, T))
        T["total"] = (time.perf_counter() - t0) * 1000
        rep["ms"] = {k: round(v) if isinstance(v, float) else v for k, v in T.items()}
        if self.save_frames:
            d = HERE.parent / "实测截图" / "自动"; d.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".png", img)          # 中文路径下 cv2.imwrite 会静默失败
            if ok:
                buf.tofile(str(d / f"{time.strftime('%Y%m%d_%H%M%S')}_{phase}.png"))
        self.log.write(json.dumps(rep, ensure_ascii=False, default=str) + "\n"); self.log.flush()
        return rep

    def _round_or_final(self, img, phase, T):
        trk, rep = self.trk, {}
        pend = getattr(self, "pending_log", None)
        if pend is not None:            # 助手窗口点开了「已有线索」面板、抓好了帧：在读屏线程里读（OCR 不跨线程）
            self.pending_log = None
            try:
                got = self.read_clue_log(pend)
                rep["clue_log"] = got if got is not None else "面板没打开"
            except Exception as e:      # noqa: BLE001
                rep["clue_log"] = f"读线索记录出错：{e!r}"
        if clue_log_open(img):          # 面板盖住了右半边：这帧不读板面/线索卡
            return {**rep, "skipped": "「已有线索」面板开着"}
        t = time.perf_counter()
        bimg = crop(img, ROI["board"])
        if phase == "final" and getattr(trk, "grid", None) and trk.blocks and \
                (getattr(trk, "seen_round_board", False) or getattr(trk, "final_reads", 0) >= 3):
            # 最终拍卖阶段板面不会再揭示新东西：沿用进入最终拍卖时的板面。
            # 12-06 薇薇安：拍卖结束「BID LOST」结算框淡入时板面被读成 5 个 S 块，估值从 28 万跳到 136 万，还被记进了对局记录
            grid, blocks = [list(r) for r in trk.grid], [dict(b) for b in trk.blocks]
            rep["board_frozen"] = True
        else:
            grid, blocks = read_board(bimg)
            if phase == "final":
                trk.final_reads = getattr(trk, "final_reads", 0) + 1
            else:
                trk.seen_round_board = True
        grid, blocks, rep["emote"] = mask_emote(img, grid, blocks, getattr(trk, "grid", None), trk.blocks)
        sb = skill_banner_box(img)
        if sb:
            grid, blocks, rep["skill_banner"] = mask_emote(img, grid, blocks, getattr(trk, "grid", None), trk.blocks,
                                                           box=sb, what="技能横幅")
        T["board"] = (time.perf_counter() - t) * 1000
        # 揭示只增不减：块数骤降到一半以下多半是弹窗/动画帧，跳过（连续 6 次都这样就当新的一局，接受）
        if trk.max_blocks >= 10 and len(blocks) < 0.5 * trk.max_blocks and trk.skipped < 6:
            trk.skipped += 1
            return {"skipped": f"板面只读到 {len(blocks)} 块（本局最多 {trk.max_blocks}），疑似过场帧，未更新估值"}
        # 已经看到的实心格不会消失、也不会变品质：上一帧确认过的 C/B/A/S/Z 格有 4 个以上变了，多半是结算动画/弹窗盖住了板面
        pg = getattr(trk, "grid", None)
        lost = 0
        if pg:
            lost = sum(1 for r in range(min(len(pg), len(grid))) for c in range(min(len(pg[r]), len(grid[r])))
                       if pg[r][c] in "CBASZ" and grid[r][c] != pg[r][c])
        if lost > 3 and trk.skipped < 6:
            trk.skipped += 1
            return {"skipped": f"上一帧已确认的 {lost} 个色块格这帧变了/不见了，疑似动画或弹窗，未更新估值"}
        if trk.skipped >= 6 and (lost > 3 or len(blocks) < 0.5 * trk.max_blocks):
            trk.max_blocks = 0
        trk.skipped = 0
        if pg and trk.blocks:
            # 揭示只增不减：上一帧有、这帧整块读成空的（虚线框在闪烁变暗时会这样），沿用上一帧。
            # 但连续 6 帧以上都读成空就不是闪烁：多半是技能横幅/动画那一两帧读出的假块（12-06 艾莲「收藏揭示」横幅的红色
            # 被读成左上角一个 Z 级块，之后整局都沿用，估值和参考下限都被抬高），丢掉
            carry = getattr(trk, "carry", None)
            if carry is None:
                carry = trk.carry = {}
            occ = {(r, c) for b in blocks for r in range(b["r"], b["r"] + b["h"]) for c in range(b["c"], b["c"] + b["w"])}
            for b in blocks:
                carry.pop((b["r"], b["c"], b["h"], b["w"]), None)
            for b in trk.blocks:
                cells = [(r, c) for r in range(b["r"], b["r"] + b["h"]) for c in range(b["c"], b["c"] + b["w"])]
                if not any(x in occ for x in cells) and all(grid[r][c] == "." for r, c in cells):
                    bk = (b["r"], b["c"], b["h"], b["w"])
                    carry[bk] = carry.get(bk, 0) + 1
                    if carry[bk] > 6:
                        continue
                    blocks.append(b)
                    occ.update(cells)
                    grid = [list(row) for row in grid]
                    for r, c in cells:
                        grid[r][c] = pg[r][c]
            blocks.sort(key=lambda x: (x["r"], x["c"]))
        trk.max_blocks = max(trk.max_blocks, len(blocks))
        trk.blocks, trk.grid = blocks, grid
        # 完整信息揭示的藏品：和图鉴图片比对认出是哪一件（每个位置只认一次，一帧最多认 3 件新的，控制耗时）
        t = time.perf_counter()
        fresh = 0
        for b in blocks:
            if b["kind"] != "item":
                continue
            key = (b["r"], b["c"], b["h"], b["w"], b["quality"])
            if key not in trk.items:
                if fresh >= 3:
                    continue
                fresh += 1
                trk.items[key] = identify_item(bimg, b, self.cat)
            res = trk.items[key]
            if res.get("item_id"):
                b["item_id"] = res["item_id"]
            elif res.get("cands"):
                b["cands"] = res["cands"]
            b["item_note"] = res["note"]
        T["items"] = (time.perf_counter() - t) * 1000
        rep["items"] = [{"pos": f"第{b['r'] + 1}行第{b['c'] + 1}列", "size": f"{b['w']}×{b['h']}", "quality": b["quality"],
                         "note": b.get("item_note", "")} for b in blocks if b["kind"] == "item"]
        global MATCH_PENDING
        if MATCH_PENDING and trk.auto_role is None and trk.opponents is None and time.time() - MATCH_PENDING[0] < 150:
            # 匹配成功弹窗里已经认过 4 个人：开局第一帧就有角色，不用等左侧头像清楚（开局技能横幅会挡住它）
            mr = MATCH_PENDING[1]
            MATCH_PENDING = None
            ok = [x["role"] if x["score"] >= 0.75 and x["margin"] >= 0.05 else "?" for x in mr]
            if len(ok) == 4:
                if ok[0] != "?":
                    trk.auto_role = ok[0]
                    trk.role_from_match = True
                # 对手不从匹配弹窗取：弹窗里 2~4 号的顺序和局内 2P/3P/4P 对不上（12-06 薇薇安局正好倒过来，叶瞬光局又是另一种顺序），
                # 而且小头像容易认错（赛维里安认成卡芙卡）。对手一律等局内左侧头像认
                rep["match_roles"] = mr
        if (trk.auto_role is None or trk.opponents is None or "?" in trk.opponents) and trk.role_tries < 3 and avatars_clear(img):   # 每局识别一次头像（约 1 秒），认不准最多再试 2 次；头像被挡/模糊的帧不算
            trk.role_tries += 1
            try:
                seats = seat_roles(img)
                me = [x for x in seats if x["me"]]
                if me and me[0]["score"] >= 0.9 and me[0]["margin"] >= 0.1 and trk.auto_role != me[0]["role"] \
                        and not getattr(trk, "role_from_loop", False) and not (LOOP_ROLE and time.time() - LOOP_ROLE[0] < 1800):
                    trk.auto_role = me[0]["role"]          # 局内头像很有把握时纠正匹配弹窗认的（自动循环选的角色除外）
                    trk.role_from_match = False
                elif trk.auto_role is None and me and me[0]["score"] >= 0.7 and me[0]["margin"] >= 0.05:
                    trk.auto_role = me[0]["role"]
                elif trk.auto_role is None and LOOP_ROLE and time.time() - LOOP_ROLE[0] < 1800:
                    # 12-06 佩洛伊斯：匹配弹窗和左侧头像都认不出，整局「等头像认出我的角色」一步没动。自动循环刚选的角色就是我
                    trk.auto_role = LOOP_ROLE[1]
                    trk.role_from_loop = True
                # 12-06 薇薇安第 3 局：库里没有的黑发红眼头像以 0.68 认成了菲欧妮（金发）。实拍库里认对的都在 0.96 以上，
                # 门槛提到 0.75：宁可「?」也不要认错对手
                opp = [x["role"] if x["score"] >= 0.75 and x["margin"] >= 0.05 else "?" for x in seats if not x["me"]]
                if trk.opponents and len(trk.opponents) == len(opp):    # 前几次认出的保留，只补「?」
                    opp = [a if a != "?" else b for a, b in zip(trk.opponents, opp)]
                trk.opponents = opp
                rep["seats"] = seats
            except Exception as e:     # noqa: BLE001
                rep["seats_error"] = repr(e)
        cats = {}
        for b in blocks:
            if b.get("category"):
                cats[b["category"]] = cats.get(b["category"], 0) + 1
        rep["board"] = {"blocks": len(blocks), "cells": "\n".join("".join(r) for r in grid), "cats": cats}

        crops, need = {"ref": crop(img, ROI["ref_value"]), "title": crop(img, ROI["title_round"])}, {}
        need["ref"] = lambda s: parse_range(s) is not None
        cards = []
        if phase == "round":
            t = time.perf_counter()
            for i in range(3):
                r = card_rois(i)
                card = crop(img, r["card"])
                if not card_present(card):
                    continue
                cc = classify_card(card)
                cards.append({"i": i, "star": cc["star"], "channel": card_channel(card), "check": card_checked(card),
                              "leader": bid_leader(img, i)})
                crops[f"label{i}"] = card_label(card)       # 图标框底下的 BUY / BID / GIVEN 字样
                need[f"label{i}"] = lambda s: label_channel(s, None) is not None
                crops[f"text{i}"] = crop(img, r["text"]); crops[f"price{i}"] = after_icon(crop(img, r["price"]))
                need[f"text{i}"] = lambda s: len(s) >= 6
                need[f"price{i}"] = lambda s: num_ok(s, 100, 100) is not None
            T["cards_cv"] = (time.perf_counter() - t) * 1000
        else:
            for i in range(4):
                crops[f"bid{i}"] = after_icon(crop(img, final_row(i)["amount"]))
                need[f"bid{i}"] = lambda s: num_ok(s) is not None
            crops["my_bid"] = crop(img, ROI["my_bid"]); crops["bids_left"] = crop(img, ROI["bids_left"])
            need["my_bid"] = lambda s: num_ok(s.split(":")[-1].split("：")[-1]) is not None
            need["bids_left"] = lambda s: bool(re.search(r"[：:]\s*[0-5]$", _norm_ocr(s)))
            # 顶部倒计时（30 秒，最后几秒有人出价会拉回约 5 秒）：放大 2 倍读；读不出不追加兜底 OCR（省时间）
            crops["timer"] = cv2.resize(crop(img, TIMER_ROI), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            need["timer"] = lambda s: True
            if getattr(trk, "steps", None) is None:
                # 加价按钮上的字（大众「+20,000」「+100,000」）：新贵场步长没标定过，按读到的用；读到一次就不再读
                crops["step_s"] = crop(img, (925, 508, 1050, 540)); crops["step_b"] = crop(img, (1065, 508, 1192, 540))
                need["step_s"] = need["step_b"] = lambda s: num_ok(s, 1000, 1000) is not None
        txt, ms = self.read(crops, need)
        T.update(ms)
        rep["ocr"] = {k: v for k, v in txt.items() if not k.startswith("_")}
        r = parse_range(txt.get("ref"))
        if r is not None:
            trk.ref = r
        rep["ref"] = trk.ref
        m = re.search(r"(\d)\s*回合", txt.get("title", ""))     # 「第」偶尔被读错（如「魘1回合」）
        if phase == "final" and isinstance(trk.round, int) and trk.round < 4 and trk.preempt is None:
            trk.preempt = trk.round          # 没打完 4 回合就进了最终拍卖 = 有人按了「提前竞拍」
        trk.round = int(m.group(1)) if m else ("final" if phase == "final" else trk.round)

        # 线索卡 -> 已揭晓约束 / 可买选项
        offers = []
        for c in cards:
            i = c["i"]
            c["channel"] = label_channel(txt.get(f"label{i}"), c["channel"])
            qc = text_quality(crops.get(f"text{i}"), _qpos(txt.get(f"text{i}", "")))
            if qc:
                txt[f"text{i}"] = fix_quality(txt.get(f"text{i}", ""), qc)
            lib_text, cons, ratio = match_clue(self.lib, txt.get(f"text{i}", ""))
            rapid = getattr(self.ocr, "rapid", None)
            if (lib_text is None or ratio < 0.6) and rapid is not None and f"text{i}" in crops:
                # Windows OCR 偶尔丢掉彩色的品质字母（如「所有C级」读成「斯有级」）：没配上时用 RapidOCR 再读一次
                t2 = rapid.read_many({f"text{i}": crops[f"text{i}"]}).get(f"text{i}", "")
                t2 = fix_quality(t2, qc)
                l2, c2, r2 = match_clue(self.lib, t2)
                if l2 is not None and r2 > ratio:
                    lib_text, cons, ratio = l2, c2, r2
                    txt[f"text{i}"] = t2
            price = num_ok(txt.get(f"price{i}"), 100, 100)
            if price and c["channel"] == "BUY" and price not in BUY_PRICE.values():
                price = None             # BUY 卡价格只可能是 1,000 / 3,000 / 6,000
            c.update(text=lib_text, ocr=txt.get(f"text{i}"), match=round(ratio, 2), price=price)
            if price and c["channel"] == "BUY" and not trk.fixed_session:
                for s, p in BUY_PRICE.items():
                    if p == price:
                        trk.session = s
            if lib_text == "hidden":
                c["status"] = "hidden"
                continue
            if lib_text is None or ratio < 0.6:
                c["status"] = "unmatched"
                continue
            has_price = bool(price) or bool(re.search(r"\d{3}", _norm_ocr(txt.get(f"price{i}") or "")))
            revealed = c.get("check") or (not has_price and bool(cons and "value" in cons))
            if revealed:           # 右侧有绿色对勾 = 已揭晓/公共线索（GIVEN）；带价格的是待售卡，正文里的「?」常被读成 7
                if cons and "value" in cons:
                    trk.clues[key_of(normalize(lib_text))] = cons
                g = trk.got.setdefault(lib_text, {"round": trk.round, "channel": c["channel"]})
                if cons and "value" in cons:
                    g["value"] = cons["value"]
                if cons and cons.get("kind") == "reveal_cat_all" and cons.get("category"):
                    trk.full_cats.add(cons["category"])     # 「显示X类藏品的轮廓」揭晓后：该类全部在板面上，隐藏区域不会再有
                c["status"] = "revealed"     # 「显示…轮廓/品质/完整信息」类：信息已画在板面上，由板面识别带入
            else:
                offers.append({**(cons or {"kind": "unknown"}), "text": lib_text, "channel": c["channel"],
                               "star": c["star"], "price": price})
                c["status"] = "offer"
        rep["cards"] = cards
        rep["session"] = trk.session or "大众"
        rep["got_clues"] = [{"text": k, **v} for k, v in trk.got.items()]
        if trk.auto_role is None and LOOP_ROLE and time.time() - LOOP_ROLE[0] < 1800:
            trk.auto_role = LOOP_ROLE[1]          # 匹配弹窗没认出我（头像还没认或认不准）：自动循环刚选好并核对过名字的角色就是我
            trk.role_from_loop = True
        rep["role_src"] = "手选" if self.my_role else (("自动循环选的" if getattr(trk, "role_from_loop", False) else
                                                     "匹配界面识别" if getattr(trk, "role_from_match", False) else "头像识别")
                                                    if trk.auto_role else "未识别")
        if trk.opponents:
            rep["opponents"] = trk.opponents
        if trk.preempt:
            rep["preempt"] = f"第 {trk.preempt} 回合有人提前竞拍，直接进了最终拍卖"

        # 估值
        t = time.perf_counter()
        st = GameState(session=trk.session or "大众", blocks=to_engine_blocks(blocks),
                       clues=list(trk.clues.values()), ref_range=trk.ref, rotate_ok=False)   # 不旋转：12-05 五局按不旋转算的块价值区间和游戏参考估值逐元相等，允许旋转就对不上
        if grid:
            st.black_cells = sum(row.count(".") for row in grid)   # 未揭示格（含空格子）：隐藏藏品总格数不会超过它
        if trk.full_cats:
            st.full_categories = sorted(trk.full_cats)
        if trk.ref and st.blocks:
            from engine import revealed_range
            rr = revealed_range(self.cat, st)
            if rr:
                exact = abs(rr[0] - trk.ref[0]) <= 0.02 * max(trk.ref[0], 1) and abs(rr[1] - trk.ref[1]) <= 0.02 * max(trk.ref[1], 1)
                # 板上有「只知品类、尺寸未知」的格子或技能信息时，游戏的区间本来就比我们只按板面算的窄（12-06 卡芙卡/艾莲/薇薇安）。
                # 游戏区间落在我们区间里面 = 一致；只有游戏下限比我们低、或上限比我们高，才说明板面读多了/读错了（如技能横幅读成 Z 块）
                ok = exact or (rr[0] <= trk.ref[0] * 1.02 and rr[1] >= trk.ref[1] * 0.98)
                rep["ref_check"] = {"ours": list(rr), "game": list(trk.ref), "ok": ok, "exact": exact}
        role_note = apply_role(st, self.role, trk.round)
        if role_note:
            rep["role_fact"] = role_note
        key = json.dumps([st.session, st.ref_range, st.clues, [b.__dict__ if hasattr(b, "__dict__") else b for b in st.blocks]],
                         ensure_ascii=False, default=str, sort_keys=True)
        if key == getattr(trk, "est_key", None) and trk.last_res is not None:   # 局面没变：沿用上次估值（出价变化时不用重算引擎）
            res, dropped = trk.last_res, getattr(trk, "last_dropped", "")
        else:
            res, dropped = self._estimate(st)
            trk.est_key, trk.last_dropped = key, dropped
        if dropped:
            rep["fallback"] = dropped
        trk.last_res = res
        T["engine"] = (time.perf_counter() - t) * 1000
        cap = bid_cap(res, 0.3)
        trk.last_est = {"mean": round(res.mean), "p30": round(res.q(.3)), "p50": round(res.q(.5)), "cap": cap["cap"],
                        "raw_mean": round(getattr(res, "raw_mean", res.mean))}
        rep["estimate"] = {**trk.last_est, "p10": round(res.q(.1)), "p70": round(res.q(.7)), "p90": round(res.q(.9)),
                           "notes": res.notes, "ess": round(float(res.ess)), "cap_detail": cap}
        qc = {}
        for b in blocks:
            if b["kind"] != "grey" and b["quality"]:
                qc[b["quality"]] = qc.get(b["quality"], 0) + 1
        # 板面件数已经是「全场总数」的品质：技能标了全部可见，或线索「X 级 N 件」和板面数一致。结算学习只用这些
        complete = set(st.full_qualities) | {c["quality"] for c in st.clues
                                             if c.get("kind") == "count_eq" and qc.get(c.get("quality"), 0) == c.get("value")}
        rep["reason"] = {"board_q": qc, "board_complete": sorted(complete, key="CBASZ".index), "clues": list(trk.clues.values()), "round": trk.round,
                         "role": self.role, "black": st.black_cells, "relax": res.relax, "session_src": "手动" if trk.fixed_session else "按线索价格识别",
                         "full_cats": sorted(trk.full_cats),
                         "log": [e.get("text") or e.get("ocr") for e in trk.log if not e.get("public")]}
        cells = {}
        for b in blocks:
            if b["kind"] != "grey" and b["quality"]:
                cells[b["quality"]] = cells.get(b["quality"], 0) + b["cells"]
        for c in trk.clues.values():   # 线索给出的总占格优先于板面数出的
            if c.get("kind") == "cells_eq":
                cells[c["quality"]] = max(cells.get(c["quality"], 0), c["value"])
        f = formula_estimate(cells, session=trk.session or "大众")
        rep["formula"] = {**f, **cross_check(res, f)}

        t = time.perf_counter()
        if phase == "round" and offers:
            ranked = rank_clues(res, offers, trk.session or "大众", role=self.role, round_no=trk.round)
            rep["clue_rank"] = [{k: o.get(k) for k in ("text", "channel", "star", "price", "std_drop", "score", "note")}
                                for o in ranked]
            rep["clue_plan"] = clue_plan(ranked, role=self.role, session=trk.session or "大众")
            if self.role is None and trk.role_tries < 3:
                # 角色还没认出来：买不买线索很依赖角色（雅在大众场几乎不买），先别给「买」
                rep["clue_plan"] = {**rep["clue_plan"], "action": "skip",
                                    "reason": "正在识别你的角色（下一帧就好），先别急着买线索；也可以在上方「我的角色」手选"}
            lead = {c.get("text"): c.get("leader") for c in cards if c.get("channel") == "BID" and c.get("status") == "offer"}
            pl_ = rep["clue_plan"]
            mine = [t for t, who in lead.items() if who == "me"]
            if mine:
                # 线索拍卖规则：我在某条线索上是最高价时，不能再竞拍别的线索；被超过（或还没出价）才能选
                rep["bid_leading"] = mine
                pl_.update(action="hold", pick=mine[0],
                           reason=f"你目前是「{mine[0]}」的最高价：这时不能竞拍别的线索，等着；被超过后再按排序重新选")
            elif pl_.get("action") in ("bid", "skip") and any(w is not None for w in lead.values()):
                pl_["reason"] += "（你现在没有领先任何一条，可以出价）"
            # 个人选购每回合限 1 条（佩洛伊斯有免费额外次数、菲欧妮第 1 回合可多买 1 条）：已经买过就别再推荐
            bought = any(c.get("status") == "revealed" and c.get("channel") == "BUY" for c in cards)
            extra_ok = self.role == "佩洛伊斯" or (self.role == "菲欧妮" and trk.round == 1)
            if bought and not extra_ok and all(o.get("channel") == "BUY" for o in offers):
                rep["clue_plan"] = {"action": "done", "reason": "本回合个人选购已经买过（每回合 1 条），等线索拍卖"}
        if phase == "final":
            bids = [num_ok(txt.get(f"bid{i}")) or 0 for i in range(4)]
            my = num_ok((txt.get("my_bid") or "").split(":")[-1]) or 0
            m_left = re.search(r"([0-5])$", _norm_ocr(txt.get("bids_left") or ""))
            left = int(m_left.group(1)) if m_left else 5
            cur = max(bids)
            me = my_row(img)        # 哪一行是我（右侧红色头像标记）；「我的出价」框只是待确认的输入值，不代表已出价
            leading = me == 0 and cur > 0
            rep["final"] = {"bids": bids, "my_bid": my, "bids_left": left, "my_row": me,
                            "secs": final_secs(trk, txt.get("timer"))}
            if getattr(trk, "steps", None) is None:
                s_, b_ = num_ok(txt.get("step_s"), 1000, 1000), num_ok(txt.get("step_b"), 1000, 1000)
                if s_ and b_ and 2 <= b_ / s_ <= 10 and b_ % s_ == 0:
                    trk.steps = (s_, b_)
            rep["final"]["steps_read"] = getattr(trk, "steps", None)
            # 标定过的场次（大众/富豪）用标定值；没标定的（新贵）用按钮上读到的
            steps = STEPS.get(trk.session or "大众") or getattr(trk, "steps", None) or (20_000, 100_000)
            rep["final"]["steps"] = STEPS.get(trk.session or "大众") or getattr(trk, "steps", None)
            # 还没人出价时，输入框里的默认值就是起拍价（最低出价）：建议不能低于它
            if getattr(trk, "min_bid", None) is None and cur == 0 and my > 0:
                trk.min_bid = my           # 进最终拍卖第一眼看到的输入框默认值（之后你按 ± 改了也不影响）
            mb = getattr(trk, "min_bid", None)
            base = cur if cur > 0 or not mb else max(mb - steps[0], 0)
            rep["final"]["min_bid"] = mb
            rep["advice"] = final_auction_advice(res, base, leading, left, info_edge=0.3,
                                                 steps=rep["final"]["steps"])
            if trk.preempt:
                rep["advice"]["reason"] += f"；注意第 {trk.preempt} 回合有人提前竞拍（抢拍者多拿了奖励线索，信息可能比你多），别超过上限"
        T["decide"] = (time.perf_counter() - t) * 1000
        return rep

    def _box_prior(self, session):
        """本场实测盒子总价分布（settle_log.box_prior），60 秒缓存。self.use_box_prior=False 可关。"""
        if not getattr(self, "use_box_prior", True) or not session:
            return None
        c = getattr(self, "_bp_cache", None)
        if c and c[0] == session and time.time() - c[1] < 60:
            return c[2]
        try:
            from settle_log import box_prior
            bp = box_prior(session)
        except Exception:       # noqa: BLE001
            bp = None
        self._bp_cache = (session, time.time(), bp[:2] if bp else None)
        return self._bp_cache[2]

    def _estimate(self, st):
        """估值。约束互相矛盾（多半是 OCR 读错）时有效样本为 0：依次去掉参考估值、线索、两者再算，并在日志里标出。"""
        import dataclasses
        tries = [("", {}), ("去掉参考估值", {"ref_range": None}), ("去掉线索", {"clues": []}),
                 ("去掉参考估值和线索", {"ref_range": None, "clues": []})]
        for name, change in tries:
            s2 = dataclasses.replace(st, **change) if change else st
            res = estimate(self.cat, s2, n=self.n, seed=1, keep_stats=True,   # 保留样本统计：买线索可精确算聚合类线索的信息量
                           box_prior=self._box_prior(st.session))
            w = res.weights
            if res.ess > 0 and np.isfinite(w).all() and w.sum() > 0:
                return self._calibrate(res, st), name
        return res, "全部约束都去掉仍无有效样本"

    # 12-06 新贵 38 局回溯：估值均值和真值相关 0.75，但被压扁了：真值 ≈ 1.68 × 估值 − 91 万（残差标准差约 128 万）。
    # 把样本按这条线拉伸（只改新贵）；raw_mean 记原始均值，以后重新拟合用。CALIB 里删掉该场次即关闭。
    CALIB = {"新贵": (-908_198, 1.68)}

    def _calibrate(self, res, st):
        c = self.CALIB.get(st.session)
        res.raw_mean = res.mean
        if not c:
            return res
        a, b = c
        V = res.values.astype(float)
        floor = np.maximum(V * 0.5, float(st.ref_range[0]) if st.ref_range else 0.0)
        res.values = np.maximum(a + b * V, floor)
        res.notes = list(res.notes) + [f"按本场实测校正：估值 × {b} {a / 1e4:+.0f} 万（原均值 {res.raw_mean:,.0f}）"]
        return res

    def _settle(self, img, T):
        trk = self.trk
        crops = {"box": crop(img, ROI["settle_box_value"]), "paid": crop(img, ROI["settle_paid"]),
                 "title": crop(img, ROI["settle_title"])}
        txt, ms = self.read(crops, {"box": lambda s: num_ok(s, 50, 1000) is not None, "paid": lambda s: num_ok(s, 50, 1000) is not None})
        T.update(ms)
        box, paid = num_ok(txt.get("box"), 50, 1000), num_ok(txt.get("paid"), 50, 1000)
        rep = {"box_value": box, "paid": paid, "title": txt.get("title"), "last_estimate": trk.last_est,
               "ocr": {k: txt.get(k) for k in ("box", "paid")}}
        prev, trk.settle_seen = getattr(trk, "settle_seen", None), (box, paid)
        if (box, paid) != prev:      # 结算数字有滚动动画，连续两次读数一致才算数
            rep["pending"] = "等下一帧确认读数"
            return rep
        if trk.settled and getattr(trk, "settle_tq", None) is not None:
            rep["truth_quantile"] = trk.settle_tq     # 后面几帧也带上（自动循环记结算时拿的是最新一帧，原来拿不到 → 日志里 truth_q 为空）
        if box and trk.last_res is not None and not trk.settled:
            res = trk.last_res
            rep["truth_quantile"] = trk.settle_tq = round(float(res.weights[res.values <= box].sum()), 2)
            try:
                if not self.auto_log:
                    raise RuntimeError("截图测试：不写结算日志")
                from settle_log import log_settlement
                log_settlement(trk.session or "大众", box, price=paid,
                               est={**(trk.last_est or {}), "truth_q": rep["truth_quantile"]},
                               note="auto", learn=False)   # 自动记录不学习；件数核对后再用 settle_log 学习
            except Exception as e:
                rep["log_error"] = str(e)
            trk.settled = True
        return rep


def show(rep):
    """控制台看板（一屏摘要）。"""
    if not rep:
        return
    ms = rep.get("ms", {})
    head = f"[{rep['time']}] {rep['phase']:<6} 用时 {ms.get('total', 0):,} ms"
    parts = [f"{k}={v}" for k, v in ms.items() if k != "total"]
    print(head, " | ", " ".join(parts))
    if rep["phase"] in ("round", "final"):
        e = rep["estimate"]
        print(f"  场次 {rep['session']}  参考估值 {rep.get('ref')}  板面 {rep['board']['blocks']} 块  已揭晓线索 {len(rep.get('cards', []))}")
        print(f"  估值 E={e['mean']:,}  P30={e['p30']:,}  P50={e['p50']:,}  P70={e['p70']:,}  出价上限 {e['cap']:,}")
        f = rep["formula"]
        print(f"  单格公式 {f['estimate']:,}（{'已校准' if f['calibrated'] else '未校准，仅参考'}）{f['note'] if f.get('warn') else ''}")
        for c in rep.get("cards", []):
            print(f"  卡{c['i'] + 1} {c['star']}★ {c['channel']} {c.get('price')}  {c.get('status')}  {c.get('text') or c.get('ocr')}")
        for o in rep.get("clue_rank", [])[:3]:
            print(f"  → 买线索优先：{o['text']}（{o['price']}，每千元降标准差 {o['score']}）")
        if rep.get("clue_plan"):
            print(f"  → 建议：{rep['clue_plan']['reason']}")
        for g in rep.get("got_clues", []):
            print(f"  已揭晓 第{g.get('round')}回合 {g.get('channel')}：{g['text']}" + (f" = {g['value']}" if g.get("value") is not None else ""))
        if rep.get("preempt"):
            print(f"  ⚠ {rep['preempt']}")
        if "advice" in rep:
            a = rep["advice"]
            print(f"  → 最终拍卖：{a['action']} {a.get('target', '')}  {a['reason']}  （上限 {a['cap']:,}，放手价 {a['walkaway']:,}）")
    elif rep["phase"] == "settle":
        print(f"  结算：盲盒价值 {rep.get('box_value')}  成交 {rep.get('paid')}  上次估值 {rep.get('last_estimate')}  真值分位 {rep.get('truth_quantile')}")
    elif rep["phase"] == "lobby":
        print(f"  选场：{rep.get('session')}")


def safe_step(pl, img, force=False):
    """单帧出错不让整个读屏停掉：记下错误，继续下一帧。"""
    try:
        return pl.step(img, force=force)
    except Exception as e:      # noqa: BLE001
        import traceback
        err = {"time": time.strftime("%H:%M:%S"), "phase": "error", "error": repr(e), "trace": traceback.format_exc()[-800:]}
        pl.log.write(json.dumps(err, ensure_ascii=False) + "\n"); pl.log.flush()
        print("  [出错，已跳过这一帧]", repr(e))
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--image", nargs="*")
    ap.add_argument("--video")
    ap.add_argument("--step", type=int, default=30)
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--session")
    ap.add_argument("--no-cloud", action="store_true")
    ap.add_argument("--save-frames", action="store_true")
    ap.add_argument("--ocr", default="hybrid", choices=["hybrid", "rapid", "windows"],
                    help="hybrid（默认：正文 Windows OCR + 数字 RapidOCR）/ rapid（全用 RapidOCR）/ windows（全用系统 OCR）")
    a = ap.parse_args()
    pl = Pipeline(a.session, cloud=not a.no_cloud, save_frames=a.save_frames, ocr=a.ocr)
    print("初始化", round(pl.init_ms), "ms；", "；".join(pl.notes))
    if a.image:
        for p in a.image:
            img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
            show(safe_step(pl, img, force=True))
    elif a.video:
        cap = cv2.VideoCapture(a.video); i = 0
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        while True:
            ok, img = cap.read()
            if not ok:
                break
            # 模拟实机 0.5 秒一抓：在每个采样帧之前 0.5 秒先「看一眼」，用于判断画面是否已静止、阶段是否稳定
            lag = min(int(round(fps * a.interval)), a.step - 1)
            if lag > 0 and (i + lag) % a.step == 0:
                pl.peek(img)
            if i % a.step == 0:
                show(safe_step(pl, img))
            i += 1
    elif a.watch:
        from capture import Grabber
        g = Grabber(); k = 0
        print("开始监视游戏窗口（Ctrl+C 退出）。只读屏，不会点击或输入。")
        while True:
            t = time.perf_counter()
            img, found = g.grab(refind=(k % 10 == 0)); k += 1
            if not found and k % 10 == 1:
                print("没找到「绝区零」窗口，先用整屏。游戏请设为窗口化或无边框。")
            elif k == 1:
                print("截图方式：" + g.mode)
            rep = safe_step(pl, img)
            if rep and "ms" in rep:
                rep["ms"]["capture"] = round((time.perf_counter() - t) * 1000 - rep["ms"]["total"])
                show(rep)
            time.sleep(max(0.0, a.interval - (time.perf_counter() - t)))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
