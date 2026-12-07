# -*- coding: utf-8 -*-
"""全自动循环：选场 → 匹配 → 准备 → （对局中的买线索/竞拍/出价由 gui_auto 的面板按建议执行）→ 结算记录并学习 → 下一步 → 再匹配。
只在总开关为 auto（真点）或 dry（演练）时运行；任何时候按紧急停止热键都会停。
遇到不认识的画面太久（大厅/匹配 25 秒，对局中 90 秒）会暂停循环并存一张截图到 实测截图\\自动操作\\，等你看是什么界面。"""
from __future__ import annotations

import re
import threading
import time

import cv2
import numpy as np

import actions
from actions import Plan, Step, ROLE_COLS, ROLE_TOPS, ROLE_NAME_ROI
from layout import fit_169, crop
from phase import detect


def _set_loop_role(role):
    """告诉读屏：这局我方是 role（匹配弹窗 / 头像认不出时用，12-06 佩洛伊斯整局没认出、一步没动）。"""
    try:
        import live
        live.LOOP_ROLE = (time.time(), role)
    except Exception:       # noqa: BLE001
        pass

# 按钮坐标在 actions.TARGETS（lobby_*/match_ready/settle_next）


def _base(img):
    x0, y0, w, h = fit_169(img.shape[1], img.shape[0])
    return cv2.resize(img[y0:y0 + h, x0:x0 + w], (1280, 720), interpolation=cv2.INTER_AREA)


def is_match_found(img):
    """「匹配成功」：画面中部一条黄色横幅（实测 0.95，其它界面 ≤0.03）。"""
    hsv = cv2.cvtColor(_base(img)[205:330], cv2.COLOR_BGR2HSV)
    y = ((hsv[..., 0] >= 15) & (hsv[..., 0] <= 35) & (hsv[..., 1] > 70) & (hsv[..., 2] > 150)).mean()
    return float(y) > 0.6


def is_stash(img):
    """拍下盲盒后的「选择物品，放入研究站仓库」弹窗：大片土黄色横幅 + 「下一步」左边的绿色对勾。
    下面同样是模糊的大厅，模板会认成 lobby。实测这张 绿 0.31 / 土黄 1.00；其它 376 张截图 绿 ≤0.22、土黄 ≤0.87，两样同时过线的 0 张。"""
    hsv = cv2.cvtColor(_base(img), cv2.COLOR_BGR2HSV)
    c = hsv[542:566, 648:672]
    green = ((c[..., 0] >= 45) & (c[..., 0] <= 85) & (c[..., 1] > 120) & (c[..., 2] > 120)).mean()
    t = hsv[260:500, 20:300]
    tan = ((t[..., 0] >= 8) & (t[..., 0] <= 30) & (t[..., 1] >= 40) & (t[..., 1] <= 170)
           & (t[..., 2] >= 90) & (t[..., 2] <= 230)).mean()
    bar = hsv[245:270, 340:940, 2].mean()          # 「选择物品，放入研究站仓库」那条黑底
    return float(green) > 0.2 and float(tan) > 0.92 and float(bar) < 70


def is_popup(img):
    """大厅上面盖了一条全宽黑色横幅的弹窗（「获得 158000 竞拍硬币」等）：点弹窗外面任意处就关。
    中间横幅很黑（V 均值 < 20）但不是纯黑（有字和图标，标准差 > 15），顶栏被压暗。
    实测弹窗 12.6~13.2；其余截图最低 26.8（最终拍卖），纯黑过场帧标准差 0。"""
    v = cv2.cvtColor(_base(img), cv2.COLOR_BGR2HSV)[..., 2]
    band = v[250:480]
    if float(band.mean()) < 20 and float(band.std()) > 15 and float(v[0:80].mean()) < 25:
        return True
    # 局内弹窗（最终拍卖「出价过低，请按最新价格重新出价 / 确定」「不要重复加价」）：横幅窄一些、上下是模糊的局内画面。
    # 看整行都很暗（行均值 < 22）的连续行：弹窗 ≥ 60 行、起点 230~420；580 帧局内/结算截图最多 46 行且在顶部
    return dark_band(v) >= 50


def dark_band(v, lo=200, hi=440):
    rows = v.mean(1)
    best = cur = 0
    for i in range(lo, min(hi + 120, len(rows))):
        if rows[i] < 22:
            cur += 1
            if i - cur + 1 <= hi:
                best = max(best, cur)
        else:
            cur = 0
    return best


def screen_state(img):
    if img is None:
        return "none"
    if is_match_found(img):          # 匹配成功弹窗下面是模糊的大厅，模板仍会认成 lobby：先判它
        return "match_found"
    if is_stash(img):
        return "stash"
    if is_popup(img):
        return "popup"
    return detect(img)[0]


_PORTRAITS = None


def _portraits():
    global _PORTRAITS
    if _PORTRAITS is None:
        from pathlib import Path
        _PORTRAITS = {}
        for f in sorted((Path(__file__).resolve().parent / "avatars").glob("*.png")):
            a = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
            if a is not None:
                _PORTRAITS[f.stem] = a
    return _PORTRAITS


def _cell_score(cell, portrait):
    best = -1.0
    for w in range(176, 262, 14):
        t = cv2.resize(portrait, (w, int(portrait.shape[0] * w / portrait.shape[1])), interpolation=cv2.INTER_AREA)
        if t.shape[0] >= cell.shape[0] and t.shape[1] >= cell.shape[1]:
            best = max(best, float(cv2.matchTemplate(t, cell, cv2.TM_CCOEFF_NORMED).max()))
    return best


# 角色选择弹窗 12 格的固定排列（12-05 / 12-06 每次都一样）
ROLE_GRID = (("挽昼", "蕾米埃尔", "星见雅", "薇薇安"),
             ("卡芙卡", "南宫羽", "佩洛伊斯", "艾莲"),
             ("赛维里安", "叶瞬光", "菲欧妮", "妮可"))
GRID_VIEW = (212, 572)          # 格子列表可见区域上下边（1280 基准）
NAME_DY = 107                   # 格子顶边到名字条中心


def grid_shift(img):
    """格子列表可能被滚动过（12-06：上次选了第 3 行的叶瞬光，再打开时列表停在底部，整体上移约 65 像素，第 1 行只露名字条）。
    用一定完整可见的第 2 行 4 格和它们的立绘比，找纵向偏移。返回 (偏移, 平均分)；弹窗没开时平均分很低。"""
    if img is None:
        return 0, -1.0
    P = _portraits()
    best = (0, -1.0)
    for dy in (0, -65, -10, -20, -30, -40, -50, -58, -72, -80):
        top = ROLE_TOPS[1] + dy
        ss = []
        for x, name in zip(ROLE_COLS, ROLE_GRID[1]):
            c = crop(img, (x - 44, top + 4, x + 44, top + 70))
            if c is None or not c.size or name not in P:
                continue
            c = cv2.resize(c, (176, 132), interpolation=cv2.INTER_AREA)
            ss.append(_cell_score(c, P[name]))
        if ss:
            m = sum(ss) / len(ss)
            if m > best[1]:
                best = (dy, m)
            if m >= 0.75:
                break
    return best


def popup_open(img):
    """「角色选择」弹窗开着没有：第 2 行 4 格和固定排列的立绘平均对得上（≥0.6），列表滚动过也认得出。"""
    return grid_shift(img)[1] >= 0.6


def find_role_cell(img, role):
    """「角色选择」弹窗里找 role 的格子。返回 ((x, y) 基准坐标, 分数) 或 (None, 原因)。
    先找列表的滚动偏移，再按固定排列定位；格子完整可见时和官方立绘比对核实，被滚出视野只露名字条的（第 1 行）点名字条。
    点完后右侧名字还有 OCR 核对，所以这里认错也不会选错人。"""
    P = _portraits()
    dy, m = grid_shift(img)
    if m < 0.6:
        return None, f"弹窗好像没打开（第 2 行立绘平均 {m:.2f}）"
    pos = [(r, c) for r, row in enumerate(ROLE_GRID) for c, n in enumerate(row) if n == role]
    if not pos:
        return None, f"{role} 不在角色列表里"
    r, ci = pos[0]
    x, top = ROLE_COLS[ci], ROLE_TOPS[r] + dy
    y0, y1 = max(top + 4, GRID_VIEW[0]), min(top + 70, GRID_VIEW[1])
    if y1 - y0 >= 50 and role in P:
        c = cv2.resize(crop(img, (x - 44, y0, x + 44, y1)), (176, 2 * (y1 - y0)), interpolation=cv2.INTER_AREA)
        s = _cell_score(c, P[role])
        if s >= 0.6:
            return (x, (y0 + y1) // 2), round(s, 3)
    name_y = top + NAME_DY
    if GRID_VIEW[0] + 8 <= name_y <= GRID_VIEW[1] - 8:
        return (x, name_y), round(m, 3)       # 只露名字条：点名字（之后 OCR 核对右侧名字）
    return None, f"{role} 的格子被滚出视野（偏移 {dy}）"


def selected_role(img):
    """弹窗里现在选中的是谁：选中格有一圈亮黄框，数每格外框附近的亮黄像素，最多的那格（≥150 像素）。弹窗没开返回 None。"""
    dy, m = grid_shift(img)
    if m < 0.6:
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    best, pos = 0, None
    for r in range(3):
        for c in range(4):
            x, top = ROLE_COLS[c], ROLE_TOPS[r] + dy
            y0, y1 = max(top - 8, GRID_VIEW[0]), min(top + 130, GRID_VIEW[1])
            if y1 - y0 < 20:
                continue
            band = hsv[y0:y1, x - 60:x + 60]
            n = int(((band[..., 0] >= 20) & (band[..., 0] <= 40) & (band[..., 1] > 150) & (band[..., 2] > 150)).sum())
            if n > best:
                best, pos = n, (r, c)
    return ROLE_GRID[pos[0]][pos[1]] if pos is not None and best >= 150 else None


LOBBY_ROLE_ROI = (1162, 548, 1220, 604)     # 大厅右下当前角色头像（1280×720 基准）


def _lobby_dir():
    from pathlib import Path
    d = Path(__file__).resolve().parent / "avatars_lobby"
    d.mkdir(exist_ok=True)
    return d


def lobby_portrait(img):
    c = crop(img, LOBBY_ROLE_ROI) if img is not None else None
    if c is None or not c.size:
        return None
    return cv2.resize(c, (58, 56), interpolation=cv2.INTER_AREA)


def current_lobby_role(img):
    """大厅右下头像现在是谁：和 avatars_lobby/<角色>.png 比（选角色成功后自动存）。返回 (角色, 分数) 或 (None, 分数)。"""
    c = lobby_portrait(img)
    if c is None:
        return None, 0.0
    best = (None, 0.0)
    for f in _lobby_dir().glob("*.png"):
        t = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
        if t is None or t.shape != c.shape:
            continue
        s = float(cv2.matchTemplate(c, t, cv2.TM_CCOEFF_NORMED).max())
        if s > best[1]:
            best = (f.stem, s)
    return best if best[1] >= 0.9 else (None, best[1])


def save_lobby_portrait(img, role):
    c = lobby_portrait(img)
    if c is not None:
        cv2.imencode(".png", c)[1].tofile(str(_lobby_dir() / f"{role}.png"))


def recommended_role(session):
    import json
    from pathlib import Path
    try:
        d = json.loads((Path(__file__).resolve().parent / "role_rank.json").read_text("utf-8"))
        return d["sessions"][session]["ranking"][0]["role"]
    except Exception:
        return None


class AutoLoop:
    """frame_fn() -> (img, ts)；settle_cb() -> True 表示本局已记录（或放弃记录），可以点「下一步」。"""

    def __init__(self, ex, frame_fn, settle_cb=None, on_event=None):
        self.ex, self.frame_fn = ex, frame_fn
        self.settle_cb = settle_cb or (lambda: True)
        self.on_event = on_event or (lambda s: None)
        self.thread = None
        self.running = threading.Event()
        self.reset_counters()

    def reset_counters(self):
        self.games_done = 0
        self.state, self.state_since = None, time.time()
        self.match_clicked = 0.0
        self.ready_clicked = 0.0
        self.ready_done = False
        self.btn_read = (0.0, None)
        self.btn_seen = set()
        self.next_clicked, self.next_clicks = 0.0, 0
        self.stash_clicked, self.stash_clicks = 0.0, 0
        self.popup_clicked, self.popup_clicks = 0.0, 0
        self.recorded = False
        self.in_game = False
        self.settle_since = None
        self.settle_skipped = 0.0
        self.role_done = False
        self.status = "未运行"

    # ---------------- 控制 ----------------
    def start(self):
        if self.running.is_set():
            return
        self.reset_counters()
        self.running.set()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        self._say("自动循环已开始")

    def stop(self, why="手动停止"):
        if self.running.is_set():
            self.running.clear()
            self._say(f"自动循环已停止：{why}")
        self.status = f"已停止：{why}"

    def _say(self, s):
        self.status = s
        try:
            self.on_event(s)
        except Exception:
            pass

    # ---------------- 主循环 ----------------
    def _loop(self):
        while self.running.is_set():
            try:
                self.tick()
            except Exception as e:      # noqa: BLE001
                self.stop(f"出错 {e!r}")
                break
            time.sleep(0.5)

    def _click(self, target, why):
        cfg = self.ex.cfg
        if cfg.get("mode") not in ("auto", "dry"):
            self.stop("总开关不是「自动点」或「演练」")
            return False
        if self.ex.is_stopped():
            self.stop(f"紧急停止（{self.ex.stop_reason}）")
            return False
        p = Plan("loop", f"loop|{target}|{time.time():.1f}", why, [Step("click", target, note=why)], phase=None)
        r = self.ex.execute(p, confirmed=True)
        self._say(("✓ " if r.get("ok") else "✗ ") + f"{why}：{r.get('msg')}")
        return r.get("ok")

    def select_role(self, cfg):
        """按 cfg["role"] 选角色：打开选人弹窗 → 认出格子点它 → OCR 核对右侧名字 → 确定。返回 False 表示已停下循环。"""
        role = (cfg.get("role") or "").strip()
        if role in ("", "不换"):
            return True
        if role in ("推荐", "按推荐"):
            role = recommended_role(cfg.get("session", "大众"))
            if not role:
                self._say("没有角色推荐数据，不换角色")
                return True
        img, _ = self.frame_fn()
        now_role, s0 = current_lobby_role(img)
        if now_role == role:
            self._say(f"大厅头像已经是 {role}（匹配 {s0:.2f}），不用换")
            _set_loop_role(role)
            return True
        if self.ex.cfg.get("mode") == "dry":
            self._say(f"演练：不会真的打开选人弹窗，跳过选 {role}")
            return True
        # 点头像打开选人弹窗。实测好几次点了没打开（刚回大厅、动画还没完）：每次最多等 3 秒看弹窗出没出来，没出来再点，共 3 次
        xy, sc = None, "没抓到画面"
        for attempt in range(3):
            if not self._click("role_open", f"打开角色选择（要选 {role}）" + (f"，第 {attempt + 1} 次" if attempt else "")):
                return False
            t_end = time.time() + 3.0
            while time.time() < t_end:
                time.sleep(0.6)
                img, _ = self.frame_fn()
                xy, sc = find_role_cell(img, role) if img is not None else (None, "没抓到画面")
                if xy is not None:
                    break
                if popup_open(img):
                    # 弹窗开了但立绘还在淡入（12-06 选佩洛伊斯：截到的格子全是黑剪影，最高 0.53）：再等最多 3 秒认格子
                    t2 = time.time() + 3.0
                    while xy is None and time.time() < t2:
                        time.sleep(0.5)
                        img, _ = self.frame_fn()
                        xy, sc = find_role_cell(img, role) if img is not None else (None, "没抓到画面")
                    break
            if xy is not None or popup_open(img):
                break
        if xy is None:
            self.ex._snapshot(img, Plan("loop", "x", "选角色"), {}, tag="选角色失败")
            if popup_open(img):
                self._click("role_close", "关掉角色选择")
            # 不停循环：用现在的角色接着打（读屏会按局内头像自己认出我方角色）
            self._say(f"⚠ 选 {role} 没成功（{sc}），这局用现在的角色继续")
            return True
        actions.TARGETS["role_cell"] = xy
        if not self._click("role_cell", f"点 {role}（匹配度 {sc}）"):
            return False
        # 12-06：点完 0.9 秒截图，选中黄框常常还在旧角色上（点半露的格子游戏会先把列表滚过去）。
        # 等黄框落到目标格上（最多 3 秒），再 OCR 核对右侧名字，免得读到旧名字误判核对失败
        t_end = time.time() + 3.0
        while True:
            time.sleep(0.4)
            img, _ = self.frame_fn()
            if img is None or selected_role(img) == role or time.time() > t_end:
                break
        name = ""
        if self.ex.ocr_fn is not None and img is not None:
            try:
                name = self.ex.ocr_fn({"n": crop(img, ROLE_NAME_ROI)}).get("n", "")
            except Exception:       # noqa: BLE001
                name = ""
        norm = "".join(ch for ch in name if not ch.isspace())
        if norm and not (norm in role or role in norm or role[-1] == norm[-1:]):
            self._click("role_close", "关掉角色选择")
            self.stop(f"选角色核对失败：右侧名字读到「{name}」，不是 {role}")
            return False
        if not self._click("role_confirm", f"确定选 {role}"):
            return False
        t_end = time.time() + 5.0               # 弹窗关闭有动画，最多等 5 秒
        while True:
            time.sleep(0.5)
            img, _ = self.frame_fn()
            if img is None or not popup_open(img) or time.time() > t_end:
                break
        if img is not None and popup_open(img):
            self._click("role_close", "确定后弹窗还开着，关掉")
            time.sleep(1.0)
            img, _ = self.frame_fn()
        if img is not None and not popup_open(img):
            save_lobby_portrait(img, role)        # 记下这个角色在大厅的头像，下次一样就不用再开弹窗
        self._say(f"已选角色 {role}")
        _set_loop_role(role)
        return True

    def _match_button(self, img, now):
        """OCR 大厅右下「匹配」按钮的字（每 1.5 秒读一次）。没有 OCR 时返回 None（退回按时间重新匹配）。
        第一次见到的按钮字样存一张截图（实测截图/自动/<日期>/大厅_按钮_*.jpg），方便标定排队中的样子。"""
        if self.ex.ocr_fn is None or img is None:
            return None
        if now - self.btn_read[0] < 1.5 and self.btn_read[1] is not None:
            return self.btn_read[1]
        try:
            t = self.ex.ocr_fn({"m": crop(img, (1095, 670, 1215, 700))}).get("m", "")
        except Exception:       # noqa: BLE001
            return None
        t = re.sub(r"[>》<《\s]", "", t or "")
        self.btn_read = (now, t)
        if t not in self.btn_seen and len(self.btn_seen) < 12:
            self.btn_seen.add(t)
            try:
                from autosave import FRAME_DIR, _save, _safe
                _save(img, FRAME_DIR / time.strftime("%Y%m%d") / f"大厅_按钮_{_safe(t) or '空'}_{time.strftime('%H%M%S')}.jpg")
            except Exception:       # noqa: BLE001
                pass
        return t

    def tick(self):
        cfg = self.ex.cfg.get("loop") or {}
        if self.ex.is_stopped():
            self.stop(f"紧急停止（{self.ex.stop_reason}）")
            return
        img, _ = self.frame_fn()
        st = screen_state(img)
        now = time.time()
        if st != self.state:
            if st == "match_found":
                self.ready_done = False         # 每次「匹配成功」只点一次准备：再点一次可能是「取消准备」
            if st == "popup":
                self.popup_clicks = 0
            self.state, self.state_since = st, now
        dwell = now - self.state_since
        if st == "lobby":
            if self.in_game:          # 打完一局回到大厅
                self.in_game = False
            if self.games_done >= int(cfg.get("max_games", 10)):
                self.stop(f"已打满 {self.games_done} 局")
                return
            if dwell < 1.5:           # 刚回到大厅，等动画停
                return
            if not self.role_done:
                self.role_done = True
                if not self.select_role(cfg):
                    return
                self.state_since = time.time()      # 弹窗关掉后重新等大厅稳定
                return
            btn = self._match_button(img, now)
            if btn is not None:
                # 读右下按钮的字判断是不是空闲：「匹配」= 没在排队（包括别人没准备、匹配被取消退回来的情况），可以点；
                # 带计时 / 「匹配中」/「取消」= 正在排队，别点（点了会取消排队）
                idle = "匹配" in btn and not re.search(r"[0-9:：]|中|取消|等待", btn)
                if not idle:
                    self.status = f"排队中……（按钮显示「{btn}」，{int(now - self.match_clicked)} 秒）"
                    return
                if now - self.match_clicked < 4:
                    return
                sess = cfg.get("session", "大众")
                if self.match_clicked:
                    self._say("回到大厅且没在排队（可能匹配被取消）：重新匹配")
                if self._click(f"lobby_{sess}", f"选{sess}场") and self._click("lobby_match", "开始匹配"):
                    self.match_clicked = time.time()
                return
            if now - self.match_clicked > float(cfg.get("rematch_after", 180)):
                sess = cfg.get("session", "大众")
                if self._click(f"lobby_{sess}", f"选{sess}场") and self._click("lobby_match", "开始匹配"):
                    self.match_clicked = now
            else:
                self.status = f"匹配中……（{int(now - self.match_clicked)} 秒）"
        elif st == "match_found":
            if dwell > 0.8 and not self.ready_done:
                self.ready_done = True
                if self._click("match_ready", "匹配成功，点准备"):
                    self.ready_clicked = now
        elif st in ("round", "final"):
            if not self.in_game:
                self.in_game = True
                self.recorded, self.next_clicks, self.settle_since = False, 0, None
                self.stash_clicks = 0
                self.settle_skipped = 0.0
                self.match_clicked = 0.0
                self._say(f"第 {self.games_done + 1} 局开始")
        elif st == "settle":
            self.settle_since = self.settle_since or now
            skip_on = (self.ex.cfg.get("allow") or {}).get("continue", True)
            if skip_on and not self.settle_skipped:
                if dwell > 0.8:
                    self.settle_skipped = now       # 点中间藏品框：跳过逐个揭示，直接出盲盒价值
                    self._click("settle_skip", "结算：跳过藏品揭示动画")
                return
            if skip_on and now - self.settle_skipped < 2.0:     # 跳过后等最终数字出来再读（动画中途读数可能停顿，会被误当稳定值）
                return
            if not self.recorded:
                if self.settle_cb() or now - self.settle_since > float(cfg.get("settle_timeout", 75)):
                    self.recorded = True
                    self.games_done += 1
                    self._say(f"第 {self.games_done} 局结算已处理")
                return
            if dwell > 1.5 and now - self.next_clicked > 4 and self.next_clicks < 4:
                if self._click("settle_next", "结算，点下一步"):
                    self.next_clicked, self.next_clicks = now, self.next_clicks + 1
        elif st == "popup":
            # 「获得 xx 竞拍硬币」「出价过低」之类的弹窗：不用找「确认」，点弹窗外面就关
            if dwell > 0.8 and now - self.popup_clicked > 2.5 and self.popup_clicks < 6:
                if self._click("dismiss", "关弹窗（点弹窗外面）"):
                    self.popup_clicked, self.popup_clicks = now, self.popup_clicks + 1
        elif st == "stash":
            # 我们拍下了盲盒：游戏让选哪些藏品放进研究站仓库，不选的全部换成竞拍硬币。直接点「下一步」（全换硬币）
            if dwell > 1.0 and now - self.stash_clicked > 3 and self.stash_clicks < 4:
                if self._click("stash_next", "拍下的藏品不放研究站（全部换竞拍硬币），点下一步"):
                    self.stash_clicked, self.stash_clicks = now, self.stash_clicks + 1
        else:   # other / none
            limit = float(cfg.get("other_timeout_ingame", 90) if self.in_game else cfg.get("other_timeout", 25))
            if dwell > limit:
                shot = self.ex._snapshot(img, Plan("loop", "x", "未知画面"), {}, tag="未知画面")
                self.stop(f"{int(dwell)} 秒没认出画面（截图 {shot.name}），请看一下是什么界面")
