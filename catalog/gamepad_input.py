# -*- coding: utf-8 -*-
"""手柄后台输入：游戏留在后台、不动你的鼠标，用虚拟 Xbox 手柄操作。

原理（12-06 实测）：游戏的鼠标键走 Raw Input，后台消息点击全部无效；但先给游戏窗口发一条
WM_ACTIVATE(WA_ACTIVE)「假激活」，再用 ViGEmBus 虚拟手柄按键，游戏在后台也认，光标不动（6/6）。
需要：pip 包 vgamepad + ViGEmBus 驱动（测试虚拟手柄.bat 已装好），助手以管理员身份运行（游戏是管理员进程）。

按钮 → 手柄键（来自 实测截图\\手柄提示\\20261206_000752 的按键提示）：
  大厅：十字键左右切场次，☰(Start) 匹配
  回合：选中的线索卡有黄绿描边，十字键上下换卡（待验证），A 购买 / 竞价；X 继续
  最终：三个加减按钮选中的有黄框，十字键左右换（待验证），A 按下；☰ 最低出价；X 确认出价
  结算：A 下一步，X 跳过
没有对应键或还没验证的按钮（匹配成功「准备」、研究站「下一步」、选角色、提前竞拍）默认退回鼠标点击。
"""
from __future__ import annotations

import ctypes
import time

import cv2
import numpy as np

from layout import crop, fit_169

try:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
except (AttributeError, OSError):       # 非 Windows（容器里自检识别函数用）
    user32 = None

WM_ACTIVATE, WA_INACTIVE, WA_ACTIVE = 0x0006, 0, 1
SMTO_ABORTIFHUNG = 0x0002

SESSIONS = {"大众": (195, 460), "新贵": (505, 775), "富豪": (815, 1090)}
SESSION_ORDER = ("大众", "新贵", "富豪")
FINAL_BTNS = ("final_minus", "final_plus", "final_plus_big")
FINAL_CX = (848, 990, 1132)

# 目标 → 手柄动作。tap=单按；clue/final/lobby=先按焦点框把选中项移到目标再按（lobby 只移不按）；hold=长按
PAD_MAP = {
    "continue": ("tap", "X"),
    "final_min": ("tap", "START"),
    "final_confirm": ("tap", "X"),
    "lobby_match": ("tap", "START"),
    "settle_next": ("tap", "A"),
    "settle_skip": ("tap", "X"),
    "match_ready": ("tap", "A"),
    "stash_next": ("tap", "A"),
    "preempt": ("hold", "X", 1.0),
    **{f"card_btn_{i}": ("clue", i) for i in range(3)},
    **{b: ("final", j) for j, b in enumerate(FINAL_BTNS)},
    **{f"lobby_{s}": ("lobby", s) for s in SESSION_ORDER},
}
# 只是猜的（没在按键提示里见过，或者见过但不确定效果）：默认用鼠标，配置 pad.guessed = "try" 才用手柄试
GUESSED = {"match_ready", "stash_next", "preempt", "settle_skip"}


# ---------------------------------------------------------------- 识别（纯函数，可离线用截图自检）
def _frac(img, box, lo, hi):
    c = crop(img, box)
    if c.size == 0:
        return 0.0
    m = cv2.inRange(cv2.cvtColor(c, cv2.COLOR_BGR2HSV), np.array(lo), np.array(hi))
    return float(m.mean() / 255)


def clue_focus(img):
    """右侧哪张线索卡被手柄选中（0..2 / None）。选中卡左右两条边是黄绿描边（实测边条里占 25%，没选中的 0%）。"""
    hits = []
    for i in range(3):
        top = 165 + 145 * i
        r = _frac(img, (1198, top - 6, 1214, top + 130), (18, 110, 140), (85, 255, 255))
        l = _frac(img, (762, top - 6, 776, top + 130), (18, 110, 140), (85, 255, 255))
        if r > 0.12 and l > 0.12:
            hits.append(i)
    return hits[0] if len(hits) == 1 else None


def final_focus(img):
    """最终拍卖三个按钮（−/+小/+大）哪个有黄框（0..2 / None）。实测左右边条里黄色占 37~40%，没选中的 0%。"""
    hits = []
    for j, cx in enumerate(FINAL_CX):
        l = _frac(img, (cx - 72, 505, cx - 62, 570), (18, 110, 140), (45, 255, 255))
        r = _frac(img, (cx + 62, 505, cx + 72, 570), (18, 110, 140), (45, 255, 255))
        if l > 0.15 and r > 0.15:
            hits.append(j)
    return hits[0] if len(hits) == 1 else None


def lobby_session(img):
    """选场界面哪个场次被选中。描边在黄（H≈26）和黄绿（H≈37）之间闪，两种都算（phase.lobby_session 只认黄绿会漏判）。"""
    x0, y0, w, h = fit_169(img.shape[1], img.shape[0])
    base = cv2.resize(img[y0:y0 + h, x0:x0 + w], (1280, 720))
    m = cv2.inRange(cv2.cvtColor(base, cv2.COLOR_BGR2HSV), (18, 120, 150), (45, 255, 255))
    cnt = {s: int(m[190:600, a - 8:b + 8].sum() // 255) for s, (a, b) in SESSIONS.items()}
    best = max(cnt, key=cnt.get)
    rest = max(v for k, v in cnt.items() if k != best)
    return best if cnt[best] > 3000 and cnt[best] > 3 * max(rest, 1) else None


# ---------------------------------------------------------------- 手柄
class Pad:
    """懒加载一个虚拟 Xbox 360 手柄（插上后整个进程一直用这一个）。"""
    _pad = None
    _vg = None
    error = None

    @classmethod
    def get(cls):
        if cls._pad is None and cls.error is None:
            try:
                import vgamepad as vg
                cls._vg, cls._pad = vg, vg.VX360Gamepad()
                time.sleep(0.5)             # 刚插上的手柄，系统要一点时间枚举
            except Exception as e:          # noqa: BLE001  没装 vgamepad / 没装 ViGEmBus 驱动
                cls.error = f"虚拟手柄不可用：{e!r}（先运行一次 测试虚拟手柄.bat 安装）"
        return cls._pad

    @classmethod
    def button(cls, name):
        B = cls._vg.XUSB_BUTTON
        return {"A": B.XUSB_GAMEPAD_A, "B": B.XUSB_GAMEPAD_B, "X": B.XUSB_GAMEPAD_X, "Y": B.XUSB_GAMEPAD_Y,
                "START": B.XUSB_GAMEPAD_START, "BACK": B.XUSB_GAMEPAD_BACK,
                "LB": B.XUSB_GAMEPAD_LEFT_SHOULDER, "RB": B.XUSB_GAMEPAD_RIGHT_SHOULDER,
                "UP": B.XUSB_GAMEPAD_DPAD_UP, "DOWN": B.XUSB_GAMEPAD_DPAD_DOWN,
                "LEFT": B.XUSB_GAMEPAD_DPAD_LEFT, "RIGHT": B.XUSB_GAMEPAD_DPAD_RIGHT}[name]


class GamepadInput:
    """frame_fn() -> 最新一帧 BGR 客户区图（要比调用时刻新）。log(str) 可选。"""

    def __init__(self, frame_fn, log=None, hold_ms=100, gap_ms=350, react_s=1.6):
        self.frame_fn = frame_fn
        self.log = log or (lambda s: None)
        self.hold = hold_ms / 1000
        self.gap = gap_ms / 1000
        self.react = react_s          # 按完等画面变化最多多久（实测 0.6~0.7 s，切焦点后第一下可到 1.5 s）
        self.presses = 0

    # -------- 底层
    def available(self):
        return (Pad.get() is not None), Pad.error

    def activate(self, hwnd):
        """假激活：游戏以为自己在前台，才会读手柄；不切前台、不动鼠标。"""
        r = ctypes.c_size_t()
        user32.SendMessageTimeoutW(hwnd, WM_ACTIVATE, WA_ACTIVE, 0, SMTO_ABORTIFHUNG, 500, ctypes.byref(r))
        time.sleep(0.15)

    def deactivate(self, hwnd):
        """做完一组动作：游戏其实不在前台的话，告诉它「你失去激活了」，回到真实状态；顺手解除可能的鼠标限制。"""
        try:
            if user32.GetForegroundWindow() != hwnd:
                r = ctypes.c_size_t()
                user32.SendMessageTimeoutW(hwnd, WM_ACTIVATE, WA_INACTIVE, 0, SMTO_ABORTIFHUNG, 500, ctypes.byref(r))
                if cursor_clipped():
                    user32.ClipCursor(None)
        except Exception:       # noqa: BLE001
            pass

    def tap(self, name, hold=None):
        pad, b = Pad.get(), Pad.button(name)
        pad.press_button(button=b)
        pad.update()
        time.sleep(self.hold if hold is None else hold)
        pad.release_button(button=b)
        pad.update()
        self.presses += 1

    def hold_btn(self, name, secs):
        self.tap(name, hold=secs)

    def nudge(self):
        """右摇杆轻推一下：让游戏切到手柄模式（显示手柄按键、出现焦点框），不会改选中项或出价。"""
        pad = Pad.get()
        pad.right_joystick_float(x_value_float=0.6, y_value_float=0.0)
        pad.update()
        time.sleep(0.15)
        pad.right_joystick_float(x_value_float=0.0, y_value_float=0.0)
        pad.update()

    def _fresh(self):
        return self.frame_fn()

    def _wait_change(self, read, before, timeout=None):
        """按完键后轮询：read(帧) 变得和 before 不一样就返回新值；超时返回最后一次读到的。"""
        t_end = time.time() + (timeout or self.react)
        v = before
        while time.time() < t_end:
            time.sleep(0.12)
            img = self._fresh()
            if img is None:
                continue
            v = read(img)
            if v != before and v is not None:
                return v
        return v

    def move_focus(self, read, want, order, prev_btn, next_btn, max_steps=4):
        """按焦点框把选中项移到 want。order：选中项的先后顺序（比较位置用）。返回 (ok, 说明)。"""
        img = self._fresh()
        cur = read(img) if img is not None else None
        if cur is None:                      # 可能还在键鼠模式、没有焦点框：轻推右摇杆再看
            self.nudge()
            cur = self._wait_change(read, None, timeout=1.2)
        if cur is None:
            return False, "认不出当前选中的是哪个（没看到焦点框）"
        for _ in range(max_steps):
            if cur == want:
                return True, ""
            btn = next_btn if order.index(want) > order.index(cur) else prev_btn
            self.tap(btn)
            new = self._wait_change(read, cur)
            if new == cur or new is None:
                return False, f"按了{btn}，选中项没变（还是 {cur}）"
            cur = new
        return (cur == want), ("" if cur == want else f"按了 {max_steps} 次还没移到 {want}（现在 {cur}）")

    # -------- 高层：一个点击目标 = 一组手柄操作
    def run_target(self, target):
        spec = PAD_MAP.get(target)
        if spec is None:
            return False, f"「{target}」没有对应的手柄键"
        kind = spec[0]
        if kind == "tap":
            self.tap(spec[1])
            time.sleep(self.gap)
            return True, ""
        if kind == "hold":
            self.hold_btn(spec[1], spec[2])
            time.sleep(self.gap)
            return True, ""
        if kind == "clue":
            ok, why = self.move_focus(clue_focus, spec[1], (0, 1, 2), "UP", "DOWN")
            if not ok:
                return False, f"线索卡：{why}"
            self.tap("A")
            time.sleep(self.gap)
            return True, ""
        if kind == "final":
            ok, why = self.move_focus(final_focus, spec[1], (0, 1, 2), "LEFT", "RIGHT")
            if not ok:
                return False, f"出价按钮：{why}"
            self.tap("A")
            time.sleep(self.gap)
            return True, ""
        if kind == "lobby":
            ok, why = self.move_focus(lobby_session, spec[1], SESSION_ORDER, "LEFT", "RIGHT")
            return ok, ("" if ok else f"选场：{why}")
        return False, f"不认识的手柄动作 {spec}"


def cursor_clipped():
    """鼠标是不是被限制在某个矩形里（游戏假激活后会不会锁鼠标，用来自检）。"""
    class RECT(ctypes.Structure):
        _fields_ = [("l", ctypes.c_long), ("t", ctypes.c_long), ("r", ctypes.c_long), ("b", ctypes.c_long)]
    rc, full = RECT(), (user32.GetSystemMetrics(76), user32.GetSystemMetrics(77),
                        user32.GetSystemMetrics(78), user32.GetSystemMetrics(79))
    user32.GetClipCursor(ctypes.byref(rc))
    return (rc.r - rc.l, rc.b - rc.t) != (full[2], full[3])


def pad_ok_for(target, cfg):
    """这个目标在当前配置下用手柄还是用鼠标。"""
    if target not in PAD_MAP:
        return False
    if target in GUESSED and (cfg.get("pad") or {}).get("guessed", "mouse") != "try":
        return False
    return True
