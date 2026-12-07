# -*- coding: utf-8 -*-
"""后台点击探针（独立脚本，不改动助手的任何代码和配置）。

在「选场」界面上，交替点「大众」「新贵」两张场次卡片，用现有的 phase.lobby_session 判断哪张被选中，
从而知道每种点法在绝区零里有没有生效。选场卡片只是切换选中框，不会开始匹配、不花钱。

用例：
  基线  前台 + 真实鼠标（SendInput，和现在的自动点击一样）：确认检测本身没问题
  T0    游戏不在前台，只发鼠标消息（坐标放在消息里），不发 WM_ACTIVATE，不动光标      预期：不生效
  T1    游戏在前台，只发鼠标消息（坐标放在消息里），不动光标                          看：游戏认不认消息里的坐标
  T2    游戏不在前台，先 WM_ACTIVATE 再发鼠标消息，不动光标                           看：方案 A（主鼠标完全不动）
  T3    游戏不在前台，WM_ACTIVATE + 光标瞬移到按钮 + 鼠标消息 + 光标还原              看：方案 B（一条龙的做法）
  T4    游戏在前台，光标瞬移 + 慢速鼠标消息（不用 SendInput）                         看：游戏到底收不收投递的按键消息
  T5    游戏不在前台，WM_ACTIVATE + 光标瞬移 + 慢速消息                               看：T3 是不是只是太快
  T6    游戏不在前台，WM_ACTIVATEAPP + WM_ACTIVATE + WM_SETFOCUS + 光标瞬移 + 慢速消息
每个用例做 2 次。结果写到 实测日志\\后台点击测试_<时间>.json，前后画面存到 实测截图\\后台点击测试\\<时间>\\。
"""
from __future__ import annotations

import ctypes
import json
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cv2  # noqa: E402

from actions import (bring_to_front, client_rect, cursor_pos, game_is_elevated, is_admin,  # noqa: E402
                     to_screen, _send_mouse, MOUSEEVENTF_MOVE, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, TARGETS)
from capture import Grabber, find_game_hwnd  # noqa: E402
from layout import fit_169  # noqa: E402
from phase import SESSIONS, detect  # noqa: E402

from ctypes import wintypes  # noqa: E402

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32
user32.GetForegroundWindow.restype = wintypes.HWND
user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.SendMessageTimeoutW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
                                       wintypes.UINT, wintypes.UINT, ctypes.POINTER(ctypes.c_size_t)]
kernel32.GetConsoleWindow.restype = wintypes.HWND

WM_ACTIVATE, WA_ACTIVE = 0x0006, 1
WM_MOUSEMOVE, WM_LBUTTONDOWN, WM_LBUTTONUP, MK_LBUTTON = 0x0200, 0x0201, 0x0202, 0x0001

ROOT = HERE.parent
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
SHOTS = ROOT / "实测截图" / "后台点击测试" / STAMP
LOG = ROOT / "实测日志" / f"后台点击测试_{STAMP}.json"
TARGET = {"大众": "lobby_大众", "新贵": "lobby_新贵"}

grab = Grabber()
results = []


def frame():
    img, ok = grab.grab()
    return img if ok else None


def lobby_session(img):
    """被选中的场次卡片有描边，颜色在黄（H≈26）和黄绿（H≈37）之间来回闪，phase.lobby_session 只认黄绿，会漏判。
    这里把两种颜色都算上：选中的卡片描边像素约 7000，没选中的约 1000。"""
    x0, y0, w, h = fit_169(img.shape[1], img.shape[0])
    base = cv2.resize(img[y0:y0 + h, x0:x0 + w], (1280, 720))
    m = cv2.inRange(cv2.cvtColor(base, cv2.COLOR_BGR2HSV), (18, 120, 150), (45, 255, 255))
    cnt = {s: int(m[190:600, a - 8:b + 8].sum() // 255) for s, (a, b) in SESSIONS.items()}
    best = max(cnt, key=cnt.get)
    rest = max(v for k, v in cnt.items() if k != best)
    return best if cnt[best] > 3000 and cnt[best] > 3 * max(rest, 1) else None


def selected(wait=1.5):
    """等动画走完，返回当前被选中的场次（大众/新贵/富豪/None）和那一帧。"""
    time.sleep(wait)
    img = frame()
    if img is None:
        return None, None
    return lobby_session(img), img


def lparam(x, y):
    return (y & 0xFFFF) << 16 | (x & 0xFFFF)


def client_xy(hwnd, key):
    sx, sy = to_screen(hwnd, *TARGETS[key])
    l, t, _, _ = client_rect(hwnd)
    return sx, sy, sx - l, sy - t


def activate(hwnd):
    r = ctypes.c_size_t()
    user32.SendMessageTimeoutW(hwnd, WM_ACTIVATE, WA_ACTIVE, 0, 0x0002, 500, ctypes.byref(r))   # SMTO_ABORTIFHUNG


def post_click(hwnd, cx, cy):
    lp = lparam(cx, cy)
    user32.PostMessageW(hwnd, WM_MOUSEMOVE, 0, lp)
    time.sleep(0.03)
    user32.PostMessageW(hwnd, WM_LBUTTONDOWN, MK_LBUTTON, lp)
    time.sleep(0.06)
    user32.PostMessageW(hwnd, WM_LBUTTONUP, 0, lp)


_helper = {}


def console_to_front():
    """把焦点从游戏拿走：切到本脚本自己开的一个小窗口（Windows Terminal 下控制台窗口句柄切不了前台，所以不用它）。"""
    if "root" not in _helper:
        import tkinter as tk
        r = tk.Tk()
        r.title("后台点击测试")
        r.geometry("380x70+40+40")
        r.attributes("-topmost", True)
        tk.Label(r, text="测试中：这个小窗口用来把焦点从游戏上拿走，别关").pack(expand=True)
        r.update()
        _helper["root"] = r
        _helper["hwnd"] = int(r.wm_frame(), 16)
    r = _helper["root"]
    r.deiconify()
    r.update()
    bring_to_front(_helper["hwnd"])
    r.update()
    time.sleep(0.3)
    hwnd = find_game_hwnd()
    if hwnd and user32.GetForegroundWindow() == hwnd:
        print("  （注意：没能把焦点从游戏上拿走，下面这组的「游戏在后台」条件不成立）")


def park_cursor(hwnd):
    """把光标停到选场界面顶部正中的空白处（1280×720 基准 (640, 80)，没有按钮、离两张卡片都远），
    这样「不动光标」的用例不会因为真实光标恰好在卡片上而被误判成功。"""
    user32.SetCursorPos(*to_screen(hwnd, 640, 80))
    time.sleep(0.1)
    return cursor_pos()


def run_case(hwnd, name, how):
    """读当前选中的场次，点另一张；点完最多等 4 秒看选中框有没有换过去（第 2 轮发现：切前台后的第一下要 1.5 秒以上才生效）。"""
    before, img0 = selected(0.3)
    if before not in ("大众", "新贵"):
        before, img0 = selected(1.0)
    want = other(before)
    sx, sy, cx, cy = client_xy(hwnd, TARGET[want])
    fg_game = user32.GetForegroundWindow() == hwnd
    cur0 = cursor_pos()
    t0 = time.perf_counter()
    extra = how(hwnd, sx, sy, cx, cy) or {}
    dt = (time.perf_counter() - t0) * 1000
    cur1 = cursor_pos()
    t1 = time.perf_counter()
    after, img1 = None, None
    while time.perf_counter() - t1 < 4.0:
        after, img1 = selected(0.3)
        if after == want:
            break
    lag = (time.perf_counter() - t1) * 1000
    ok = after == want
    rec = {"case": name, "want": want, "before": before, "after": after, "ok": ok,
           "game_foreground": fg_game, "cursor_before": cur0, "cursor_after": cur1,
           "cursor_unchanged": cur0 == cur1, "ms": round(dt), "effect_ms": round(lag) if ok else None, **extra}
    results.append(rec)
    tag = f"{len(results):02d}_{name}_{'成功' if ok else '无效'}"
    if img0 is not None:
        cv2.imencode(".png", img0)[1].tofile(str(SHOTS / f"{tag}_前.png"))
    if img1 is not None:
        cv2.imencode(".png", img1)[1].tofile(str(SHOTS / f"{tag}_后.png"))
    mark = f"✔ 生效（点完约 {lag / 1000:.1f} 秒后看到）" if ok else "✘ 4 秒内没反应"
    print(f"  {name:4s} 点「{want}」: {mark}   （点前选中 {before}，最后 {after}；游戏在前台={fg_game}；光标没动={cur0 == cur1}）")
    return after


# ---------------- 各种点法 ----------------
def how_sendinput(hwnd, sx, sy, cx, cy):
    if user32.GetForegroundWindow() != hwnd:
        bring_to_front(hwnd)
        time.sleep(0.6)          # 刚切到前台的游戏反应慢，等一下再点
    user32.SetCursorPos(sx, sy)
    _send_mouse(MOUSEEVENTF_MOVE)
    time.sleep(0.05)
    _send_mouse(MOUSEEVENTF_LEFTDOWN)
    time.sleep(0.07)
    _send_mouse(MOUSEEVENTF_LEFTUP)


def how_t0(hwnd, sx, sy, cx, cy):
    post_click(hwnd, cx, cy)


def how_t1(hwnd, sx, sy, cx, cy):
    post_click(hwnd, cx, cy)


def how_t2(hwnd, sx, sy, cx, cy):
    activate(hwnd)
    time.sleep(0.01)
    post_click(hwnd, cx, cy)


def how_t3(hwnd, sx, sy, cx, cy):
    home = cursor_pos()
    activate(hwnd)
    t = time.perf_counter()
    user32.SetCursorPos(sx, sy)
    time.sleep(0.03)
    post_click(hwnd, cx, cy)
    time.sleep(0.05)
    user32.SetCursorPos(*home)
    return {"cursor_borrowed_ms": round((time.perf_counter() - t) * 1000)}


def post_click_slow(hwnd, cx, cy):
    """慢速版：光标/悬停先停 250 ms 再按，按住 120 ms，松开后再等 250 ms（游戏在后台时帧率可能降低）。"""
    lp = lparam(cx, cy)
    user32.PostMessageW(hwnd, WM_MOUSEMOVE, 0, lp)
    time.sleep(0.25)
    user32.PostMessageW(hwnd, WM_LBUTTONDOWN, MK_LBUTTON, lp)
    time.sleep(0.12)
    user32.PostMessageW(hwnd, WM_LBUTTONUP, 0, lp)
    time.sleep(0.25)


def how_t4(hwnd, sx, sy, cx, cy):
    """前台 + 光标瞬移 + 消息（不用 SendInput）。"""
    home = cursor_pos()
    t = time.perf_counter()
    user32.SetCursorPos(sx, sy)
    post_click_slow(hwnd, cx, cy)
    user32.SetCursorPos(*home)
    return {"cursor_borrowed_ms": round((time.perf_counter() - t) * 1000)}


def how_t5(hwnd, sx, sy, cx, cy):
    """后台 + WM_ACTIVATE + 光标瞬移 + 慢速消息。"""
    home = cursor_pos()
    activate(hwnd)
    t = time.perf_counter()
    user32.SetCursorPos(sx, sy)
    post_click_slow(hwnd, cx, cy)
    user32.SetCursorPos(*home)
    return {"cursor_borrowed_ms": round((time.perf_counter() - t) * 1000)}


def how_t6(hwnd, sx, sy, cx, cy):
    """后台 + 全套「假激活」（WM_ACTIVATEAPP + WM_ACTIVATE + WM_SETFOCUS）+ 光标瞬移 + 慢速消息。"""
    home = cursor_pos()
    r = ctypes.c_size_t()
    for msg, wp in ((0x001C, 1), (WM_ACTIVATE, WA_ACTIVE), (0x0007, 0)):    # WM_ACTIVATEAPP / WM_ACTIVATE / WM_SETFOCUS
        user32.SendMessageTimeoutW(hwnd, msg, wp, 0, 0x0002, 500, ctypes.byref(r))
    time.sleep(0.1)
    t = time.perf_counter()
    user32.SetCursorPos(sx, sy)
    post_click_slow(hwnd, cx, cy)
    user32.SetCursorPos(*home)
    return {"cursor_borrowed_ms": round((time.perf_counter() - t) * 1000)}


def other(s):
    return "新贵" if s == "大众" else "大众"


def main():
    print("后台点击探针：会在「选场」界面交替点「大众」「新贵」卡片（只换选中框，不会开始匹配）。\n")
    hwnd = find_game_hwnd()
    if not hwnd:
        print("没找到「绝区零」窗口。请先打开游戏。")
        return 2
    elev = game_is_elevated(hwnd)
    if elev and not is_admin():
        print("游戏是管理员身份运行，本脚本不是：系统会拦掉所有模拟点击。请用 测试后台点击.bat 启动（会请求管理员权限）。")
        return 2
    s0, img = selected(0)
    if img is None:
        print("抓不到游戏画面（窗口最小化了？）。请把游戏窗口还原，不要最小化。")
        return 2
    ph = detect(img)[0]
    if ph != "lobby" or s0 is None:
        print(f"现在不在选场界面（识别为 {ph}，选中场次 {s0}）。请在游戏里打开拍卖大亨的选场界面再运行。")
        return 2
    SHOTS.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    print(f"当前选中：{s0}。游戏窗口 {client_rect(hwnd)}，管理员={is_admin()}。")
    print("\n5 秒后开始，测试约 90 秒，期间请不要碰鼠标和键盘（中途要停：关掉这个黑窗口）。")
    for i in range(5, 0, -1):
        print(f"  {i}…", flush=True)
        time.sleep(1)

    print("基线（前台 + 真实鼠标，和现在的自动点击一样）")
    for _ in range(2):
        run_case(hwnd, "基线", how_sendinput)
    if not any(r["ok"] for r in results):
        print("\n基线都没生效：检测或坐标有问题，后面的测试没有意义，先停下。")
        return finish()

    print("T0（游戏在后台，只发消息，不发 WM_ACTIVATE，不动光标）")
    console_to_front(); park_cursor(hwnd)
    for _ in range(2):
        run_case(hwnd, "T0", how_t0)

    print("T1（游戏在前台，只发消息，不动光标）")
    bring_to_front(hwnd); time.sleep(0.6); park_cursor(hwnd)
    for _ in range(2):
        run_case(hwnd, "T1", how_t1)

    print("T2（游戏在后台，WM_ACTIVATE + 消息，不动光标）")
    console_to_front(); park_cursor(hwnd)
    for _ in range(2):
        run_case(hwnd, "T2", how_t2)

    print("T3（游戏在后台，WM_ACTIVATE + 光标瞬移 + 消息 + 光标还原）")
    console_to_front(); park_cursor(hwnd)
    for _ in range(2):
        run_case(hwnd, "T3", how_t3)

    print("T4（游戏在前台，光标瞬移 + 慢速消息，不用 SendInput）")
    bring_to_front(hwnd); time.sleep(0.6); park_cursor(hwnd)
    for _ in range(2):
        run_case(hwnd, "T4", how_t4)

    print("T5（游戏在后台，WM_ACTIVATE + 光标瞬移 + 慢速消息）")
    console_to_front(); park_cursor(hwnd)
    for _ in range(2):
        run_case(hwnd, "T5", how_t5)

    print("T6（游戏在后台，全套假激活 + 光标瞬移 + 慢速消息）")
    console_to_front(); park_cursor(hwnd)
    for _ in range(2):
        run_case(hwnd, "T6", how_t6)

    return finish()


def finish():
    LOG.write_text(json.dumps({"time": STAMP, "admin": is_admin(), "results": results}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print("\n汇总：")
    for name in ("基线", "T0", "T1", "T2", "T3", "T4", "T5", "T6"):
        rs = [r for r in results if r["case"] == name]
        if rs:
            print(f"  {name:4s} {sum(r['ok'] for r in rs)}/{len(rs)} 次生效")
    print(f"\n日志：{LOG}\n截图：{SHOTS}")
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except KeyboardInterrupt:
        code = finish()
    input("\n按回车关闭窗口。")
    sys.exit(code)
