# -*- coding: utf-8 -*-
"""手柄后台验证：放手打一局大众场，游戏留在后台，脚本只用虚拟手柄操作，验证 gamepad_input.py 里各个键。

你要做的：把游戏开到拍卖大亨「选场」界面，运行 验证手柄后台.bat，之后别点游戏窗口（鼠标照常用、点别的窗口都行）。
脚本会依次：
  L  选场：十字键把选中移到「新贵」再移回「大众」（不进新贵）
  M  ☰ 开始匹配；匹配成功弹窗出现后按一次 A（验证「准备」）
  C  第一回合线索购买：十字键下 / 上 看选中卡片能不能换；然后按 A 买下当前选中的那张（大众场一条线索 1,000，花的是本局本金）；
     买完按 X（验证「继续」）
  F  最终拍卖：十字键右 / 左 看黄框能不能在三个加减按钮间移动；按 ☰ 看「最低出价」会不会填上。不按「确认出价」，这局不出价
  S  结算：按 X（验证「跳过」到底是跳过揭示动画还是整个弹窗），再按 A（下一步）
每一步前后连拍截图到 实测截图\\手柄验证\\<时间>\\，结果写 实测日志\\手柄验证_<时间>.txt / .json。
随时可以在黑窗口按 Ctrl+C 停；停了之后自己接着玩就行。
"""
from __future__ import annotations

import ctypes
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cv2  # noqa: E402

import gamepad_input as gi  # noqa: E402
from actions import bring_to_front, game_is_elevated, is_admin  # noqa: E402
from autoloop import screen_state  # noqa: E402
from capture import Grabber, find_game_hwnd  # noqa: E402

user32 = ctypes.windll.user32
STAMP = time.strftime("%Y%m%d_%H%M%S")
SHOTS = HERE.parent / "实测截图" / "手柄验证" / STAMP
LOG = HERE.parent / "实测日志" / f"手柄验证_{STAMP}"
grab = Grabber()
results = {}
_helper = {}


class _Tee:
    def __init__(self, stream, path):
        self.stream, self.f = stream, open(path, "a", encoding="utf-8")

    def write(self, s):
        self.stream.write(s)
        self.f.write(s)
        self.f.flush()
        self.stream.flush()

    def flush(self):
        self.stream.flush()
        self.f.flush()


def no_quickedit():
    try:
        k = ctypes.windll.kernel32
        h = k.GetStdHandle(-10)
        mode = ctypes.c_uint32()
        if k.GetConsoleMode(h, ctypes.byref(mode)):
            k.SetConsoleMode(h, (mode.value & ~0x0040) | 0x0080)
    except Exception:  # noqa: BLE001
        pass


def frame():
    img, ok = grab.grab()
    return img if ok else None


def save(img, name):
    if img is None:
        return
    SHOTS.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", img)[1].tofile(str(SHOTS / f"{time.strftime('%H%M%S')}_{name}.png"))


def burst(name, at=(0.3, 0.8, 1.5, 2.5)):
    """按完键连拍几张（单张容易截到旧画面）。返回最后一张。"""
    t0, img = time.time(), None
    for k, t in enumerate(at):
        time.sleep(max(0.0, t0 + t - time.time()))
        img = frame()
        save(img, f"{name}_{k + 1}")
    return img


def state():
    img = frame()
    return (screen_state(img) if img is not None else "none"), img


def wait_state(want, timeout, every=0.5, say_every=20):
    """等到 screen_state 属于 want。返回 (state, img) 或 (None, img)。"""
    t0 = last = time.time()
    while time.time() - t0 < timeout:
        st, img = state()
        if st in want:
            return st, img
        if time.time() - last > say_every:
            print(f"    ……等 {'/'.join(want)}（现在 {st}，{int(time.time() - t0)} 秒）")
            last = time.time()
        time.sleep(every)
    return None, frame()


def helper_to_front():
    """把焦点从游戏拿走：切到脚本自己的小窗口。"""
    if "root" not in _helper:
        import tkinter as tk
        r = tk.Tk()
        r.title("手柄后台验证")
        r.geometry("420x70+40+40")
        r.attributes("-topmost", True)
        tk.Label(r, text="手柄后台验证中：别点游戏窗口。这个小窗口别关").pack(expand=True)
        r.update()
        _helper["root"], _helper["hwnd"] = r, int(r.wm_frame(), 16)
    r = _helper["root"]
    r.update()
    bring_to_front(_helper["hwnd"])
    r.update()
    time.sleep(0.3)


def bg(hwnd):
    """游戏现在是不是在后台（这一步的结果才算「后台有效」）。"""
    try:
        _helper.get("root") and _helper["root"].update()
    except Exception:  # noqa: BLE001
        pass
    return user32.GetForegroundWindow() != hwnd


def record(key, ok, note, hwnd):
    results[key] = {"ok": ok, "note": note, "game_in_background": bg(hwnd), "time": time.strftime("%H:%M:%S")}
    print(f"  [{key}] {'通过' if ok else '没通过' if ok is False else '待看截图'}：{note}"
          f"{'' if results[key]['game_in_background'] else '（注意：当时游戏在前台）'}")


def nav_test(pad, hwnd, key, read, seq, name):
    """按 seq 里的方向键，记录每次焦点变化。"""
    img = frame()
    cur = read(img) if img is not None else None
    if cur is None:
        pad.nudge()
        cur = pad._wait_change(read, None, timeout=1.5)
    save(frame(), f"{key}_开始")
    trace = [cur]
    if cur is None:
        record(key, False, f"{name}：认不出当前选中项（没看到焦点框）", hwnd)
        return False
    moved = 0
    for btn in seq:
        pad.activate(hwnd)
        pad.tap(btn)
        new = pad._wait_change(read, cur)
        save(frame(), f"{key}_{btn}")
        trace.append(f"{btn}->{new}")
        if new is not None and new != cur:
            moved += 1
        cur = new if new is not None else cur
    ok = moved >= len(seq) - 1
    record(key, ok, f"{name}：{' '.join(map(str, trace))}（{moved}/{len(seq)} 次移动）", hwnd)
    return ok


def main():
    no_quickedit()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    sys.stdout = _Tee(sys.stdout, LOG.with_suffix(".txt"))
    print(f"手柄后台验证 {STAMP}")
    hwnd = find_game_hwnd()
    if not hwnd:
        print("没找到游戏窗口")
        return
    if game_is_elevated(hwnd) and not is_admin():
        print("游戏是管理员进程，本脚本不是：请用 验证手柄后台.bat 启动（会自动要管理员权限）")
        return
    pad = gi.GamepadInput(frame)
    ok, err = pad.available()
    if not ok:
        print(err)
        return
    print("虚拟手柄已插上。5 秒后开始，之后别点游戏窗口（鼠标照常用）。")
    for k in range(5, 0, -1):
        print(f"  {k}…")
        time.sleep(1)
    helper_to_front()
    print(f"游戏在后台：{bg(hwnd)}")

    # ---------------- L 选场
    st, img = wait_state(("lobby",), 60)
    if st != "lobby":
        print("60 秒内没看到选场界面，先停。请回到选场界面再运行。")
        return
    pad.activate(hwnd)
    ok1, why1 = pad.move_focus(gi.lobby_session, "新贵", gi.SESSION_ORDER, "LEFT", "RIGHT")
    save(frame(), "L_到新贵")
    pad.activate(hwnd)
    ok2, why2 = pad.move_focus(gi.lobby_session, "大众", gi.SESSION_ORDER, "LEFT", "RIGHT")
    save(frame(), "L_回大众")
    record("L 选场（十字键左右）", ok1 and ok2, why1 or why2 or "新贵→大众 都到了", hwnd)
    if not ok2:
        print("没能回到大众场，先停。")
        return

    # ---------------- M 匹配 + 准备
    pad.activate(hwnd)
    pad.tap("START")
    burst("M_按开始")
    print("  已按 ☰ 开始匹配，等匹配成功（最多 4 分钟）……")
    st, img = wait_state(("match_found", "round", "final"), 240)
    if st is None:
        record("M 匹配（☰）", None, "4 分钟没匹配成功：可能 ☰ 没开始匹配，看 M_按开始 截图", hwnd)
        return
    record("M 匹配（☰）", True, "进入了匹配成功 / 对局", hwnd)
    if st == "match_found":
        time.sleep(0.8)
        pad.activate(hwnd)
        pad.tap("A")
        burst("M_准备_按A")
        t0 = time.time()
        while time.time() - t0 < 4:
            st2, _ = state()
            if st2 != "match_found":
                break
            time.sleep(0.3)
        print("  （如果「匹配成功」弹窗还在、而且没显示已准备，请你手动点一下「准备」）")
        st3, _ = wait_state(("round", "final"), 90)
        record("M 准备（A）", None if st3 else False,
               f"按 A 后 {time.time() - t0:.1f} 秒内弹窗{'消失' if st2 != 'match_found' else '还在'}；"
               f"{'进了对局' if st3 else '90 秒没进对局'}。是否「已准备」看 M_准备_按A 截图", hwnd)
        if not st3:
            return

    # ---------------- C 第一回合线索
    print("  等第一回合线索卡出现……")
    t0 = time.time()
    while time.time() - t0 < 60:
        img = frame()
        if img is not None and screen_state(img) == "round" and gi.clue_focus(img) is not None:
            break
        if img is not None and screen_state(img) == "round" and time.time() - t0 > 8:
            pad.activate(hwnd)
            pad.nudge()
        time.sleep(0.5)
    nav_test(pad, hwnd, "C1 线索卡换选中（十字键上下）", gi.clue_focus, ("DOWN", "DOWN", "UP", "UP"), "线索卡")
    st, img = state()
    cur = gi.clue_focus(img) if img is not None else None
    if st == "round" and cur is not None:
        pad.activate(hwnd)
        pad.tap("A")
        after = burst(f"C2_买第{cur + 1}张_按A")
        record("C2 买线索（A）", None, f"对第 {cur + 1} 张按了 A，看 C2 截图是否打勾 / 本局投入变成 1,000", hwnd)
        time.sleep(1.0)
        pad.activate(hwnd)
        pad.tap("X")
        img = burst("C3_继续_按X", at=(0.3, 0.8, 1.5, 2.5, 4.0))
        st2 = screen_state(img) if img is not None else "none"
        print("  （如果按 X 后弹出了「提前竞拍」确认框，请你手动点取消）")
        record("C3 继续（X）", None, f"按 X 后 4 秒画面是 {st2}，看 C3 截图（应进入线索公示 / 不应弹提前竞拍）", hwnd)
    else:
        record("C2 买线索（A）", False, f"没在线索购买界面认出选中卡（{st}）", hwnd)

    # ---------------- F 最终拍卖
    print("  等最终拍卖（中间几回合不操作，让倒计时自己走）……")
    st, img = wait_state(("final", "settle"), 420, say_every=30)
    if st == "final":
        time.sleep(1.0)
        nav_test(pad, hwnd, "F1 出价按钮换选中（十字键左右）", gi.final_focus, ("RIGHT", "RIGHT", "LEFT", "LEFT"), "出价按钮")
        pad.activate(hwnd)
        pad.tap("START")
        burst("F2_最低出价_按开始")
        record("F2 最低出价（☰）", None, "看 F2 截图「我的出价」是否填成最低价（没按确认，这局不出价）", hwnd)
    else:
        record("F1 出价按钮换选中（十字键左右）", False, f"7 分钟没等到最终拍卖（{st}）", hwnd)

    # ---------------- S 结算
    st, img = wait_state(("settle",), 240, say_every=30)
    if st == "settle":
        time.sleep(0.8)
        save(frame(), "S_结算开始")
        pad.activate(hwnd)
        pad.tap("X")
        img = burst("S1_跳过_按X", at=(0.3, 0.8, 1.5, 3.0))
        st1 = screen_state(img) if img is not None else "none"
        record("S1 结算跳过（X）", None, f"按 X 后 3 秒画面是 {st1}（settle=还在结算弹窗，多半是跳过揭示；lobby/other=整个弹窗跳过了）", hwnd)
        if st1 == "settle":
            time.sleep(2.0)
            pad.activate(hwnd)
            pad.tap("A")
            img = burst("S2_下一步_按A", at=(0.3, 0.8, 1.5, 3.0))
            st2 = screen_state(img) if img is not None else "none"
            record("S2 结算下一步（A）", st2 != "settle", f"按 A 后 3 秒画面是 {st2}", hwnd)
            if st2 == "stash":
                pad.activate(hwnd)
                pad.tap("A")
                img = burst("S3_研究站下一步_按A")
                record("S3 研究站下一步（A）", screen_state(img) != "stash", "看 S3 截图", hwnd)
    else:
        record("S1 结算跳过（X）", False, f"没等到结算（{st}）", hwnd)

    st, _ = wait_state(("lobby",), 60)
    print(f"结束，现在画面 {st}。")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已按 Ctrl+C 停止")
    finally:
        try:
            gi.GamepadInput(frame).deactivate(find_game_hwnd())
        except Exception:  # noqa: BLE001
            pass
        LOG.with_suffix(".json").write_text(json.dumps(results, ensure_ascii=False, indent=1), "utf-8")
        print("\n结果：")
        for k, v in results.items():
            print(f"  {k}: {'通过' if v['ok'] else '没通过' if v['ok'] is False else '待看截图'} - {v['note']}")
        print(f"\n截图在 {SHOTS}")
        print(f"日志在 {LOG.with_suffix('.txt')}")
        input("按回车关闭")
