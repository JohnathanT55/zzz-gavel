# -*- coding: utf-8 -*-
"""手柄按键提示截图（独立脚本，不改动助手的任何代码和配置）。

你照常用鼠标打一局拍卖大亨，这个脚本在旁边看：
  * 每进入一个新阶段（选场 / 回合 / 最终拍卖 / 结算 / 其它弹窗），以及同一阶段里画面明显变了、或停留超过 8 秒时，
    先存一张「键鼠模式」的画面，再给游戏发假激活 + 轻拨一下虚拟手柄右摇杆，让界面显示手柄按键图标，之后 0.15/0.4/0.8/1.3 秒各存一张。
  * 右摇杆不按任何按钮；你一动鼠标，游戏会自己切回键鼠模式，不影响你继续点。
  * 每个阶段最多截 20 组，全程最多 25 分钟，关掉黑窗口即停止。
截图：实测截图\\手柄提示\\<时间>\\<序号>_<阶段>_键鼠.png / _手柄.png；进度：实测日志\\手柄提示_<时间>.txt。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import probe_bg_click as pb  # noqa: E402
import probe_gamepad as pg  # noqa: E402
from capture import find_game_hwnd  # noqa: E402

OUT = pb.ROOT / "实测截图" / "手柄提示" / pb.STAMP
TXT = pb.ROOT / "实测日志" / f"手柄提示_{pb.STAMP}.txt"
PER_PHASE = 20
MAX_MIN = 25
REVISIT = 6.0          # 同一阶段停留超过这么多秒再截一组
CHANGE = 0.18          # 画面缩略图平均差异超过这个比例算「明显变了」


def thumb(img):
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.float32) / 255


def save(img, name):
    cv2.imencode(".png", img)[1].tofile(str(OUT / name))


def cursor_clipped():
    """鼠标是不是被限制在某个区域里（假激活后游戏可能会「锁鼠标」）。返回限制区域，没限制返回 None。"""
    from ctypes import wintypes
    rc = wintypes.RECT()
    pb.user32.GetClipCursor(pb.ctypes.byref(rc))
    vw, vh = pb.user32.GetSystemMetrics(78), pb.user32.GetSystemMetrics(79)     # 虚拟桌面宽高
    if rc.right - rc.left >= vw and rc.bottom - rc.top >= vh:
        return None
    return (rc.left, rc.top, rc.right, rc.bottom)


def nudge(hwnd):
    """假激活 + 拨一下右摇杆：界面会切到手柄按键图标（你在屏幕上看到了，第 1 局是截图时机不对没截到）。右摇杆不按任何按钮。"""
    pg.fake_activate(hwnd)
    pg.pad.right_joystick_float(x_value_float=0.6, y_value_float=0.0); pg.pad.update(); time.sleep(0.15)
    pg.pad.right_joystick_float(x_value_float=0.0, y_value_float=0.0); pg.pad.update()


def main():
    pg.no_quickedit()
    TXT.parent.mkdir(parents=True, exist_ok=True)
    sys.stdout = pg._Tee(sys.stdout, TXT)
    print("手柄按键提示截图：请照常用鼠标打一局拍卖大亨（从选场开始到结算）。这个窗口留着别关、别点。")
    import vgamepad as vg
    pg.vg = vg
    pg.pad = vg.VX360Gamepad()
    pg.pad.reset(); pg.pad.update()
    time.sleep(2)
    hwnd = find_game_hwnd()
    if not hwnd:
        print("没找到「绝区零」窗口。请先打开游戏。")
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"开始。截图存到 {OUT}\n")
    t_end = time.time() + MAX_MIN * 60
    last_phase, last_thumb, last_shot = None, None, 0.0
    count, n = {}, 0
    while time.time() < t_end:
        time.sleep(0.5)
        img, ok = pb.grab.grab()
        if not ok or img is None:
            continue
        phase = pb.detect(img)[0]
        th = thumb(img)
        changed = last_thumb is not None and float(np.abs(th - last_thumb).mean()) > CHANGE
        since = time.time() - last_shot
        due = (phase != last_phase) or (changed and since > 3) or since > REVISIT
        if not due or count.get(phase, 0) >= PER_PHASE:
            last_phase, last_thumb = phase, th
            continue
        time.sleep(0.6)                      # 等过场动画停下
        img, ok = pb.grab.grab()
        if not ok or img is None:
            continue
        phase = pb.detect(img)[0]
        n += 1
        count[phase] = count.get(phase, 0) + 1
        tag = f"{n:03d}_{phase}"
        save(img, f"{tag}_键鼠.png")
        nudge(hwnd)
        # 第 1 局按完 0.8 秒只抓一张，和按之前一模一样；改成按完后 0.15 / 0.4 / 0.8 / 1.3 秒各存一张
        img2, ok2, t_n = None, False, time.time()
        for k, at in enumerate((0.15, 0.4, 0.8, 1.3), 1):
            time.sleep(max(0.0, t_n + at - time.time()))
            f, okf = pb.grab.grab()
            if okf and f is not None:
                save(f, f"{tag}_手柄{k}.png")
                img2, ok2 = f, True
        clip = cursor_clipped()
        print(f"{time.strftime('%H:%M:%S')} 第 {n} 组：{phase}（本阶段第 {count[phase]} 组）"
              + (f"  ⚠ 鼠标被限制在 {clip}" if clip else ""))
        last_phase, last_thumb, last_shot = phase, thumb(img2 if ok2 and img2 is not None else img), time.time()
    print("\n到时间了，结束。")
    return 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except KeyboardInterrupt:
        code = 0
    finally:
        try:
            if pg.pad is not None:
                pg.pad.reset(); pg.pad.update()
        except Exception:  # noqa: BLE001
            pass
    input("\n按回车关闭窗口。")
    sys.exit(code or 0)
