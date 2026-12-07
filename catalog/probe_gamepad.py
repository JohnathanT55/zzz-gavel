# -*- coding: utf-8 -*-
"""虚拟手柄探针（独立脚本，不改动助手的任何代码和配置）。

在「选场」界面用虚拟 Xbox 手柄（vgamepad + ViGEmBus 驱动）的十字键 / 左摇杆，在「大众」「新贵」两张卡片之间切换，
看游戏在前台、在后台时是否都收得到手柄输入。只按方向键，不按 A / 开始，不会开始匹配。

用例：
  G0  游戏在前台，十字键（大众→右，新贵→左）          看：选场界面支不支持手柄切卡片
  G1  游戏在后台，十字键                              看：后台能不能收手柄（真正的「互不干扰」）
  G2  游戏在前台，左摇杆推一下                        G0 不行时的备选
  G3  游戏在后台，左摇杆推一下
  （12-06 第 1 轮：G0 2/2、G1 0/2、G2 2/2、G3 0/2 → 本版只复测 G0 一次，然后测下面三组）
  G4  游戏在后台，先 WM_ACTIVATE 假激活再按十字键
  G5  游戏在后台，WM_ACTIVATEAPP + WM_ACTIVATE + WM_SETFOCUS 后按十字键
  G6  游戏在后台，WM_ACTIVATE + 左摇杆
每组 2 次（第一次手柄输入可能只是让游戏切到手柄模式，所以每组前先拨一下右摇杆「唤醒」）。
结果写到 实测日志\\手柄测试_<时间>.json，前后画面存到 实测截图\\手柄测试\\<时间>\\。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import probe_bg_click as pb  # noqa: E402  复用：抓帧、选中卡片识别、切走焦点的小窗口、单次用例记录
from actions import bring_to_front, client_rect, game_is_elevated, is_admin, to_screen  # noqa: E402
from capture import find_game_hwnd  # noqa: E402

pb.SHOTS = pb.ROOT / "实测截图" / "手柄测试" / pb.STAMP
pb.LOG = pb.ROOT / "实测日志" / f"手柄测试_{pb.STAMP}.json"
CASES = ("G0", "G1", "G2", "G3", "G4", "G5", "G6")

pad = None
vg = None


def _target_is_right(hwnd, sx):
    """run_case 只把目标按钮的屏幕坐标传进来：比「大众」卡片靠右就是要去「新贵」。"""
    return sx > to_screen(hwnd, *pb.TARGETS["lobby_大众"])[0] + 50


def tap_dpad(right: bool, hold=0.12):
    b = vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_RIGHT if right else vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_LEFT
    pad.press_button(button=b)
    pad.update()
    time.sleep(hold)
    pad.release_button(button=b)
    pad.update()


def push_stick(right: bool, hold=0.2):
    pad.left_joystick_float(x_value_float=1.0 if right else -1.0, y_value_float=0.0)
    pad.update()
    time.sleep(hold)
    pad.left_joystick_float(x_value_float=0.0, y_value_float=0.0)
    pad.update()


def how_dpad(hwnd, sx, sy, cx, cy):
    tap_dpad(_target_is_right(hwnd, sx))


def how_stick(hwnd, sx, sy, cx, cy):
    push_stick(_target_is_right(hwnd, sx))


def fake_activate(hwnd, full=False):
    """不切前台，只给游戏窗口发「你被激活了」的消息（和鼠标测试 T2/T6 一样）。"""
    msgs = ((0x001C, 1), (pb.WM_ACTIVATE, pb.WA_ACTIVE), (0x0007, 0)) if full else ((pb.WM_ACTIVATE, pb.WA_ACTIVE),)
    r = pb.ctypes.c_size_t()
    for msg, wp in msgs:
        pb.user32.SendMessageTimeoutW(hwnd, msg, wp, 0, 0x0002, 500, pb.ctypes.byref(r))
    time.sleep(0.15)


def how_act_dpad(hwnd, sx, sy, cx, cy):
    fake_activate(hwnd)
    tap_dpad(_target_is_right(hwnd, sx))


def how_full_dpad(hwnd, sx, sy, cx, cy):
    fake_activate(hwnd, full=True)
    tap_dpad(_target_is_right(hwnd, sx))


def how_act_stick(hwnd, sx, sy, cx, cy):
    fake_activate(hwnd)
    push_stick(_target_is_right(hwnd, sx))


def wake():
    """先拨一下右摇杆再等一会：游戏收到第一下手柄输入时可能只是把界面切到手柄模式。
    右摇杆在菜单里一般不管导航，不会把焦点挪走。"""
    pad.right_joystick_float(x_value_float=0.6, y_value_float=0.0); pad.update(); time.sleep(0.15)
    pad.right_joystick_float(x_value_float=0.0, y_value_float=0.0); pad.update()
    time.sleep(1.2)


class _Tee:
    """黑窗口里打印的同时写一份到 实测日志\\手柄测试_<时间>.txt（每行立刻落盘），方便远程实时看进度。"""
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
    """关掉控制台的「快速编辑」：开着时在黑窗口里点一下就会进入选择状态，脚本一打印就整个卡住，要再点一下才继续。"""
    try:
        k = pb.ctypes.windll.kernel32
        h = k.GetStdHandle(-10)                     # STD_INPUT_HANDLE
        mode = pb.ctypes.c_uint32()
        if k.GetConsoleMode(h, pb.ctypes.byref(mode)):
            k.SetConsoleMode(h, (mode.value & ~0x0040) | 0x0080)   # 去掉 ENABLE_QUICK_EDIT_MODE，加 ENABLE_EXTENDED_FLAGS
    except Exception:  # noqa: BLE001
        pass


def main():
    global pad, vg
    no_quickedit()
    pb.LOG.parent.mkdir(parents=True, exist_ok=True)
    sys.stdout = _Tee(sys.stdout, pb.LOG.with_suffix(".txt"))
    print("虚拟手柄探针：在「选场」界面用手柄方向键在「大众」「新贵」之间切换（不按确认键，不会开始匹配）。\n")
    try:
        import vgamepad as _vg
        vg = _vg
        pad = vg.VX360Gamepad()
    except Exception as e:  # noqa: BLE001
        print(f"虚拟手柄创建失败：{e!r}\n多半是 ViGEmBus 驱动没装好。")
        try:
            import importlib.util
            import os
            spec = importlib.util.find_spec("vgamepad")
            msis = sorted(Path(spec.origin).parent.rglob("*x64*.msi")) if spec else []
            if msis:
                print(f"正在打开驱动安装程序：{msis[0]}\n装完（Install → Finish）后重新运行 测试虚拟手柄.bat。")
                os.startfile(str(msis[0]))
        except Exception:  # noqa: BLE001
            pass
        return 2
    print("已插入一个虚拟 Xbox 手柄（脚本退出时自动拔掉）。等 2 秒让系统识别……")
    pad.reset(); pad.update()
    time.sleep(2)

    hwnd = find_game_hwnd()
    if not hwnd:
        print("没找到「绝区零」窗口。请先打开游戏。")
        return 2
    if game_is_elevated(hwnd) and not is_admin():
        print("提示：游戏是管理员身份运行而本脚本不是。手柄输入一般不受影响，但切前台可能失败。")
    s0, img = pb.selected(0)
    if img is None:
        print("抓不到游戏画面（窗口最小化了？）。请把游戏窗口还原，不要最小化。")
        return 2
    ph = pb.detect(img)[0]
    if ph != "lobby" or s0 not in ("大众", "新贵"):
        print(f"现在不在选场界面或选中的不是大众/新贵（识别为 {ph}，选中 {s0}）。请回到选场界面，选中大众或新贵后再运行。")
        return 2
    pb.SHOTS.mkdir(parents=True, exist_ok=True)
    print(f"当前选中：{s0}。游戏窗口 {client_rect(hwnd)}。")
    print("\n5 秒后开始，测试约 40 秒，期间请不要碰鼠标、键盘和真手柄（中途要停：关掉这个黑窗口）。")
    for i in range(5, 0, -1):
        print(f"  {i}…", flush=True)
        time.sleep(1)

    print(time.strftime("%H:%M:%S"), "G0（游戏在前台，十字键）——确认手柄本身正常，上一轮已 2/2")
    bring_to_front(hwnd); time.sleep(0.8); wake()
    pb.run_case(hwnd, "G0", how_dpad)

    print(time.strftime("%H:%M:%S"), "G4（游戏在后台，先发 WM_ACTIVATE 假激活，再按十字键）")
    pb.console_to_front(); time.sleep(0.5)
    for _ in range(2):
        pb.run_case(hwnd, "G4", how_act_dpad)

    print(time.strftime("%H:%M:%S"), "G5（游戏在后台，全套假激活 WM_ACTIVATEAPP + WM_ACTIVATE + WM_SETFOCUS，再按十字键）")
    pb.console_to_front(); time.sleep(0.5)
    for _ in range(2):
        pb.run_case(hwnd, "G5", how_full_dpad)

    print(time.strftime("%H:%M:%S"), "G6（游戏在后台，WM_ACTIVATE 假激活 + 左摇杆）")
    pb.console_to_front(); time.sleep(0.5)
    for _ in range(2):
        pb.run_case(hwnd, "G6", how_act_stick)
    return 0


def finish():
    pb.LOG.write_text(json.dumps({"time": pb.STAMP, "admin": is_admin(), "results": pb.results}, ensure_ascii=False, indent=1),
                      encoding="utf-8")
    print("\n汇总：")
    for name in CASES:
        rs = [r for r in pb.results if r["case"] == name]
        if rs:
            print(f"  {name} {sum(r['ok'] for r in rs)}/{len(rs)} 次生效")
    print(f"\n日志：{pb.LOG}\n截图：{pb.SHOTS}")
    print("提示：游戏现在可能显示的是手柄按键图标，动一下真鼠标就会切回键鼠模式。")


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except KeyboardInterrupt:
        pass
    finally:
        if pb.results:
            finish()
        try:
            if pad is not None:
                pad.reset(); pad.update()
        except Exception:  # noqa: BLE001
            pass
    input("\n按回车关闭窗口。")
    sys.exit(code or 0)
