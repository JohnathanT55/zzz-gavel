# -*- coding: utf-8 -*-
"""抓游戏窗口画面（只读，不注入、不点击）。
  * 默认：Windows Graphics Capture（和 Zoom/OBS「共享某个应用窗口」同一个系统接口）直接抓「绝区零」窗口本身，
    上面盖着别的窗口（比如助手窗口）也不影响；每帧约 10 ms。窗口最小化时没有新画面。
  * 退路：系统不支持或初始化失败时，按屏幕坐标用 mss 截客户区（会截到盖在上面的窗口）。
游戏需窗口化或无边框全屏；独占全屏会抓到黑图。"""
import ctypes
import sys
import time

import numpy as np

TITLES = ("绝区零", "ZenlessZoneZero", "Zenless Zone Zero")


def _dpi_aware():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def find_game_hwnd():
    """「绝区零」主窗口句柄；找不到返回 None。"""
    if sys.platform != "win32":
        return None
    from ctypes import wintypes
    _dpi_aware()
    user32 = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, buf, n + 1)
        if any(t in buf.value for t in TITLES):
            found.append(hwnd)
        return True

    user32.EnumWindows(cb, 0)
    return found[0] if found else None


def client_offset(hwnd):
    """WGC 抓到的是窗口可见外框（含标题栏）；返回客户区在这张图里的 (x, y, w, h)。"""
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    rc = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rc))
    pt = wintypes.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    fb = wintypes.RECT()
    if ctypes.windll.dwmapi.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(fb), ctypes.sizeof(fb)) != 0:  # DWMWA_EXTENDED_FRAME_BOUNDS
        user32.GetWindowRect(hwnd, ctypes.byref(fb))
    return pt.x - fb.left, pt.y - fb.top, rc.right - rc.left, rc.bottom - rc.top


class WGC:
    """Windows Graphics Capture 抓单个窗口。"""

    def __init__(self, hwnd):
        import asyncio
        from winsdk.windows.ai.machinelearning import LearningModelDevice, LearningModelDeviceKind
        from winsdk.windows.graphics.capture import Direct3D11CaptureFramePool
        from winsdk.windows.graphics.capture.interop import create_for_window
        from winsdk.windows.graphics.directx import DirectXPixelFormat
        from winsdk.windows.graphics.imaging import SoftwareBitmap, BitmapBufferAccessMode
        self._asyncio, self._SB, self._READ = asyncio, SoftwareBitmap, BitmapBufferAccessMode.READ
        self.hwnd = hwnd
        self.dev = LearningModelDevice(LearningModelDeviceKind.DIRECT_X_HIGH_PERFORMANCE).direct3_d11_device
        self.item = create_for_window(hwnd)
        self.fmt = DirectXPixelFormat.B8_G8_R8_A8_UINT_NORMALIZED
        self.size = self.item.size
        self.pool = Direct3D11CaptureFramePool.create_free_threaded(self.dev, self.fmt, 2, self.size)
        self.session = self.pool.create_capture_session(self.item)
        for attr in ("is_border_required", "is_cursor_capture_enabled"):   # 不画黄框、不抓鼠标（老系统没有这两个开关）
            try:
                setattr(self.session, attr, False)
            except Exception:
                pass
        self.session.start_capture()
        self.last = None

    def grab(self, timeout=1.0):
        """最新一帧的客户区（BGR）。超时没有新帧（窗口最小化/画面没变）就返回上一帧。"""
        t = time.perf_counter()
        f = None
        while True:
            nf = self.pool.try_get_next_frame()     # 取到最新的那帧（池里可能攒了旧帧）
            if nf is None:
                if f is not None or time.perf_counter() - t > timeout:
                    break
                time.sleep(0.005)
                continue
            f = nf
        if f is None:
            return self.last
        cs = f.content_size
        if cs.width != self.size.width or cs.height != self.size.height:   # 窗口大小变了：按新尺寸重建帧池
            self.size = cs
            self.pool.recreate(self.dev, self.fmt, 2, cs)

        async def copy():
            return await self._SB.create_copy_from_surface_async(f.surface)
        bm = self._asyncio.run(copy())
        ref = bm.lock_buffer(self._READ).create_reference()
        img = np.frombuffer(bytes(ref), np.uint8).reshape(bm.pixel_height, bm.pixel_width, 4)
        x, y, w, h = client_offset(self.hwnd)
        if w > 200 and h > 200 and x >= 0 and y >= 0:
            img = img[y:y + h, x:x + w]
        self.last = np.ascontiguousarray(img[:, :, :3])
        return self.last

    def close(self):
        for o in (self.session, self.pool):
            try:
                o.close()
            except Exception:
                pass


def find_game_rect():
    """返回游戏客户区在屏幕上的 (left, top, width, height)；找不到返回 None。"""
    if sys.platform != "win32":
        return None
    from ctypes import wintypes
    _dpi_aware()
    user32 = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, buf, n + 1)
        if any(t in buf.value for t in TITLES):
            found.append(hwnd)
        return True

    user32.EnumWindows(cb, 0)
    if not found:
        return None
    hwnd = found[0]
    rc = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rc))
    pt = wintypes.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    w, h = rc.right - rc.left, rc.bottom - rc.top
    if w < 200 or h < 200:     # 最小化
        return None
    return (pt.x, pt.y, w, h)


class Grabber:
    def __init__(self):
        self.sct = None
        self.rect = None
        self.wgc = None
        self.wgc_error = None
        self.mode = "未开始"

    def _wgc(self, refind):
        hwnd = find_game_hwnd()
        if hwnd is None:
            if self.wgc:
                self.wgc.close(); self.wgc = None
            return None
        if self.wgc is None or self.wgc.hwnd != hwnd:
            if self.wgc:
                self.wgc.close()
            self.wgc = WGC(hwnd)
        return self.wgc.grab()

    def grab(self, refind=False):
        """返回 (BGR 图像, 是否找到游戏窗口)。优先按窗口抓（不怕遮挡），失败退回按屏幕坐标截，再不行截整屏。"""
        if self.wgc_error is None:
            try:
                if refind or self.wgc is None:
                    img = self._wgc(refind)
                else:
                    img = self.wgc.grab()
                if img is not None:
                    self.mode = "窗口捕获（不怕遮挡）"
                    return img, True
            except Exception as e:      # noqa: BLE001  系统太老 / 接口不可用：以后都走 mss
                self.wgc_error = repr(e)
                self.wgc = None
        if self.sct is None:
            import mss
            self.sct = mss.mss()
        if refind or self.rect is None:
            self.rect = find_game_rect()
        if self.rect:
            l, t, w, h = self.rect
            mon = {"left": l, "top": t, "width": w, "height": h}
            self.mode = "按屏幕坐标截取（会截到盖在游戏上的窗口）" + (f"；窗口捕获不可用：{self.wgc_error}" if self.wgc_error else "")
        else:
            mon = self.sct.monitors[1]
            self.mode = "整屏"
        img = np.asarray(self.sct.grab(mon))[:, :, :3]
        return np.ascontiguousarray(img), bool(self.rect)
