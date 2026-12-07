# -*- coding: utf-8 -*-
"""OCR 后端。
  * RapidOCR（默认）：PaddleOCR 的 ONNX 版，pip 包自带中文检测/识别模型（约 15 MB），纯 CPU 即可。
    数字类小图只跑识别（不跑检测），每张十几毫秒；线索正文跑检测+识别。
  * WinOCR：Windows 自带 OCR（Windows.Media.Ocr，系统接口，不部署任何模型）。需要系统装有简体中文 OCR 语言包。
  * ClaudeOCR：云端兜底。Windows OCR 不可用或读出的内容解析失败时，把这些小图一次性发给 Claude 读。
    凭据：先 `ant auth login`，或设置环境变量 ANTHROPIC_API_KEY。没有凭据时自动停用。
  * 统一接口：read_many({name: bgr_crop, ...}) -> {name: text}
"""
import asyncio
import base64
import json
import re
import time

import cv2
import numpy as np


def _prep(img, scale=3.0, pad=16):
    """OCR 前处理：取亮度通道（彩色字也算亮）→ 用 Otsu 判断字比底亮还是暗，统一成浅底深字 → 拉伸对比度 → 放大 → 四周留白。
    Windows OCR 对「深底白字的小号数字」很不稳，统一成白底黑字、放大 3 倍后明显好转。"""
    if img is None or img.size == 0:
        return np.full((32, 32, 3), 255, np.uint8)
    v = img.max(axis=2) if img.ndim == 3 else img
    t, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if (v > t).mean() < 0.5:        # 亮像素是少数 → 亮的是字 → 反相成深字
        v = 255 - v
    lo, hi = np.percentile(v, 2), np.percentile(v, 98)
    if hi - lo > 10:
        v = np.clip((v.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    if scale != 1.0:
        v = cv2.resize(v, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    v = cv2.copyMakeBorder(v, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(v, cv2.COLOR_GRAY2BGR)


class WinOCR:
    name = "windows"

    def __init__(self, langs=("zh-Hans-CN", "zh-Hans", "zh-CN")):
        from winsdk.windows.globalization import Language
        from winsdk.windows.media.ocr import OcrEngine
        self.engine, self.lang = None, None
        for tag in langs:
            lang = Language(tag)
            if OcrEngine.is_language_supported(lang):
                self.engine, self.lang = OcrEngine.try_create_from_language(lang), tag
                break
        if self.engine is None:
            avail = [l.language_tag for l in OcrEngine.available_recognizer_languages]
            raise RuntimeError("Windows OCR 没有简体中文语言包。已装：%s。安装：设置 → 时间和语言 → 语言 → 添加「中文(简体)」，"
                               "或管理员 PowerShell 运行 Add-WindowsCapability -Online -Name \"Language.OCR~~~zh-CN~0.0.1.0\"" % avail)

    async def _one(self, img):
        from winsdk.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
        from winsdk.windows.storage.streams import DataWriter
        bgra = cv2.cvtColor(_prep(img), cv2.COLOR_BGR2BGRA)
        h, w = bgra.shape[:2]
        dw = DataWriter()
        dw.write_bytes(bgra.tobytes())
        sb = SoftwareBitmap.create_copy_from_buffer(dw.detach_buffer(), BitmapPixelFormat.BGRA8, w, h)
        res = await self.engine.recognize_async(sb)
        # 中文识别结果字与字之间常带空格，去掉
        return "".join(line.text.replace(" ", "") for line in res.lines)

    def read_many(self, crops: dict, need=None):
        # 同一个 OcrEngine 不能并发调用（会报 Operation aborted），逐张识别；每张约 20–60 ms
        async def run():
            out = {}
            for k, img in crops.items():
                try:
                    out[k] = await self._one(img)
                except Exception:
                    out[k] = ""
            return out
        return asyncio.run(run())


def _rapid_text(res):
    """兼容 rapidocr_onnxruntime 各版本的返回格式：[[box, text, score]] 或 [[text, score]]。"""
    out = []
    for x in res or []:
        out.append(x[1] if len(x) >= 3 and not isinstance(x[0], str) else x[0])
    return "".join(str(t) for t in out).replace(" ", "")


_NUMOK = re.compile(r"\d{1,3}(?:[,，.]\d{3})+|\d+")   # 规整的千分位数，或 1–3 位的小数字


def _looks_numeric(t):
    """读出的文本里有一个「千分位规整」的数，且它占了大部分数字字符。"""
    digits = sum(c.isdigit() for c in t)
    if not digits:
        return False
    covered = sum(c.isdigit() for m in _NUMOK.finditer(t) if "," in m.group(0) or len(m.group(0)) <= 3 for c in m.group(0))
    return covered >= 0.8 * digits


class RapidOCR_:
    name = "rapidocr"
    LINE_KEYS = ("text",)      # 名字以这些开头的小图可能有多行，跑检测；其它只跑识别

    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR
        self.engine = RapidOCR()
        self.lang = "zh（PP-OCR）"

    def _rec(self, img, min_score=0.3):
        """真正只跑识别：旧版 rapidocr（1.2.x）的 use_det=False 在图高 ≥30 像素时仍会跑检测（2K 截图的小图都超过），
        检测会漏掉单个数字、也更慢，所以直接调识别器。单行文字识别，分数太低（<0.3）当作没读到。"""
        rec = getattr(self.engine, "text_rec", None) or getattr(self.engine, "text_recognizer")   # 1.4.x / 1.2.x
        res, _ = rec([img])
        t, sc = res[0] if res else ("", 0.0)
        return str(t).replace(" ", "") if float(sc) >= min_score else ""

    def read_many(self, crops: dict, need=None):
        """全部只跑识别（不跑检测，检测在 CPU 上很慢）；四周补边，避免最右一位被吞。
        数字类读出来不合格（need 判定或不像规整数字）时，再用「白底黑字放大 3 倍」重读一次。"""
        need = need or {}
        out = {}
        for k, img in crops.items():
            try:
                if img is None or img.size == 0:
                    out[k] = ""; continue
                edge = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).reshape(-1, 3)
                bg = [int(v) for v in np.median(edge, axis=0)]
                padded = cv2.copyMakeBorder(img, 6, 6, 6, 14, cv2.BORDER_CONSTANT, value=bg)   # 用背景色补边，避免边缘的图标光晕被复制
                if k.startswith(self.LINE_KEYS):      # 线索正文可能两行：跑检测 + 识别
                    res, _ = self.engine(padded, use_cls=False)
                    t = _rapid_text(res)
                else:
                    t = self._rec(padded)
                if not k.startswith(self.LINE_KEYS):
                    ok = need[k](t) if k in need else _looks_numeric(t)
                    if not ok:
                        t2 = self._rec(_prep(img, 3.0, 16))
                        if (need[k](t2) if k in need else _looks_numeric(t2)):
                            t = t2
                out[k] = t
            except Exception:
                out[k] = ""
        return out


class ClaudeOCR:
    """云端兜底：所有待读小图放进一次请求，要求按名字返回 JSON。"""
    name = "claude"
    MODEL = "claude-opus-5-5"

    def __init__(self, timeout=8.0):
        import anthropic
        self.client = anthropic.Anthropic(timeout=timeout, max_retries=0)

    def read_many(self, crops: dict, need=None):
        content = []
        for k, img in crops.items():
            ok, png = cv2.imencode(".png", _prep(img, 2.0))
            content.append({"type": "text", "text": f"[{k}]"})
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                        "data": base64.standard_b64encode(png.tobytes()).decode()}})
        content.append({"type": "text", "text": (
            "以上是游戏界面截下的若干小图，每张前面是它的名字。逐张原样读出图中文字（简体中文、数字、逗号、问号都照抄，"
            "不要解释、不要补全）。只输出一个 JSON 对象：键是名字，值是读出的文字。")})
        resp = self.client.beta.messages.create(
            model=self.MODEL, max_tokens=2000,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            messages=[{"role": "user", "content": content}])
        if resp.stop_reason == "refusal":
            return {}
        text = "".join(b.text for b in resp.content if b.type == "text")
        a, b = text.find("{"), text.rfind("}")
        try:
            return {k: str(v).replace(" ", "") for k, v in json.loads(text[a:b + 1]).items()}
        except (ValueError, AttributeError):
            return {}


class NullOCR:
    name = "none"

    def read_many(self, crops, need=None):
        return {k: "" for k in crops}


class HybridOCR:
    """正文/标题交给 Windows OCR（每张约 20 ms，错字靠线索库模糊匹配纠正）；数字交给 RapidOCR（准）。"""
    TEXT_KEYS = ("text", "title")

    def __init__(self, rapid, win):
        self.rapid, self.win = rapid, win
        self.name = "hybrid"
        self.lang = "正文 Windows OCR + 数字 RapidOCR"

    def read_many(self, crops, need=None):
        txt = {k: v for k, v in crops.items() if k.startswith(self.TEXT_KEYS)}
        num = {k: v for k, v in crops.items() if k not in txt}
        out = self.win.read_many(txt) if txt else {}
        if num:
            out.update(self.rapid.read_many(num, need))
        return out


def make_ocr(prefer="hybrid", cloud=True):
    """返回 (主 OCR, 云端兜底或 None, 说明)。
    prefer: hybrid（默认：正文 Windows OCR + 数字 RapidOCR，缺哪个就只用另一个）/ rapid / windows。"""
    notes = []
    main = None
    if prefer == "hybrid":
        r = w = None
        try:
            r = RapidOCR_()
        except Exception as e:
            notes.append(f"RapidOCR 不可用：{e}")
        try:
            w = WinOCR()
        except Exception as e:
            notes.append(f"Windows OCR 不可用：{e}")
        if r and w:
            main = HybridOCR(r, w); notes.append("OCR：正文用 Windows OCR，数字用 RapidOCR")
        elif r or w:
            main = r or w; notes.append(f"OCR：只用 {main.name}")
        prefer = None
    if prefer in ("rapid", "rapidocr"):
        try:
            main = RapidOCR_()
            notes.append("RapidOCR 可用")
        except Exception as e:
            notes.append(f"RapidOCR 不可用：{e}；改用 Windows OCR")
            prefer = "windows"
    if main is None and prefer in ("windows", "win"):
        try:
            main = WinOCR()
            notes.append(f"Windows OCR 可用（{main.lang}）")
        except Exception as e:   # 非 Windows、没装 winsdk、没有中文语言包
            notes.append(f"Windows OCR 不可用：{e}")
    fb = None
    if cloud:
        try:
            fb = ClaudeOCR()
            notes.append("云端 OCR 兜底已启用")
        except Exception as e:
            notes.append(f"云端 OCR 未启用：{e}")
    if main is None:
        main, fb = (fb, None) if fb else (NullOCR(), None)
    return main, fb, notes
