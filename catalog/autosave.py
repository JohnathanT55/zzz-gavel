# -*- coding: utf-8 -*-
r"""自动跑时留证据：关键帧、认不出的头像、没配上的线索卡。

  * 关键帧：实测截图\自动\<日期>\第N局_<时分>\ 下存 JPG（2K 约 0.5 MB/张）。
    每回合第一帧、线索卡变化、提前竞拍、最终拍卖每次出价变化、结算读数（含滚动动画结束那帧）、离开结算前最后一帧。
  * 头像：对手座位没认出来（分数不够或领先不够）时，存头像小图 + 整帧到 实测截图\头像待标注\，每局每座位一次。
    你在文件名里看到「猜XX」只是最接近的候选；标注后放进 catalog\avatars_live\<角色>\ 就会被识别。
  * 品类图标：灰色虚线小框（只揭示品类）的图标没认出、或是靠「替身模板」认的，把这一格裁下来存到 实测截图\品类图标待标注\，
    同样子的只存一次。确认是哪个品类后，把 *_图标.png 改名成「品类_日期.png」放进 catalog\cat_icons_grey\ 就会按实拍认。
  * 线索卡：读屏配不上线索库（status=unmatched、正文像样）时，把这张卡裁下来存到 线索合集统计\未整理图片\，同一正文只存一次。
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FRAME_DIR = ROOT / "实测截图" / "自动"
AVATAR_DIR = ROOT / "实测截图" / "头像待标注"
CLUE_DIR = ROOT / "线索合集统计" / "未整理图片"
ICON_DIR = ROOT / "实测截图" / "品类图标待标注"


def _save(img, path: Path, jpg=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg" if jpg else ".png", img, [cv2.IMWRITE_JPEG_QUALITY, 92] if jpg else [])
    if ok:
        buf.tofile(str(path))
    return path


def _safe(s, n=24):
    return re.sub(r'[\\/:*?"<>|\s，,。．.]+', "", str(s or ""))[:n] or "空"


class KeySaver:
    def __init__(self):
        self.game_dir = None
        self.game_no = None
        self.last_key = None
        self.last_t = 0.0
        self.last_settle_img = None
        self.avatar_done = set()
        self.clue_done = set()
        self.icon_done = []
        self.n = 0

    def _dir(self, game_no):
        if game_no != self.game_no or self.game_dir is None:
            self.game_no = game_no
            self.game_dir = FRAME_DIR / time.strftime("%Y%m%d") / f"第{game_no}局_{time.strftime('%H%M')}"
            self.avatar_done = set()
            self.n = 0
        return self.game_dir

    @staticmethod
    def _key(rep):
        ph = rep.get("phase")
        rs = rep.get("reason") or {}
        if ph == "round":
            cards = tuple((c.get("text"), c.get("status"), c.get("leader"), c.get("price")) for c in rep.get("cards") or [])
            return ("round", rs.get("round"), cards, rep.get("preempt"))
        if ph == "final":
            f = rep.get("final") or {}
            return ("final", tuple(f.get("bids") or []), f.get("bids_left"))
        if ph == "settle":
            return ("settle", rep.get("box_value"), rep.get("paid"), bool(rep.get("pending")))
        return (ph,)

    def on_rep(self, rep, game_no, in_game):
        """每帧调用。返回本帧存下的文件列表（可能为空）。"""
        img = rep.get("_frame")
        if img is None:
            return []
        ph = rep.get("phase")
        out = []
        if ph == "settle":
            self.last_settle_img = img
        elif self.last_settle_img is not None and self.game_dir is not None:
            # 离开结算界面：最后一帧结算画面（滚动动画已结束）留一张，人工核对盲盒价值用
            out.append(_save(self.last_settle_img, self.game_dir / "结算_最后一帧.jpg"))
            self.last_settle_img = None
        if ph not in ("round", "final", "settle") or (not in_game and ph != "settle"):
            return out
        d = self._dir(game_no)
        k = self._key(rep)
        if k != self.last_key:
            self.last_key = k
            self.n += 1
            tag = {"round": f"R{(rep.get('reason') or {}).get('round')}", "final": "最终拍卖", "settle": "结算"}.get(ph, ph)
            out.append(_save(img, d / f"{self.n:03d}_{time.strftime('%H%M%S')}_{tag}.jpg"))
            if ph in ("round", "final"):
                try:
                    out += self._cat_icons(img)
                except Exception:       # noqa: BLE001  （存证据失败不影响读屏）
                    pass
        out += self._avatars(rep, img, game_no)
        out += self._clues(rep, img)
        return out

    def _avatars(self, rep, img, game_no):
        seats = rep.get("seats")
        if not seats:
            return []
        from layout import crop
        opp = rep.get("opponents") or []
        others = [s for s in seats if not s.get("me")]
        out = []
        for j, s in enumerate(others):
            ok = j < len(opp) and opp[j] not in (None, "?")
            if ok or s["seat"] in self.avatar_done:
                continue
            self.avatar_done.add(s["seat"])
            cy = 145 + 113 * s["seat"]
            face = crop(img, (50, cy - 52, 150, cy + 48))
            stem = (f"{time.strftime('%Y%m%d_%H%M')}_第{game_no}局_座位{s['seat'] + 1}"
                    f"_猜{s.get('role')}{s.get('score')}")
            if face is not None and face.size:
                out.append(_save(face, AVATAR_DIR / f"{stem}.png", jpg=False))
            out.append(_save(img, AVATAR_DIR / f"{stem}_整帧.jpg"))
        return out

    def _cat_icons(self, img):
        from layout import crop, ROI
        from board_cv import read_board, icon_mask, _norm_mask, ROWS, COLS
        b = crop(img, ROI["board"])
        _, blocks = read_board(b)
        H, W = b.shape[:2]
        ch, cw = H / ROWS, W / COLS
        out = []
        for blk in blocks:
            if not (blk.get("kind") == "grey" and blk.get("dashed")):
                continue
            if blk.get("category") and blk.get("cat_src") != "替身模板":
                continue
            m = icon_mask(b, blk)
            nm = _norm_mask(m) if m is not None else None
            if nm is None:
                continue
            if any((nm & o).sum() / max(1, (nm | o).sum()) > 0.85 for o in self.icon_done):
                continue
            self.icon_done.append(nm)
            y0, y1 = int(blk["r"] * ch), int((blk["r"] + blk["h"]) * ch)
            x0, x1 = int(blk["c"] * cw), int((blk["c"] + blk["w"]) * cw)
            stem = f"{time.strftime('%Y%m%d_%H%M%S')}_猜{blk.get('category') or '认不出'}_{len(self.icon_done)}"
            out.append(_save(b[y0:y1, x0:x1], ICON_DIR / f"{stem}_原图.png", jpg=False))
            out.append(_save(m, ICON_DIR / f"{stem}_图标.png", jpg=False))
        return out

    def _clues(self, rep, img):
        if rep.get("phase") != "round":
            return []
        from layout import card_rois, crop
        out = []
        for c in rep.get("cards") or []:
            if c.get("status") != "unmatched":
                continue
            t = (c.get("ocr") or "").strip()
            han = len(re.findall(r"[一-鿿]", t))
            if han < 6:                    # 过场 / 弹窗把数字读成卡面文字：不算新线索
                continue
            key = _safe(t, 40)
            if key in self.clue_done:
                continue
            self.clue_done.add(key)
            cc = crop(img, card_rois(c["i"])["card"])
            if cc is None or not cc.size:
                continue
            out.append(_save(cc, CLUE_DIR / f"{c.get('star') or '?'}星_{c.get('channel') or '?'}_{_safe(t)}_{time.strftime('%m%d%H%M%S')}.png",
                             jpg=False))
        return out
