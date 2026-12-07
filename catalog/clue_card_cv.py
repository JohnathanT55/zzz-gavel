# -*- coding: utf-8 -*-
"""线索卡识别（OpenCV，纯本地，单张截图约 10-30 ms）

一张线索卡有两个星级标记，二者应当一致：
  1) 图标下方金色星星的个数
  2) 图标圆环的颜色：1★灰 2★绿 3★蓝 4★紫 5★金 6★红
两者不一致时 star_ok=False，交给人工或云端视觉复核。
渠道：左侧卡框为金色 = BID（线索拍卖），右侧有绿色大对勾 = GIVEN（已得/公共），否则 BUY（个人选购）。
返回每张卡的 star、ring_color、channel 和正文区域 text_box，正文交给 OCR 后再进 clue_lib.ClueLibrary.check()。
"""
import cv2, numpy as np

RING_STAR = {"gray": 1, "green": 2, "blue": 3, "purple": 4, "gold": 5, "red": 6}


def _hue_name(h, s):
    if s < 60: return "gray"
    if 10 <= h < 35: return "gold"
    if 35 <= h < 90: return "green"
    if 90 <= h < 125: return "blue"
    if 125 <= h < 160: return "purple"
    return "red"  # 6 星（视频里未出现，色相阈值待实测校准）


def find_cards(img, scale=None):
    """img: BGR。scale 为相对参考分辨率（卡宽约 870px）的缩放，默认按图宽估计。"""
    H, W = img.shape[:2]
    s = scale or 1.0
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gold = cv2.inRange(hsv, (12, 100, 180), (32, 255, 255))
    n, _, st, cen = cv2.connectedComponentsWithStats(gold)
    stars = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if x + w < 280 * s and 22 * s <= w <= 32 * s and 26 * s <= h <= 32 * s and 235 * s * s <= a <= 310 * s * s:
            stars.append((x, y, w, h))
    # 同一行（y 相差 ≤4px）且相邻间距约 29px 的星星为一组
    stars.sort(key=lambda t: (t[1], t[0]))
    rows = []
    for t in stars:
        if rows and abs(rows[-1][-1][1] - t[1]) <= max(3, 4 * s) and t[0] - rows[-1][-1][0] <= 36 * s:
            rows[-1].append(t)
        else:
            rows.append([t])
    cards = []
    for r in rows:
        cx = int(np.mean([x + w / 2 for x, y, w, h in r])); sy = r[0][1]
        # 图标圆环：星星上方，半径约 50px；取环带里饱和度最高的一半像素的色相中位数
        cy = int(sy - 60 * s); R1, R2 = int(42 * s), int(56 * s)
        yy, xx = np.ogrid[:H, :W]; d = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        ring = hsv[(d >= R1) & (d <= R2)]
        ring = ring[ring[:, 2] > 60]
        if len(ring):
            top = ring[ring[:, 1] >= np.median(ring[:, 1])]
            hue, sat = float(np.median(top[:, 0])), float(np.median(top[:, 1]))
        else:
            hue, sat = 0.0, 0.0
        color = _hue_name(hue, sat)
        y0, y1 = max(0, int(sy - 170 * s)), min(H, int(sy + 110 * s))
        frame = gold[y0:y1, max(0, cx - int(120 * s)): max(1, cx - int(80 * s))]  # 卡框左边沿，在图标左侧约 100px
        right = hsv[y0:y1, int(W * 0.75):]
        green_big = cv2.inRange(right, (45, 120, 120), (85, 255, 255)).sum() / 255
        channel = "BID" if frame.sum() / 255 > 300 * s else ("GIVEN" if green_big > 3000 * s * s else "BUY")
        cards.append({"star": len(r), "ring_color": color, "ring_hue": round(hue), "ring_sat": round(sat),
                      "star_ok": RING_STAR.get(color) == len(r), "channel": channel,
                      "text_box": [int(260 * s), y0, W, int(sy - 60 * s)], "icon_center": [cx, cy]})
    return cards


if __name__ == "__main__":
    import sys, glob, json
    for f in sorted(sum([glob.glob(p) for p in sys.argv[1:]], [])):
        img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
        print(f, json.dumps([{k: c[k] for k in ("star", "ring_color", "star_ok", "channel")} for c in find_cards(img)], ensure_ascii=False))


def classify_card(card, scale=None):
    """按固定布局裁好的单张线索卡（含左侧图标框和右侧正文），游戏内实际用这个。
    参考尺寸：卡宽 880px 时 scale=1；1280x720 画面里卡宽约 440px，scale≈0.5。
    星级 = 圆环颜色（主判据，低分辨率下也稳定）与星星个数（金色像素横向跨度 / 星距）互相核对。"""
    H, W = card.shape[:2]
    s = scale or W / 880.0
    hsv = cv2.cvtColor(card, cv2.COLOR_BGR2HSV)
    cx, cy = int(124 * s), int(116 * s)
    yy, xx = np.ogrid[:H, :W]; d = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    ring = hsv[(d >= 38 * s) & (d <= 54 * s)]
    ring = ring[(ring[:, 2] > 60)]
    top = ring[ring[:, 1] >= np.percentile(ring[:, 1], 60)] if len(ring) else ring
    hue = float(np.median(top[:, 0])) if len(top) else 0.0
    sat = float(np.median(top[:, 1])) if len(top) else 0.0
    color = _hue_name(hue, sat)
    band = hsv[int(160 * s): int(200 * s), int(30 * s): int(220 * s)]  # 6 星约 174s 宽
    g = cv2.inRange(band, (10, 60, 140), (35, 255, 255))
    cols = np.where(g.sum(0) > 2 * 255)[0]
    stars = int(round((cols[-1] - cols[0] + 1) / (29 * s))) if len(cols) else 0
    ring_star = RING_STAR.get(color)
    return {"star": ring_star or stars, "star_by_count": stars, "ring_color": color,
            "ring_hue": round(hue), "star_ok": ring_star == stars}
