"""Verbatim transcription of gestures.py from the project report appendix (pp. 26-29).

Kept ONLY so regression tests can compare the original prototype's behaviour
with gesturectl/. Do not import this from application code.
"""
import math
from dataclasses import dataclass


# ค่าเริ่มต้นสำหรับทดลอง ต้องปรับเทียบกับผู้ใช้จริง
@dataclass
class Config:
    pinch: float = 0.35        # ระยะจีบนิ้ว / ความกว้างฝ่ามือ
    ear: float = 0.18          # ต่ำกว่านี้ถือว่าหลับตา
    mar: float = 0.50          # สูงกว่านี้ถือว่าอ้าปาก
    hold_blink: float = 0.5    # วินาทีที่ต้องหลับตาค้าง
    hold_toggle: float = 1.0   # วินาทีที่ต้องกำมือหรืออ้าปากค้าง
    hold_drag: float = 0.6     # จีบนานเกินนี้ถือเป็นการลาก
    gain: float = 6.0          # อัตราขยายการเคลื่อนศีรษะ


R_EYE = (33, 160, 158, 133, 153, 144)
L_EYE = (362, 385, 387, 263, 373, 380)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def ear(pts, idx):
    p1, p2, p3, p4, p5, p6 = (pts[i] for i in idx)
    return (dist(p2, p6) + dist(p3, p5)) / (2 * dist(p1, p4))


def mar(pts):
    return dist(pts[13], pts[14]) / dist(pts[78], pts[308])


def classify_hand(p, cfg):
    """คืนชื่อท่ามือจากจุดสังเกต 21 จุด (หน่วยพิกเซล)"""
    up = [dist(p[t], p[0]) > dist(p[j], p[0])
          for t, j in ((8, 6), (12, 10), (16, 14), (20, 18))]
    palm = dist(p[5], p[17])
    if up[2] and up[3]:
        if dist(p[4], p[8]) / palm < cfg.pinch:
            return "PINCH_INDEX"
        if dist(p[4], p[12]) / palm < cfg.pinch:
            return "PINCH_MIDDLE"
    return {(True, False, False, False): "POINT",
            (True, True, False, False): "TWO",
            (False, False, False, False): "FIST"}.get(tuple(up), "REST")


class Hold:
    """ให้ผลจริงเพียงครั้งเดียวเมื่อทำท่าค้างครบเวลา ป้องกันการสั่งงานโดยไม่ตั้งใจ"""
    def __init__(self, seconds):
        self.seconds, self.start, self.fired = seconds, None, False

    def update(self, active, t):
        if not active:
            self.start, self.fired = None, False
            return False
        if self.start is None:
            self.start = t
        if not self.fired and t - self.start >= self.seconds:
            self.fired = True
            return True
        return False


class OneEuro:
    """ตัวกรอง 1 Euro (Casiez et al., 2012) ลดการสั่นของเคอร์เซอร์"""
    def __init__(self, min_cutoff=1.0, beta=0.01, d_cutoff=1.0):
        self.mc, self.beta, self.dc = min_cutoff, beta, d_cutoff
        self.x = self.t = None
        self.dx = 0.0

    @staticmethod
    def alpha(cutoff, dt):
        r = 2 * math.pi * cutoff * dt
        return r / (r + 1)

    def __call__(self, x, t):
        if self.t is None or t <= self.t:
            self.x, self.t = x, t
            return x
        dt = t - self.t
        a = self.alpha(self.dc, dt)
        self.dx = a * (x - self.x) / dt + (1 - a) * self.dx
        a = self.alpha(self.mc + self.beta * abs(self.dx), dt)
        self.x, self.t = a * x + (1 - a) * self.x, t
        return self.x


class HandControl:
    """รับจุดสังเกตมือ คืนรายการคำสั่ง เช่น ("move", x, y) หรือ ("click", "left")"""
    def __init__(self, cfg):
        self.cfg, self.toggle = cfg, Hold(cfg.hold_toggle)
        self.prev, self.since, self.drag, self.scroll_y = "REST", 0.0, False, None

    def update(self, p, size, t):
        g = classify_hand(p, self.cfg) if p else "REST"
        out = []
        if g != self.prev:
            if self.prev == "PINCH_INDEX":          # ปล่อยนิ้ว
                out.append(("release",) if self.drag else ("click", "left"))
                self.drag = False
            if g == "PINCH_MIDDLE":
                out.append(("click", "right"))
            self.prev, self.since, self.scroll_y = g, t, None
        if g == "PINCH_INDEX" and not self.drag and t - self.since >= self.cfg.hold_drag:
            self.drag = True
            out.append(("press",))
        if g == "POINT" or self.drag:
            # ใช้โคนนิ้วชี้ (จุดที่ 5) เพราะไม่ขยับขณะจีบนิ้ว และกลับด้านแกน x ให้เหมือนกระจก
            x, y = 1 - p[5][0] / size[0], p[5][1] / size[1]
            out.append(("move", (x - 0.2) / 0.6, (y - 0.2) / 0.6))
        if g == "TWO":
            y = p[8][1] / size[1]
            if self.scroll_y is None:
                self.scroll_y = y
            elif abs(y - self.scroll_y) > 0.03:
                out.append(("scroll", 1 if y < self.scroll_y else -1))
                self.scroll_y = y
        if self.toggle.update(g == "FIST", t):
            out.append(("keyboard",))
        return out


class FaceControl:
    """รับจุดสังเกตใบหน้า คืนรายการคำสั่งรูปแบบเดียวกับ HandControl"""
    def __init__(self, cfg):
        self.cfg, self.neutral = cfg, None
        self.left, self.right = Hold(cfg.hold_blink), Hold(cfg.hold_blink)
        self.mouth = Hold(cfg.hold_toggle)

    def update(self, p, size, t):
        if not p:
            for h in (self.left, self.right, self.mouth):
                h.update(False, t)
            return []
        nose = (p[1][0] / size[0], p[1][1] / size[1])
        if self.neutral is None:                     # เฟรมแรกใช้เป็นตำแหน่งหน้าตรง
            self.neutral = nose
        l, r = ear(p, L_EYE) < self.cfg.ear, ear(p, R_EYE) < self.cfg.ear
        out = []
        if not (l or r):                             # หยุดเคอร์เซอร์ขณะหลับตาเพื่อให้คลิกตรงจุด
            out.append(("move", 0.5 - (nose[0] - self.neutral[0]) * self.cfg.gain,
                        0.5 + (nose[1] - self.neutral[1]) * self.cfg.gain))
        if self.left.update(l and not r, t):
            out.append(("click", "left"))
        if self.right.update(r and not l, t):
            out.append(("click", "right"))
        if self.mouth.update(mar(p) > self.cfg.mar, t):
            out.append(("keyboard",))
        return out
