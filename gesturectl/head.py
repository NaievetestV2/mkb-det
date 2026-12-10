"""Head direction from face landmarks, for air mode's mouse and game mode's camera.

Earlier versions used the nose position in the camera image. That also changes
when the user leans, sits back or moves sideways, and its size depends on the
distance to the camera (30 cm vs 2 m is a 7x difference), so the cursor ran to
the screen edges and game look drifted to the floor.

Here the nose is measured against the user's own face instead: how far it sits
left/right of the middle of the face outline, and up/down from the eye line, both
divided by the face width, in the face's own axes (head tilt does not count).
That depends on head rotation only, not on position, distance, or a camera below
or above the screen (the neutral pose is calibrated).

Pitch uses the eye line, not the forehead-chin midpoint it used before: under a
hard yaw the chin/forehead landmarks swing and dragged the old pitch measure by
~0.1 fw (corr(yaw,pitch) +0.43 on the user's own recordings - the game view
corkscrewed while turning), while the eye-line measure stays flat (corr -0.06).
"""
from __future__ import annotations

import math
from collections import deque
from statistics import median
from typing import Sequence

from .commands import Click, Command, Move, ToggleKeyboard
from .config import Config
from .filters import OneEuro
from .geometry import FACE_POINTS, L_EYE, NOSE_TIP, R_EYE, Point, ear, mar
from .timing import Hold

CHEEK_IMG_LEFT, CHEEK_IMG_RIGHT, FOREHEAD, CHIN = 234, 454, 10, 152
CALIBRATION_FRAMES = 20        # still frames that make up the neutral pose
CALIBRATION_SLACK = 0.02       # face widths: a frame this far from the others restarts the count
CALIBRATION_GIVE_UP = 150      # frames (~5 s) after which the neutral so far is used anyway


def head_angles(face: Sequence[Point]) -> tuple[float, float]:
    """(yaw, pitch) as nose offsets in face widths.

    yaw > 0 = the user turned to their right; pitch > 0 = looking down.
    The camera image is not mirrored: the user's right is the image's left.
    """
    lx, ly = face[CHEEK_IMG_LEFT]
    rx, ry = face[CHEEK_IMG_RIGHT]
    fw = math.hypot(rx - lx, ry - ly)
    if fw <= 0:
        return 0.0, 0.0
    ux, uy = (rx - lx) / fw, (ry - ly) / fw          # face's x axis (image left -> right)
    nx, ny = face[NOSE_TIP]
    mx, my = (lx + rx) / 2, (ly + ry) / 2
    yaw = -((nx - mx) * ux + (ny - my) * uy) / fw
    ex, ey = (face[R_EYE[0]][0] + face[L_EYE[3]][0]) / 2, (face[R_EYE[0]][1] + face[L_EYE[3]][1]) / 2
    ax, ay = face[CHIN][0] - face[FOREHEAD][0], face[CHIN][1] - face[FOREHEAD][1]
    an = math.hypot(ax, ay) or 1.0
    pitch = ((nx - ex) * ax + (ny - ey) * ay) / an / fw
    return yaw, pitch


class HeadTracker:
    """Smoothed head angles relative to a calibrated neutral (straight at the screen).

    The neutral is the median of CALIBRATION_FRAMES still frames with a face, so one
    bad frame cannot spoil it; a frame far from the rest (the user was turning their
    head while the program started) starts the count again, because a neutral taken
    during a turn makes the view drift or spin for ever. After CALIBRATION_GIVE_UP
    frames the longest stretch collected is used, so calibration can never get stuck
    (and never latches onto the single frame it happened to stop on).
    recalibrate() starts again.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.1):
        # beta 0.5 (the old value) opened the filter up exactly while the head was
        # moving, and muscle tremor while moving measured 10x the rest jitter
        # (sigma 0.11 vs 0.009 fw per frame): the view whipped in alternating steps.
        # beta 0.1 keeps smoothing through motion; deliberate turns still track.
        self.fy, self.fp = OneEuro(min_cutoff, beta), OneEuro(min_cutoff, beta)
        self.samples: list[tuple[float, float]] = []
        self.best: list[tuple[float, float]] = []     # longest stretch of still frames so far
        self.seen = 0                          # frames seen while calibrating
        self.neutral: tuple[float, float] | None = None
        self.value = (0.0, 0.0)

    @property
    def calibrating(self) -> bool:
        return self.neutral is None

    def recalibrate(self) -> None:
        self.samples, self.best, self.seen, self.neutral = [], [], 0, None
        self.fy.reset()
        self.fp.reset()

    def update(self, face: Sequence[Point] | None, t: float) -> tuple[float, float] | None:
        """Offset from neutral, or None while there is no face or calibration runs."""
        if not face:
            self.fy.reset()
            self.fp.reset()
            return None
        yaw, pitch = head_angles(face)
        yaw, pitch = self.fy(yaw, t), self.fp(pitch, t)
        if self.neutral is None:
            self.seen += 1
            if self.samples:
                my = median(s[0] for s in self.samples)
                mp = median(s[1] for s in self.samples)
                if abs(yaw - my) > CALIBRATION_SLACK or abs(pitch - mp) > CALIBRATION_SLACK:
                    if len(self.samples) > len(self.best):
                        self.best = self.samples     # remember the best stretch for the give-up
                    self.samples = []          # the head moved: still frames start again
            self.samples.append((yaw, pitch))
            if len(self.samples) < CALIBRATION_FRAMES and self.seen < CALIBRATION_GIVE_UP:
                return None
            # 20 still frames, or the give-up: take the LONGEST stretch collected. The
            # give-up used to take whatever the last (often single-frame) run held, so
            # one flicker at that instant became the neutral and the view sat offset
            # for the whole session (measured: neutral 11 degrees off straight ahead).
            pool = self.samples if len(self.samples) >= len(self.best) else self.best
            self.neutral = (median(s[0] for s in pool), median(s[1] for s in pool))
        self.value = (yaw - self.neutral[0], pitch - self.neutral[1])
        return self.value


class EyeBaseline:
    """An eye's normal open EAR, learnt while the program runs (people differ a lot,
    and EAR is smaller when the camera sees the face from below)."""

    def __init__(self, frames: int = 90):
        self.recent: deque[float] = deque(maxlen=frames)

    def update(self, value: float) -> float:
        if math.isfinite(value):
            self.recent.append(value)
        if len(self.recent) < 10:
            return 0.0
        ordered = sorted(self.recent)
        return ordered[int(len(ordered) * 0.8)]      # mostly-open level, ignores blinks


class HeadMouse:
    """Air mode's mouse: head direction -> cursor position; winks -> clicks.

    * cursor: absolute, the centre of the screen = the calibrated straight-ahead
      pose; turning `head_range_x` (face widths) reaches the left/right edge,
      `head_range_y` the top/bottom;
    * wink (one eye under `wink_ratio` of its own open level while the other stays
      open) for `hold_blink` seconds = click; the cursor stays still while an eye
      closes, so the click lands where you aimed;
    * mouth open for `hold_toggle` seconds = virtual keyboard.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.head = HeadTracker()
        self.base_l, self.base_r = EyeBaseline(), EyeBaseline()
        self.left, self.right = Hold(cfg.wink_hold), Hold(cfg.wink_hold)
        self.mouth = Hold(cfg.hold_toggle)
        self.gesture = "NO_FACE"
        self.metrics: dict[str, float] = {}

    def recalibrate(self) -> None:
        self.head.recalibrate()

    def _reset_holds(self) -> None:
        for h in (self.left, self.right, self.mouth):
            h.reset()

    def update(self, p: Sequence[Point] | None, size: tuple[int, int], t: float) -> list[Command]:
        if not p:
            self.head.update(None, t)
            self._reset_holds()
            self.gesture, self.metrics = "NO_FACE", {}
            return []
        if len(p) < FACE_POINTS:
            raise ValueError(f"expected >= {FACE_POINTS} face landmarks, got {len(p)}")
        c = self.cfg
        el, er = ear(p, L_EYE), ear(p, R_EYE)
        bl, br = self.base_l.update(el), self.base_r.update(er)
        rel_l = el / bl if bl > 0 else 1.0
        rel_r = er / br if br > 0 else 1.0
        wink_l = rel_l < c.wink_ratio and rel_r > c.wink_open
        wink_r = rel_r < c.wink_ratio and rel_l > c.wink_open
        eye_closing = min(rel_l, rel_r) < (c.wink_ratio + c.wink_open) / 2
        self.metrics = {"eye_l": rel_l, "eye_r": rel_r, "mar": mar(p)}

        out: list[Command] = []
        off = self.head.update(p, t)
        if off is not None and not eye_closing:
            x = 0.5 + off[0] / c.head_range_x * 0.5
            y = 0.5 + off[1] / c.head_range_y * 0.5
            out.append(Move(min(1.0, max(0.0, x)), min(1.0, max(0.0, y))))
        if self.left.update(wink_l, t):
            out.append(Click("left"))
        if self.right.update(wink_r, t):
            out.append(Click("right"))
        if self.mouth.update(self.metrics["mar"] > c.mar, t):
            out.append(ToggleKeyboard())
        if self.head.calibrating:
            self.gesture = "CALIBRATING - look at the middle of the screen"
        elif wink_l:
            self.gesture = "LEFT WINK"
        elif wink_r:
            self.gesture = "RIGHT WINK"
        else:
            self.gesture = f"TRACKING yaw {self.head.value[0]:+.2f} pitch {self.head.value[1]:+.2f}"
        return out

    def finish(self) -> list[Command]:
        self._reset_holds()
        return []
