"""Face mode: MediaPipe face landmarks -> mouse commands (report table 7).

| gesture                                   | command                 |
|-------------------------------------------|-------------------------|
| turn head (nose tip offset x gain)        | move cursor             |
| left eye closed 0.5 s, right eye open     | left click              |
| right eye closed 0.5 s, left eye open     | right click             |
| mouth open (MAR > 0.50) 1.0 s             | toggle virtual keyboard |

The cursor freezes while either eye is closed so a wink clicks where you aimed.
The neutral (straight-ahead) nose position is taken from the first frame with a
face; recalibrate() takes it again from the next frame (added: report 5.5 item 2).
"""
from __future__ import annotations

from typing import Sequence

from .commands import Click, Command, Move, ToggleKeyboard
from .config import Config
from .geometry import FACE_POINTS, L_EYE, NOSE_TIP, R_EYE, Point, ear, mar
from .timing import Hold


class FaceControl:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.neutral: tuple[float, float] | None = None
        self.left, self.right = Hold(cfg.hold_blink), Hold(cfg.hold_blink)
        self.mouth = Hold(cfg.hold_toggle)
        self.metrics: dict[str, float] = {}
        self.gesture = "NO_FACE"

    def recalibrate(self) -> None:
        self.neutral = None

    def _reset_holds(self) -> None:
        for h in (self.left, self.right, self.mouth):
            h.reset()

    def update(self, p: Sequence[Point] | None, size: tuple[int, int], t: float) -> list[Command]:
        if not p:
            self._reset_holds()
            self.gesture, self.metrics = "NO_FACE", {}
            return []
        if len(p) < FACE_POINTS:
            raise ValueError(f"expected >= {FACE_POINTS} face landmarks, got {len(p)}")
        nose = (p[NOSE_TIP][0] / size[0], p[NOSE_TIP][1] / size[1])
        if self.neutral is None:
            self.neutral = nose
        ear_l, ear_r, m = ear(p, L_EYE), ear(p, R_EYE), mar(p)
        self.metrics = {"ear_l": ear_l, "ear_r": ear_r, "mar": m}
        left_closed, right_closed = ear_l < self.cfg.ear, ear_r < self.cfg.ear
        mouth_open = m > self.cfg.mar

        out: list[Command] = []
        if not (left_closed or right_closed):
            g = self.cfg.gain
            out.append(Move(0.5 - (nose[0] - self.neutral[0]) * g,
                            0.5 + (nose[1] - self.neutral[1]) * g))
        if self.left.update(left_closed and not right_closed, t):
            out.append(Click("left"))
        if self.right.update(right_closed and not left_closed, t):
            out.append(Click("right"))
        if self.mouth.update(mouth_open, t):
            out.append(ToggleKeyboard())

        if left_closed and right_closed:
            self.gesture = "BOTH_EYES_CLOSED"
        elif left_closed:
            self.gesture = "LEFT_EYE_CLOSED"
        elif right_closed:
            self.gesture = "RIGHT_EYE_CLOSED"
        elif mouth_open:
            self.gesture = "MOUTH_OPEN"
        else:
            self.gesture = "TRACKING"
        return out

    def finish(self) -> list[Command]:
        self._reset_holds()
        return []
