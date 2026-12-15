"""Face shortcut wheel for air mode (split mode only; never in legacy mode).

Activation: ONE eye closed (the other stays open, a wink) while the mouth is
open, held for `wheel_hold` seconds. That combination is deliberate: a normal
blink closes BOTH eyes (fails the one-eye condition), talking opens the mouth
only briefly and with both eyes open, and a plain wink click has the mouth
closed. No single everyday face motion satisfies all three parts for the
whole hold.

Selection: head yaw (head.head_angles via HeadTracker, relative to the
calibrated neutral) picks a segment; turning left-to-right walks the
configured key list, the neutral pose selects the middle key.

Confirm: close the OTHER eye (activation eye open) and hold it for
`wheel_confirm_hold`. A swap-wink is chosen over a both-eyes blink because
involuntary blinks are both-eyes and happen while aiming; nobody swaps the
winked eye by accident, and the sustained hold separates it from a flicker.
Squeezing both eyes closed for `WHEEL_CANCEL_HOLD` cancels without firing.
Losing the face exits cleanly and fires nothing.

Ctrl/Alt/Shift/Cmd can never be wheel keys: config validation rejects every
modifier (`face_wheel_keys`), because a faulty face read must never be able
to hold a modifier down with no way to let go.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .commands import Command, Tap
from .config import Config
from .geometry import FACE_POINTS, L_EYE, R_EYE, Point, dist, ear, mar
from .head import EyeBaseline, HeadTracker
from .timing import Hold

CHEEK_IMG_LEFT, CHEEK_IMG_RIGHT = 234, 454
MOUTH_INNER_TOP, MOUTH_INNER_BOTTOM = 13, 14
MOUTH_OPEN_RATIO = 0.05   # inner-lip distance / face width above this = mouth open
WHEEL_CANCEL_HOLD = 0.6   # seconds both eyes squeezed shut = cancel (no key fired)


# --- landmark metrics (pure helpers, unit-tested on synthetic faces) ---------
def face_width(face: Sequence[Point]) -> float:
    """Cheek-to-cheek distance in pixels (0.0 for degenerate landmarks)."""
    if len(face) <= CHEEK_IMG_RIGHT:
        return 0.0
    return dist(face[CHEEK_IMG_LEFT], face[CHEEK_IMG_RIGHT])


def mouth_height_ratio(face: Sequence[Point]) -> float:
    """Inner-lip distance / face width: mouth openness independent of distance."""
    width = face_width(face)
    if width <= 0:
        return 0.0
    return dist(face[MOUTH_INNER_TOP], face[MOUTH_INNER_BOTTOM]) / width


def eye_aspect_ratios(face: Sequence[Point]) -> tuple[float, float]:
    """Raw (left, right) eye aspect ratios; +inf for a degenerate eye."""
    return ear(face, L_EYE), ear(face, R_EYE)


def segment_index(yaw: float, count: int, half_range: float) -> int:
    """Yaw offset (face widths from neutral) -> segment 0..count-1.

    -half_range..+half_range maps onto the whole list; outside it clamps, so
    turning further never wraps or leaves the wheel.
    """
    if count <= 1 or half_range <= 0:
        return 0
    norm = max(-1.0, min(1.0, yaw / half_range))
    return min(count - 1, int((norm + 1.0) / 2.0 * count))


@dataclass(frozen=True)
class WheelState:
    """Snapshot for the overlay: the configured keys and the highlighted one."""
    keys: tuple[str, ...]
    selected: int
    active: bool = True

    @property
    def selected_key(self) -> str:
        return self.keys[self.selected]


class FaceWheel:
    """Wink + open mouth arms the wheel; yaw selects; swapped wink confirms."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.keys = tuple(cfg.face_wheel_keys)
        self.head = HeadTracker()
        self.base_l, self.base_r = EyeBaseline(), EyeBaseline()
        self.arm = Hold(cfg.wheel_hold)
        self.confirm = Hold(cfg.wheel_confirm_hold)
        self.cancel = Hold(WHEEL_CANCEL_HOLD)
        self.active = False
        self.active_eye: str | None = None   # subject eye closed to activate
        self.selected = len(self.keys) // 2
        self.cooldown = False                # needs both eyes open before re-arming
        self.activation_pose = False         # wink+mouth held on the latest frame
        self.suppress_face = False           # air mode drops HeadMouse output then
        self.metrics: dict[str, float] = {}

    # --- state ---------------------------------------------------------------
    @property
    def state(self) -> WheelState | None:
        return WheelState(self.keys, self.selected) if self.active else None

    def reset(self) -> None:
        """Exit without firing (pause / finish). Learned baselines are kept."""
        self.active, self.active_eye, self.cooldown = False, None, False
        self.activation_pose = self.suppress_face = False
        self.arm.reset()
        self.confirm.reset()
        self.cancel.reset()

    def _exit(self, cooldown: bool) -> None:
        self.active, self.active_eye = False, None
        self.arm.reset()
        self.confirm.reset()
        self.cancel.reset()
        self.cooldown = cooldown

    # --- main entry ------------------------------------------------------------
    def update(self, face: Sequence[Point] | None, t: float,
               yaw: float | None = None) -> list[Command]:
        """One frame -> [] or [Tap(key)] on a confirmed selection.

        `yaw` optionally supplies the caller's already-calibrated head yaw
        (air mode reuses HeadMouse's tracker); otherwise our own tracker runs.
        """
        self.suppress_face = False
        if not face:
            self.head.update(None, t)
            self._exit(cooldown=False)
            self.activation_pose = False
            self.metrics = {}
            return []
        if len(face) < FACE_POINTS:
            raise ValueError(f"expected >= {FACE_POINTS} face landmarks, got {len(face)}")
        c = self.cfg
        ear_l, ear_r = eye_aspect_ratios(face)
        bl, br = self.base_l.update(ear_l), self.base_r.update(ear_r)
        rel_l = ear_l / bl if bl > 0 and math.isfinite(ear_l) else 1.0
        rel_r = ear_r / br if br > 0 and math.isfinite(ear_r) else 1.0
        mouth_ratio = mouth_height_ratio(face)
        mouth_open = mar(face) > c.mar and mouth_ratio > MOUTH_OPEN_RATIO
        self.metrics = {"ear_l": rel_l, "ear_r": rel_r, "mar": mar(face),
                        "mouth_ratio": mouth_ratio}
        closed_l, closed_r = rel_l < c.wink_ratio, rel_r < c.wink_ratio
        open_l, open_r = rel_l > c.wink_open, rel_r > c.wink_open

        off = self.head.update(face, t)
        yaw_val = yaw if yaw is not None else (off[0] if off is not None else 0.0)

        self.activation_pose = mouth_open and ((closed_l and open_r) or (closed_r and open_l))
        if self.cooldown:
            if open_l and open_r:
                self.cooldown = False
            self.arm.reset()
            self.suppress_face = self.activation_pose
            return []

        if not self.active:
            self.suppress_face = self.activation_pose
            if self.arm.update(self.activation_pose, t):
                self.active = True
                self.active_eye = "left" if closed_l else "right"
                self.selected = segment_index(yaw_val, len(self.keys), c.head_range_x)
                self.confirm.reset()
                self.cancel.reset()
                self.suppress_face = True
            return []

        # active: yaw (re)selects, swapped wink confirms, both-squeeze cancels
        self.suppress_face = True
        self.selected = segment_index(yaw_val, len(self.keys), c.head_range_x)
        if self.active_eye == "left":
            confirm_pose = closed_r and open_l
        else:
            confirm_pose = closed_l and open_r
        if self.confirm.update(confirm_pose, t):
            key = self.keys[self.selected]
            self._exit(cooldown=True)
            return [Tap(key)]
        if self.cancel.update(closed_l and closed_r, t):
            self._exit(cooldown=True)
        return []
