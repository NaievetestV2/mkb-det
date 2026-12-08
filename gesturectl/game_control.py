"""Game mode and gamepad mode (user-requested extension; not in the report).

Made for Minecraft-like browser games (EaglercraftX, mcraft.fun), but every
binding is configurable (config.py, game_keymap.py).

game mode (keyboard + mouse):
* Face  - look around. Turning the head is a joystick for the camera: the
  further from straight ahead, the faster the view turns (relative mouse motion,
  which is what pointer-locked browser games read). Straight ahead = still.
* Left hand  - movement. In the walk pose (open hand) the hand itself is a
  joystick: move it up/down/left/right from where the pose started -> W/S/A/D.
  Other poses: sprint/sneak walking, inventory, camera view, pause menu, chat.
* Right hand - actions: fist = attack/mine (held), point = use/place, V = jump,
  pinky = drop, hotbar scrolling, pick block.

gamepad mode (backup): the same body mapping drives a virtual Xbox 360 pad:
left hand = left stick, face = right stick, poses = buttons and triggers.

Safety: everything held is released when a hand leaves the image, on pause and
on exit (pipeline -> finish(), executor -> safe_stop()).
"""
from __future__ import annotations

import math
from typing import Sequence

from .commands import (Command, KeyDown, KeyUp, MouseDown, MouseUp, MoveBy, PadUpdate, Scroll,
                       Tap)
from .config import Config
from .detector import AirObservation
from .game_keymap import action_keys, pad_buttons
from .gamepad import NEUTRAL, PadState
from .geometry import NOSE_TIP, Point
from .hand_pose import classify_pose
from .timing import Debouncer

PALM = (0, 5, 9, 13, 17)          # wrist + knuckles: steadier than any fingertip
WALK_ACTIONS = ("walk", "sprint", "sneak", "stick")


class PoseAction:
    """A hand's pose -> its action, once the pose has been held `hold` seconds."""

    def __init__(self, keymap: dict[str, str], hold: float, stable_frames: int):
        self.keymap, self.hold = keymap, hold
        self.debounce: Debouncer[str | None] = Debouncer(None, stable_frames)
        self.pose: str | None = None
        self.since = 0.0
        self.active = "rest"

    def update(self, raw: str | None, t: float) -> tuple[str, bool]:
        """Returns (active action, True on the frame it became active)."""
        if raw is None:                   # hand gone: let go at once, no debounce
            self.debounce.force(None)
        pose = self.debounce.update(raw)
        if pose != self.pose:
            self.pose, self.since, self.active = pose, t, "rest"
        action = self.keymap.get(pose, "rest") if pose else "rest"
        if self.active == "rest" and action != "rest" and t - self.since >= self.hold:
            self.active = action
            return action, True
        return self.active, False

    def reset(self) -> None:
        self.debounce.force(None)
        self.pose, self.active = None, "rest"


class HandStick:
    """Palm position relative to where the walk pose started, in image heights.

    x is mirrored (as the user sees the preview): + = right, + y = down.
    """

    def __init__(self) -> None:
        self.anchor: tuple[float, float] | None = None
        self.offset = (0.0, 0.0)

    def update(self, p: Sequence[Point] | None, size: tuple[int, int], active: bool
               ) -> tuple[float, float]:
        if not active or not p:
            self.anchor, self.offset = None, (0.0, 0.0)
            return self.offset
        w, h = size
        cx = sum(p[i][0] for i in PALM) / len(PALM)
        cy = sum(p[i][1] for i in PALM) / len(PALM)
        pos = ((w - cx) / h, cy / h)
        if self.anchor is None:
            self.anchor = pos
        self.offset = (pos[0] - self.anchor[0], pos[1] - self.anchor[1])
        return self.offset


def stick_vector(offset: tuple[float, float], deadzone: float, full: float
                 ) -> tuple[float, float]:
    """Radial dead zone, then linear up to `full`; result inside the unit circle."""
    mag = math.hypot(*offset)
    if mag <= deadzone:
        return 0.0, 0.0
    scaled = min(1.0, (mag - deadzone) / (full - deadzone))
    return offset[0] / mag * scaled, offset[1] / mag * scaled


class FaceStick:
    """Head turn -> look joystick in -1..1 (x + = right, y + = down)."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.neutral: tuple[float, float] | None = None
        self.value = (0.0, 0.0)

    def recalibrate(self) -> None:
        self.neutral = None

    def _axis(self, off: float) -> float:
        c = self.cfg
        m = abs(off)
        if m <= c.look_deadzone:
            return 0.0
        v = min(1.0, (m - c.look_deadzone) / (c.look_range - c.look_deadzone)) ** c.look_curve
        return math.copysign(v, off)

    def update(self, face: Sequence[Point] | None, size: tuple[int, int]) -> tuple[float, float]:
        if not face:
            self.value = (0.0, 0.0)
            return self.value
        nose = (face[NOSE_TIP][0] / size[0], face[NOSE_TIP][1] / size[1])
        if self.neutral is None:
            self.neutral = nose
        # unmirrored camera: the user turning right moves the nose to smaller x
        x = self._axis(-(nose[0] - self.neutral[0]))
        y = self._axis(nose[1] - self.neutral[1])
        self.value = (x, -y if self.cfg.look_invert_y else y)
        return self.value


class _TwoHandBase:
    left_map: dict[str, str]
    right_map: dict[str, str]

    def __init__(self, cfg: Config, left_map: dict[str, str], right_map: dict[str, str]):
        self.cfg = cfg
        self.left = PoseAction(left_map, cfg.pose_hold, cfg.stable_frames)
        self.right = PoseAction(right_map, cfg.pose_hold, cfg.stable_frames)
        self.stick = HandStick()
        self.look = FaceStick(cfg)
        self.last_t: float | None = None

    def recalibrate(self) -> None:
        self.look.recalibrate()

    def _dt(self, t: float) -> float:
        dt = 0.0 if self.last_t is None else min(max(t - self.last_t, 0.0), 0.1)
        self.last_t = t
        return dt

    def _hands(self, obs: AirObservation, t: float):
        lp, rp = obs.hands.get("left"), obs.hands.get("right")
        la, ledge = self.left.update(classify_pose(lp, self.cfg.thumb_out) if lp else None, t)
        ra, redge = self.right.update(classify_pose(rp, self.cfg.thumb_out) if rp else None, t)
        return lp, (la, ledge), (ra, redge)

    @property
    def gesture(self) -> str:
        return f"left {self.left.pose or '-'} | right {self.right.pose or '-'}"


class GameControl(_TwoHandBase):
    """Keyboard + mouse output."""

    def __init__(self, cfg: Config):
        super().__init__(cfg, cfg.game_left_poses, cfg.game_right_poses)
        self.keys: list[str] = []         # keys this controller holds down
        self.buttons: list[str] = []      # mouse buttons this controller holds down
        self._acc = [0.0, 0.0]            # sub-pixel remainder of the look motion
        self.walk_held: set[str] = set()

    def _walk_keys(self, offset: tuple[float, float]) -> list[str]:
        """W/A/S/D per axis, with hysteresis so a hand near the edge does not flicker."""
        fwd, left, back, right = self.cfg.walk_keys
        dz = self.cfg.walk_deadzone
        out = []
        for key, value in ((fwd, -offset[1]), (back, offset[1]), (left, -offset[0]),
                           (right, offset[0])):
            limit = dz * 0.7 if key in self.walk_held else dz
            if value > limit:
                out.append(key)
        self.walk_held = set(out)
        return out

    def update(self, obs: AirObservation | None, size: tuple[int, int], t: float) -> list[Command]:
        obs = obs or AirObservation()
        dt = self._dt(t)
        out: list[Command] = []

        lx, ly = self.look.update(obs.face, size)
        for i, v in enumerate((lx, ly)):
            self._acc[i] += v * self.cfg.look_speed * dt
        dx, dy = int(self._acc[0]), int(self._acc[1])     # truncate toward zero, keep the rest
        self._acc[0] -= dx
        self._acc[1] -= dy
        if dx or dy:
            out.append(MoveBy(dx, dy))
        if obs.face is None:
            self._acc = [0.0, 0.0]

        lp, (la, ledge), (ra, redge) = self._hands(obs, t)
        offset = self.stick.update(lp, size, la in WALK_ACTIONS)
        want_keys: list[str] = []
        want_buttons: list[str] = []
        for action, edge in ((la, ledge), (ra, redge)):
            if action in WALK_ACTIONS:
                want_keys += self._walk_keys(offset)
                if action == "sprint":
                    want_keys.append(self.cfg.sprint_key)
                elif action == "sneak":
                    want_keys.append(self.cfg.sneak_key)
            elif action.startswith("key:"):
                want_keys += action_keys(action)
            elif action.startswith("mouse:"):
                want_buttons.append(action[6:])
            elif edge and action.startswith("tap:"):
                out.append(Tap(action[4:]))
            elif edge and action.startswith("scroll:"):
                out.append(Scroll(1 if action == "scroll:up" else -1))
        if la not in WALK_ACTIONS:
            self.walk_held = set()

        want_keys = list(dict.fromkeys(want_keys))           # de-duplicate, keep order
        out += [KeyUp(k) for k in reversed(self.keys) if k not in want_keys]
        out += [MouseUp(b) for b in reversed(self.buttons) if b not in want_buttons]
        out += [KeyDown(k) for k in want_keys if k not in self.keys]
        out += [MouseDown(b) for b in want_buttons if b not in self.buttons]
        self.keys, self.buttons = want_keys, want_buttons
        return out

    def finish(self) -> list[Command]:
        out: list[Command] = [KeyUp(k) for k in reversed(self.keys)]
        out += [MouseUp(b) for b in reversed(self.buttons)]
        self.keys, self.buttons, self.walk_held = [], [], set()
        self.left.reset()
        self.right.reset()
        self.stick.update(None, (1, 1), False)
        self._acc = [0.0, 0.0]
        self.last_t = None
        return out

    def status(self) -> list[str]:
        held = self.keys + [f"mouse {b}" for b in self.buttons]
        return [f"mode: game   look x {self.look.value[0]:+.2f} y {self.look.value[1]:+.2f}",
                f"left: {self.left.pose or '-'} -> {self.left.active}   "
                f"right: {self.right.pose or '-'} -> {self.right.active}",
                f"walk offset x {self.stick.offset[0]:+.2f} y {self.stick.offset[1]:+.2f}"
                f" (dead zone {self.cfg.walk_deadzone:.2f})",
                "HELD: " + (" + ".join(held) if held else "-")]


class GamepadControl(_TwoHandBase):
    """Virtual Xbox 360 pad output: one PadUpdate per frame."""

    def __init__(self, cfg: Config):
        super().__init__(cfg, cfg.pad_left_poses, cfg.pad_right_poses)
        self.state = NEUTRAL

    def update(self, obs: AirObservation | None, size: tuple[int, int], t: float) -> list[Command]:
        obs = obs or AirObservation()
        self._dt(t)
        rx, ry = self.look.update(obs.face, size)
        lp, (la, _), (ra, _) = self._hands(obs, t)
        offset = self.stick.update(lp, size, la in WALK_ACTIONS)
        lx, ly = stick_vector(offset, self.cfg.walk_deadzone, self.cfg.walk_range)
        buttons: set[str] = set()
        for action in (la, ra):
            if action == "sprint":
                buttons.add("ls")
            elif action.startswith("pad:"):
                buttons.update(pad_buttons(action))
        self.state = PadState(lx, ly, rx, ry, frozenset(buttons))
        return [PadUpdate(self.state)]

    def finish(self) -> list[Command]:
        self.left.reset()
        self.right.reset()
        self.stick.update(None, (1, 1), False)
        self.last_t = None
        self.state = NEUTRAL
        return [PadUpdate(NEUTRAL)]

    def status(self) -> list[str]:
        s = self.state
        return [f"mode: gamepad   L ({s.lx:+.2f},{s.ly:+.2f})   R ({s.rx:+.2f},{s.ry:+.2f})",
                f"left: {self.left.pose or '-'} -> {self.left.active}   "
                f"right: {self.right.pose or '-'} -> {self.right.active}",
                "BUTTONS: " + (" ".join(sorted(s.buttons)) or "-")]
