"""Game mode and gamepad mode (user-requested extension; not in the report).

Made for Minecraft-like browser games (EaglercraftX, mcraft.fun), but every
binding is configurable (config.py, game_keymap.py).

game mode (keyboard + mouse):
* Face  - look around, like face mode's cursor: the view follows the head
  (turn a little = the view turns a little and stays there; turn back = it comes
  back), with no dead zone. Past the edge of the range (look_range, about 21
  degrees) it keeps turning, faster the further you turn, so you can turn
  around. Up/down has its own range: a nod changes the measure about 3x less
  than a turn (tools/check_head_signal.py). Jitter smaller than look_deadzone is
  taken up as slack. The motion is spread into small steady moves at 120 per
  second between camera frames (output.MotionPump): games need continuous input.
  Head direction is measured against the face itself (head.py), so leaning or
  sitting back does not turn the view; straight ahead is calibrated during the
  first still frames (F9 again).
* Left hand  - walking. Where the left hand is, measured from the face in face
  widths, compared with its rest place (learnt when the hand first appears):
  up/down/left/right of it -> W/S/A/D. Any left-hand pose walks; fist = sprint,
  index = sneak; a few poses are menu keys (inventory, camera view, pause, chat).
* Right hand - actions: fist = attack/mine (held), point = use/place, V = jump...

gamepad mode ("imaginary controller"): hold your hands as if holding a pad.
* Thumbs are the sticks: move a thumb from where it rests -> that stick.
* Bending an index finger further than at rest -> that analogue trigger;
  straightening it -> the bumper.
* Lifting a finger off the grip -> a button (right middle = A, right pinky = B,
  left middle = X, left pinky = Y); an open hand = Start / Back.
* The face does nothing.

Everything held is released when a hand leaves the image, on pause and on exit.
"""
from __future__ import annotations

import math
from statistics import median
from typing import Sequence

from .commands import (Command, KeyDown, KeyUp, LookVelocity, MouseDown, MouseUp, PadUpdate,
                       Scroll, Tap)
from .config import Config
from .detector import AirObservation, face_width
from .game_keymap import action_keys
from .gamepad import NEUTRAL, PadState
from .geometry import Point
from .hand_pose import PoseTracker
from .head import HeadTracker

PALM = (0, 5, 9, 13, 17)          # wrist + knuckles: steadier than any fingertip
WALK_ACTIONS = ("walk", "sprint", "sneak")
REST_FRAMES = 8                   # frames averaged to learn a rest position
REST_GIVE_UP = 45                 # gamepad only: frames after which the rest so far is used
                                  # anyway (BodyStick has no give-up - see its update)
REST_SLACK = 0.10                 # face widths: a BodyStick frame this far from the rest
                                  # samples starts the count again (the hand was moving)
PAD_REST_SLACK = 0.04             # hand sizes: the same for a gamepad thumb
PAD_CURL_SLACK = 15.0             # degrees of index curl: the same for the trigger's rest


def palm_centre(p: Sequence[Point]) -> Point:
    return (sum(p[i][0] for i in PALM) / len(PALM), sum(p[i][1] for i in PALM) / len(PALM))


class PoseAction:
    """A hand's (already steadied) pose -> its action.

    Walking actions start at once; the others only after the pose has been held
    `hold` seconds, so passing through a pose on the way to another does nothing.
    """

    def __init__(self, keymap: dict[str, str], hold: float, default: str = "rest"):
        self.keymap, self.hold, self.default = keymap, hold, default
        self.pose: str | None = None
        self.since = 0.0
        self.active = "rest"

    def action(self, pose: str | None) -> str:
        return self.keymap.get(pose, self.default) if pose else "rest"

    def update(self, pose: str | None, t: float) -> tuple[str, bool]:
        """Returns (active action, True on the frame it became active)."""
        action = self.action(pose)
        if pose != self.pose:
            self.pose, self.since, self.active = pose, t, "rest"
            if action in WALK_ACTIONS:
                self.active = action
                return action, True
        if self.active == "rest" and action != "rest" and t - self.since >= self.hold:
            self.active = action
            return action, True
        return self.active, False

    def reset(self) -> None:
        self.pose, self.active = None, "rest"


class BodyStick:
    """Left hand position relative to the face, minus its learnt rest place.

    Units are face widths, so it works the same at 30 cm and at 2 m, and moving
    the whole body does not count. x + = the user's right, y + = down.
    """

    def __init__(self) -> None:
        self.rest: Point | None = None
        self.samples: list[Point] = []
        self.ref: tuple[float, float, float] | None = None     # nose x, nose y, face width
        self.offset = (0.0, 0.0)

    def recalibrate(self) -> None:
        self.rest, self.samples = None, []

    def update(self, p: Sequence[Point] | None, face: Sequence[Point] | None,
               active: bool) -> Point:
        if face:
            self.ref = (face[1][0], face[1][1], face_width(face) or 1.0)
        if not active or not p or self.ref is None:
            self.offset = (0.0, 0.0)
            return self.offset
        nx, ny, fw = self.ref
        cx, cy = palm_centre(p)
        pos = ((nx - cx) / fw, (cy - ny) / fw)          # unmirrored image: user's right = image left
        if self.rest is None:
            if self.samples:                            # only steady frames count as the rest
                mx = median(s[0] for s in self.samples)
                my = median(s[1] for s in self.samples)
                if abs(pos[0] - mx) > REST_SLACK or abs(pos[1] - my) > REST_SLACK:
                    self.samples = []
            self.samples.append(pos)
            if len(self.samples) < REST_FRAMES:
                # No give-up here (unlike HeadTracker/PadHand): measured, a hand raised
                # already sweeping up/down latched its rest mid-sweep from the single
                # sample the reset had just kept, and every later sweep extreme read as
                # full forward/back ("walking got worse", play5). A sweep's turning
                # point holds still for ~3 frames - never REST_FRAMES - so waiting for a
                # real still stretch is the only safe learn; the status line says
                # "learning rest place" until then.
                self.offset = (0.0, 0.0)
                return self.offset
            self.rest = (median(s[0] for s in self.samples), median(s[1] for s in self.samples))
        self.offset = (pos[0] - self.rest[0], pos[1] - self.rest[1])
        return self.offset


def stick_vector(offset: tuple[float, float], deadzone: float, full: float
                 ) -> tuple[float, float]:
    """Radial dead zone, then linear up to `full`; result inside the unit circle."""
    mag = math.hypot(*offset)
    if mag <= deadzone:
        return 0.0, 0.0
    scaled = min(1.0, (mag - deadzone) / (full - deadzone))
    return offset[0] / mag * scaled, offset[1] / mag * scaled


LOOK_FACE_GAP = 1.0    # seconds a face may vanish (a blink, a hand crossing the face on
                       # its way up) without HeadLook forgetting the head position;
                       # longer = gone for good. Slew makes the return smooth anyway.
LOOK_SLEW = 0.05       # face widths per frame the head position may move. A face coming
                       # back can read 0.2+ fw from where it vanished (measured: single
                       # frame teleports up to 1.68 fw), and moving there in one frame
                       # kicked the view into a full-speed spin burst; real head turns
                       # ramp in over a few frames instead.
LOOK_DRIFT_TAU = 90.0  # seconds for the neutral to follow a posture that keeps changing.
                       # Sitting still is not still over a session: the head sank ~0.1
                       # face widths over 15 minutes of play (measured) - more than the
                       # whole up range - so a neutral taken at the start left the view
                       # on the ground and "up" unreachable by the end. At this tau the
                       # sink rate (0.1 fw / 15 min) settles the offset at ~0.01 fw.
LOOK_DRIFT_WARMUP = 30.0   # seconds after calibration during which the neutral is left
                       # alone: the first frames are exactly where the neutral came from,
                       # and following them would undo the calibration (measured: a 1 s
                       # turn came out 5% short with no warm-up).
LOOK_RECENTRE_TAU = 2.0    # seconds for the view to return to exact centre once the head
                       # itself is back at the neutral. The slack ratchets `held` to a stop
                       # look_deadzone short of the offset it chased, so without this the
                       # view parked deadzone/range of a full range off-centre (measured
                       # play5: 0.03/0.07 = 43% of the up/down range, ~111 px) while the
                       # head sat at neutral, creeping back only via the 90 s drift.


class HeadLook:
    """Head direction -> game view, the way face mode's cursor follows the nose.

    update() returns (dx, dy, vx, vy): how far the view moves this frame to follow
    the head (pixels), and the speed of continuous turning past the range edge
    (pixels per second). x + = right, y + = down.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.head = HeadTracker()
        self.held: list[float] | None = None      # head position after the slack
        self.pos = (0.0, 0.0)                     # where following has put the view (pixels)
        self.value = (0.0, 0.0)                   # head turn in ranges: +-1 = edge
        self.lost_at: float | None = None         # when the face last disappeared
        self._last_t: float | None = None
        self._neutral_at: float | None = None     # when the neutral was learnt (drift warm-up)

    @property
    def calibrating(self) -> bool:
        return self.head.calibrating

    def recalibrate(self) -> None:
        self.head.recalibrate()
        self.held, self.lost_at, self._last_t = None, None, None
        self._neutral_at = None

    def update(self, face: Sequence[Point] | None, t: float) -> tuple[float, float, float, float]:
        c = self.cfg
        dt = 0.5 if self._last_t is None else min(max(t - self._last_t, 0.0), 0.5)
        self._last_t = t
        off = self.head.update(face, t)
        if off is None:                           # no face / calibrating: stop, no jump later
            if self.head.calibrating:
                self.held, self.value, self.lost_at = None, (0.0, 0.0), None
                self._neutral_at = None
            elif self.lost_at is None:
                self.lost_at = t                  # brief dropout: freeze, keep the slack
            elif t - self.lost_at > LOOK_FACE_GAP:
                self.held, self.value = None, (0.0, 0.0)   # gone for good: re-anchor on return
            return 0.0, 0.0, 0.0, 0.0
        if self._neutral_at is None:
            self._neutral_at = t                  # the neutral exists from this frame on
        off = self._drift(off, t, dt)
        returning = self.lost_at is not None      # first frame back after a brief dropout
        self.lost_at = None
        first = self.held is None
        if first:
            self.held = list(off)
        else:
            for i in (0, 1):                      # slack: small back-and-forth does nothing
                want = self.held[i]
                if off[i] - want > c.look_deadzone:
                    want = off[i] - c.look_deadzone
                elif want - off[i] > c.look_deadzone:
                    want = off[i] + c.look_deadzone
                step = want - self.held[i]
                if abs(step) > LOOK_SLEW:         # ramp, never jump: no whip after a dropout
                    want = self.held[i] + math.copysign(LOOK_SLEW, step)
                self.held[i] = want
                if abs(off[i]) <= c.look_deadzone:
                    # head back at the neutral: pull the parked slack position to centre
                    # (exponential, so a quick pass through neutral barely moves it)
                    self.held[i] *= math.exp(-dt / LOOK_RECENTRE_TAU)
        u = self.held[0] / c.look_range
        v = self.held[1] / c.look_range_y * (-1 if c.look_invert_y else 1)
        self.value = (u, v)
        pos = (max(-1.0, min(1.0, u)) * c.look_follow, max(-1.0, min(1.0, v)) * c.look_follow)
        vx, vy = (math.copysign(min(1.0, max(0.0, abs(a) - 1) / c.look_edge) ** c.look_curve, a)
                  * c.look_speed for a in (u, v))
        if first or returning:
            # a face coming (back) starts from where the view already is: no jump, and
            # the kept slack means a dropout cannot switch the dead zone off every frame
            self.pos = pos
            return 0.0, 0.0, vx, vy
        dx, dy = pos[0] - self.pos[0], pos[1] - self.pos[1]
        self.pos = pos
        return dx, dy, vx, vy

    def _drift(self, off: tuple[float, float], t: float, dt: float) -> tuple[float, float]:
        """Let the neutral follow a posture that keeps changing, so the view does not
        drift away for the rest of the session (measured: the head sinks ~0.1 face
        widths over 15 minutes of play, which is more than the whole up range).

        Three guards, each measured to matter:
        * not during LOOK_DRIFT_WARMUP after calibration - the pose the neutral was
          learnt from is exactly the one being seen, so following it undoes the
          calibration (a 1 s turn came out 5% short without this);
        * only while the head is *inside* the ranges: a turn held past the edge is a
          deliberate, continuous rotation and must keep its neutral (following it
          would stop the rotation);
        * `held` is decayed by the same factor as the offset, or the slack dead zone
          would keep the view parked where the old posture put it.
        """
        if self._neutral_at is None or t - self._neutral_at < LOOK_DRIFT_WARMUP:
            return off                            # fresh neutral: leave it alone
        if abs(self.value[0]) >= 1.0 or abs(self.value[1]) >= 1.0:
            return off                            # deliberately turning: leave it alone
        neutral = self.head.neutral
        if neutral is None:
            return off
        f = min(1.0, dt / LOOK_DRIFT_TAU)
        if f <= 0.0:
            return off
        # off is already the offset from the neutral, so the neutral walks f of the way
        # towards the pose (neutral + off) and the offset shrinks by that same fraction
        self.head.neutral = (neutral[0] + off[0] * f, neutral[1] + off[1] * f)
        self.head.value = (off[0] * (1.0 - f), off[1] * (1.0 - f))
        if self.held is not None:
            self.held = [h * (1.0 - f) for h in self.held]
        return self.head.value


class GameControl:
    """Keyboard + mouse output."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.left = PoseAction(cfg.game_left_poses, cfg.pose_hold, default="walk")
        self.right = PoseAction(cfg.game_right_poses, cfg.pose_hold)
        self.left_pose, self.right_pose = PoseTracker(cfg.thumb_out), PoseTracker(cfg.thumb_out)
        self.stick = BodyStick()
        self.look = HeadLook(cfg)
        self.keys: list[str] = []         # keys this controller holds down
        self.buttons: list[str] = []      # mouse buttons this controller holds down
        self.velocity = (0.0, 0.0)        # continuous turn speed sent last (pixels per second)
        self.walk_held: set[str] = set()

    def recalibrate(self) -> None:
        self.look.recalibrate()
        self.stick.recalibrate()

    @property
    def gesture(self) -> str:
        return f"left {self.left.pose or '-'} | right {self.right.pose or '-'}"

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
        dx, dy, vx, vy = self.look.update(obs.face, t)
        self.velocity = (vx, vy)
        out: list[Command] = [LookVelocity(vx, vy, dx, dy)]   # every frame: keeps the pump alive

        lp, rp = obs.hands.get("left"), obs.hands.get("right")
        la, ledge = self.left.update(self.left_pose.update(lp, obs.world.get("left")), t)
        ra, redge = self.right.update(self.right_pose.update(rp, obs.world.get("right")), t)
        offset = self.stick.update(lp, obs.face, la in WALK_ACTIONS)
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
        out: list[Command] = [LookVelocity(0.0, 0.0)]
        out += [KeyUp(k) for k in reversed(self.keys)]
        out += [MouseUp(b) for b in reversed(self.buttons)]
        self.keys, self.buttons, self.walk_held = [], [], set()
        self.velocity = (0.0, 0.0)
        self.left.reset()
        self.right.reset()
        self.left_pose.reset()
        self.right_pose.reset()
        return out

    def status(self) -> list[str]:
        held = self.keys + [f"mouse {b}" for b in self.buttons]
        # the three states are mutually exclusive so "why did turning stop?" is readable
        # at a glance: no face yet, face lost, or face present but not moved
        if self.look.calibrating:
            look = "CALIBRATING - look at your game and hold still"
        elif self.look.lost_at is not None:
            look = "FACE LOST - view frozen until the face comes back"
        else:
            look = (f"look x {self.look.value[0]:+.2f} y {self.look.value[1]:+.2f} "
                    f"(+-1 = edge, turns past it)")
        rest = "learning rest place" if self.stick.rest is None else (
            f"offset x {self.stick.offset[0]:+.2f} y {self.stick.offset[1]:+.2f}")
        return [f"mode: game   {look}",
                f"left: {self.left.pose or '-'} -> {self.left.active}   "
                f"right: {self.right.pose or '-'} -> {self.right.active}",
                f"walk {rest} (dead zone {self.cfg.walk_deadzone:.2f} face widths)",
                "HELD: " + (" + ".join(held) if held else "-")]


# --- gamepad: imaginary controller ----------------------------------------------------------
class PadHand:
    """One hand on the imaginary controller: thumb -> stick, index -> trigger/bumper,
    lifted fingers -> buttons. Rest positions are learnt from the first frames."""

    def __init__(self, cfg: Config, fingers: dict[str, str]):
        self.cfg, self.fingers = cfg, fingers
        self.pose = PoseTracker(cfg.thumb_out)
        self.samples: list[tuple[float, float, float]] = []
        self.seen = 0                           # frames seen while learning the rest
        self.rest: tuple[float, float, float] | None = None   # thumb x, thumb y, index curl
        self.stick = (0.0, 0.0)
        self.trigger = 0.0
        self.buttons: set[str] = set()
        self.thumb_raw: tuple[float, float] | None = None     # thumb vs index knuckle, no rest yet

    def recalibrate(self) -> None:
        self.samples, self.seen, self.rest = [], 0, None
        self.thumb_raw = None

    @staticmethod
    def thumb(p: Sequence[Point]) -> Point:
        """Thumb tip relative to the index knuckle, in hand sizes (image axes)."""
        size = max(math.dist(p[0], p[9]), math.dist(p[5], p[17])) or 1.0
        return ((p[4][0] - p[5][0]) / size, (p[4][1] - p[5][1]) / size)

    def update(self, p: Sequence[Point] | None, w=None) -> None:
        self.stick, self.trigger, self.buttons = (0.0, 0.0), 0.0, set()
        self.pose.update(p, w)
        if not p:
            self.thumb_raw = None
            return
        tx, ty = self.thumb(p)
        curl = self.pose.curls.get("index", 0.0)
        self.thumb_raw = (tx, ty)
        if self.rest is None:
            self.seen += 1
            if self.samples:                    # only steady frames count as the rest: a rest
                mx = median(s[0] for s in self.samples)     # learnt mid-motion makes the stick
                my = median(s[1] for s in self.samples)     # drift and the trigger half-pressed
                mc = median(s[2] for s in self.samples)
                if (abs(tx - mx) > PAD_REST_SLACK or abs(ty - my) > PAD_REST_SLACK
                        or abs(curl - mc) > PAD_CURL_SLACK):
                    self.samples = []
            self.samples.append((tx, ty, curl))
            if len(self.samples) < REST_FRAMES and self.seen < REST_GIVE_UP:
                return
            self.rest = tuple(median(s[i] for s in self.samples) for i in range(3))  # type: ignore[assignment]
        c, (rx, ry, rc) = self.cfg, self.rest
        # unmirrored camera: thumb moving to the user's right = image left
        self.stick = stick_vector((-(tx - rx), ty - ry), c.stick_deadzone, c.stick_range)
        state = self.pose.state                       # thumb, index, middle, ring, pinky
        if "index" in self.pose.curls:
            bend = curl - rc
            self.trigger = max(0.0, min(1.0, (bend - 10.0) / c.trigger_range))
            straightened = bend < -35.0
        else:                                          # no 3D points: index state only
            straightened = False
            self.trigger = 0.0 if state[1] else 1.0
        if all(state[1:]):
            if "open" in self.fingers:
                self.buttons.add(self.fingers["open"])
            self.trigger = 0.0
            return
        for i, finger in ((2, "middle"), (3, "ring"), (4, "pinky")):
            if state[i] and finger in self.fingers:
                self.buttons.add(self.fingers[finger])
        if straightened and "index" in self.fingers:
            self.buttons.add(self.fingers["index"])


class GamepadControl:
    """Virtual Xbox 360 pad output: one PadUpdate per frame."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.left = PadHand(cfg, cfg.pad_left_fingers)
        self.right = PadHand(cfg, cfg.pad_right_fingers)
        self.state = NEUTRAL

    @property
    def gesture(self) -> str:
        return f"left {self.left.pose.pose or '-'} | right {self.right.pose.pose or '-'}"

    def recalibrate(self) -> None:
        self.left.recalibrate()
        self.right.recalibrate()

    def update(self, obs: AirObservation | None, size: tuple[int, int], t: float) -> list[Command]:
        obs = obs or AirObservation()
        self.left.update(obs.hands.get("left"), obs.world.get("left"))
        self.right.update(obs.hands.get("right"), obs.world.get("right"))
        self.state = PadState(*self.left.stick, *self.right.stick,
                              frozenset(self.left.buttons | self.right.buttons),
                              lt=self.left.trigger, rt=self.right.trigger)
        return [PadUpdate(self.state)]

    def finish(self) -> list[Command]:
        for h in (self.left, self.right):
            h.pose.reset()
        self.state = NEUTRAL
        return [PadUpdate(NEUTRAL)]

    def status(self) -> list[str]:
        s = self.state
        cal = [n for n, h in (("left", self.left), ("right", self.right)) if h.rest is None]

        def th(h: PadHand) -> str:               # raw thumb: shows whether it is seen moving
            return "-" if h.thumb_raw is None else f"{h.thumb_raw[0]:+.2f},{h.thumb_raw[1]:+.2f}"

        lines = [f"mode: gamepad   L ({s.lx:+.2f},{s.ly:+.2f}) thumb {th(self.left)}   "
                 f"R ({s.rx:+.2f},{s.ry:+.2f}) thumb {th(self.right)}   "
                 f"LT {s.lt:.2f}  RT {s.rt:.2f}",
                 "BUTTONS: " + (" ".join(sorted(s.buttons)) or "-")]
        if cal:
            lines.insert(0, "CALIBRATING " + " + ".join(cal)
                         + " hand: hold the imaginary controller still, thumbs resting")
        return lines
