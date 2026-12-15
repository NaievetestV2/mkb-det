"""Game mode and gamepad mode (user-requested extension; not in the report).

Made for Minecraft-like browser games (EaglercraftX, mcraft.fun), but every
binding is configurable (config.py, game_keymap.py).

game mode (keyboard + mouse):
* Face  - look around, the head as a gamepad stick: near centre (inside
  look_deadzone) the view does not move, leaning the head past it keeps the view
  turning at a rate weighted by the deflection (expo curve), and past look_recenter
  the centre follows the head so a 360 is repeated comfortable pushes. Measured
  against the face itself (head.py), so leaning or sitting back does not turn the
  view; straight ahead is calibrated during the first still frames (F9 again).
* Left hand  - walking. Where the left hand is, measured from the face in face
  widths, compared with its rest place (learnt when the hand first appears):
  up/down/left/right of it -> W/S/A/D. Any left-hand pose walks; fist = sprint,
  index = sneak; a few poses are menu keys (inventory, camera view, pause, chat,
  GUI-cursor toggle, on-screen keyboard). GUI-cursor mode ("gui" pose) steers the
  mouse pointer with the head for inventory/chat/menus - in desktop games and in
  browser ones (EaglercraftX, mcraft.fun) alike, where the pointer is unlocked in
  menus and honest relative motion (uinput on Linux, SendInput/Quartz elsewhere)
  moves it like a real mouse.
* Right hand - actions: fist = attack/mine (held), point = use/place, V = jump...

gamepad mode ("imaginary controller"): hold your hands as if holding a DualSense.
* Thumbs on the sticks: move a thumb from where it rests -> that stick.
* Middle finger pressing into the grip (extra bend) -> LT/RT analogue trigger;
  index pressing harder -> LB/RB bumper.
* Thumb leaves the stick, reaches toward a button quadrant and presses down
  (retracts) -> face buttons (right hand) / D-pad (left hand); an open hand = Start/Back.
* The face does nothing (except assigning hands to people in multiplayer, --players).

Everything held is released when a hand leaves the image, on pause and on exit.
"""
from __future__ import annotations

import math
from statistics import median
from typing import Sequence

from .commands import (Command, KeyDown, KeyUp, LookVelocity, MouseDown, MouseUp, PadUpdate,
                       Scroll, Tap, ToggleKeyboard)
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
REST_GIVE_UP = 45                 # frames after which the rest so far is used anyway;
                                  # BodyStick only accepts a spread-checked still stretch
REST_SLACK = 0.10                 # face widths: a BodyStick frame this far from the rest
                                  # samples starts the count again (the hand was moving)
PAD_REST_SLACK = 0.04             # hand sizes: the same for a gamepad thumb
PAD_CURL_SLACK = 15.0             # degrees of index curl: the same for the trigger's rest
PAD_HEIGHT_SLACK = 0.05           # thumb-height (hand sizes) slack for rest samples
PAD_OFF_SMOOTH = 0.60             # per-frame EMA weight of the thumb offset / height. Real
                                  # recordings: palm-frame jitter ~0.06 hand sizes per frame
                                  # (as big as a whole stick push) - unsmoothed it IS noise.
                                  # 0.45 (was 0.35) settles a push in ~0.4 s at 10 fps instead
                                  # of ~0.8 s - live feel first ("waiting for it to register").
                                  # 0.60 now: a step push reaches 90% in 2.5 frames instead of
                                  # 3.9 (gay.jsonl is ~10 fps, so ~0.25 s vs ~0.39 s - the
                                  # "heavy stick" tester verdict), while the smoothed jitter
                                  # (~0.04 hand sizes) still sits under stick_deadzone 0.06.
PAD_LIFT_UP = 0.18                # |height - rest height| (hand sizes) that means the thumb
                                  # LEFT the stick cap: measured |dh| on real play has median
                                  # 0.02-0.05 (noise) and p90 0.17-0.30 (deliberate lifts).
                                  # The height is the noisiest signal we have (10-40% of real
                                  # frames cross any threshold for a frame or two), so a lift
                                  # only does anything once it has lasted PAD_LIFT_FRAMES and
                                  # every action it can take is set up to be harmless.
PAD_LIFT_DOWN = 0.10              # ...and back onto the pad when it returns inside this
                                  # (hysteresis: one threshold would flicker at the boundary).
PAD_LIFT_FRAMES = 3               # a press needs the thumb to stay up this many updates: a
                                  # stick release is a 1-frame blip, a reach to a button is not
PAD_LIFT_GIVE_UP = 12             # a lift lasting longer than this (~1.2 s at 10 fps) cannot
                                  # be real - the thumb-height baseline has drifted - so the
                                  # rest height is re-learnt from here and the stick comes
                                  # back, instead of leaving it dead ("doesnt go back to
                                  # joystick")
PAD_GAP_FRAMES = 5                # detector blips: MediaPipe drops one hand for 1-2 frames
                                  # constantly and for 5-19 frames at full thumb deflection
                                  # (gay.jsonl live: "drops detection when i go in those
                                  # corners"). Hold the last stick/button output through a
                                  # gap this long instead of stuttering to zero; past it the
                                  # hand is really gone (left the frame, reached for the
                                  # keyboard) and everything releases.
PAD_LAND_MOVE = 0.14              # landing closer than this to the take-off spot (or to the
                                  # stick centre) = the stick simply sprang back and this spot
                                  # becomes the new centre. Farther landings press nothing
                                  # (buttons are pinches now - lab3/lab4); the centre stays.
PAD_LAND_RESWAY = 0.08            # a landing within this of the take-off spot is the same
                                  # spot (deliberate push-and-release spring return)
PAD_RECENTRE_MIN = 25             # min frames between travelled-landing recentres (~2.5 s
                                  # at 10 fps): height noise during a held push must not
                                  # keep zeroing the stick or walking its centre
PAD_RECENTRE_STICK_MIN = 10       # min frames between on-cap recentres
PAD_RECENTRE_SAME_MIN = 50        # min frames between same-spot recentres, and a same-spot
                                  # landing additionally needs a >=5-frame clear lift: a
                                  # 1-3 frame height blip during a held push lands on the
                                  # same spot too, and must not zero the stick
PAD_LAND_STICK = 0.10             # inside this of the centre the thumb is back on the stick
PAD_STICK_Y_GAIN = 1.5            # the palm's wrist->finger axis travels ~0.35 hand sizes
                                  # against ~0.9 across the palm (measured), so y is boosted
                                  # to give both stick axes comparable authority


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
        self.best: list[Point] = []              # longest TRULY still stretch (give-up pool)
        self.seen = 0                            # active frames seen while learning
        self.ref: tuple[float, float, float] | None = None     # nose x, nose y, face width
        self.offset = (0.0, 0.0)

    def recalibrate(self) -> None:
        self.rest, self.samples, self.best, self.seen = None, [], [], 0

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
            self.seen += 1
            if self.samples:                            # only steady frames count as the rest
                mx = median(s[0] for s in self.samples)
                my = median(s[1] for s in self.samples)
                if abs(pos[0] - mx) > REST_SLACK or abs(pos[1] - my) > REST_SLACK:
                    self._remember(self.samples)
                    self.samples = []
            self.samples.append(pos)
            if len(self.samples) >= REST_FRAMES:
                self.rest = (median(s[0] for s in self.samples), median(s[1] for s in self.samples))
            elif self.seen >= REST_GIVE_UP:
                # Give-up, but only onto a TRULY still stretch (see _remember): measured,
                # a hand sweeping up/down pauses at its turning points for ~3-6 frames with
                # 0.15-0.19 fw of travel - those never qualify, so the sweep never latches
                # (play5), while a hand resting with slight jitter learns here instead of
                # never (play12's rushed startup still needs a real pause - status prompts).
                self._remember(self.samples)
                if self.best:
                    self.rest = (median(s[0] for s in self.best), median(s[1] for s in self.best))
                else:
                    self.seen, self.samples = 0, []
            if self.rest is None:
                self.offset = (0.0, 0.0)
                return self.offset
        self.offset = (pos[0] - self.rest[0], pos[1] - self.rest[1])
        return self.offset

    def _remember(self, stretch: list[Point]) -> None:
        """Keep the longest stretch that is genuinely still: >=5 frames spanning <0.06 fw
        per axis. A sweep's turning point drifts through that window (spread 0.15+), so it
        can never become the give-up rest."""
        if len(stretch) < 5 or len(stretch) <= len(self.best):
            return
        if (max(s[0] for s in stretch) - min(s[0] for s in stretch) < 0.06
                and max(s[1] for s in stretch) - min(s[1] for s in stretch) < 0.06):
            self.best = list(stretch)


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
LOOK_SLEW_RATE = 1.5   # face widths per second the (slew-limited) yaw deflection may move.
                       # A face coming back can read 0.2+ fw from where it vanished
                       # (measured: single-frame teleports up to 1.68 fw), and using that
                       # at once kicked the view into a full-speed spin burst; real head
                       # turns ramp in over a few frames instead (fast turns ~2 fw/s).
LOOK_PITCH_SLEW_RATE = 0.8   # pitch deflection slew (fw/s): slower than yaw because the
                       # pitch measure whips at extreme poses (play9: raw pitch swung
                       # 0.25->0.53 fw in 0.6 s at yaw ~-1.1) and a nod never needs faster.
LOOK_PITCH_EDGE_BOOST = 2.0  # extra pitch-travel fraction per unit of nod past
                       # look_range_y (see _pitch_target): a hard nod toward the
                       # detection limit should keep gaining view pitch, not
                       # saturate at the comfort range (play15 live request);
                       # strengthened after the follow-up verdict "can't look
                       # all the way up or down" at the first boost setting.
LOOK_PITCH_EDGE_MAX = 2.9    # cap on the pitch target as a share of
                       # look_pitch_follow: 2.9 x 200 px = 580 px = ~87 deg at
                       # 0.15 deg/px - a full nod to the detection limit looks
                       # (nearly) straight up/down, still inside Minecraft's
                       # +-89 deg clamp. Ordinary nods are unchanged.
LOOK_PITCH_RANGE_DOWN = 0.11  # fw: down-side comfort range (vs look_range_y up).
                       # Measured play18: the eye-line pitch measure saturates
                       # downward at ~+0.18 fw on a hard nod (down travel stuck
                       # at +131 px) while upward it reaches -0.38 fw (full cap)
                       # - the downward eye geometry compresses ~2x, so the
                       # down side gets its own half-size range; a natural hard
                       # down-nod then reaches the same edge boost as up-nods.
LOOK_PITCH_POS_RATE = 600.0   # px/s slew limit on emitted pitch travel: near the
                       # boost edge a glitchy landmark frame can jump the target
                       # ~200 px at once (play18 raw pitch jumps >0.06 fw/frame
                       # near full nod) - the view glides at <=90 deg/s instead
                       # of snapping. Ordinary nods never reach this rate.
LOOK_RATE_RAMP_TAU = 0.45   # seconds for the yaw RATE to ramp up toward its target while a
                       # lean is held (release is instant). Tracky Mouse's joystick mode
                       # ramps speed over 2.5 s of held deflection; eViacam low-passes velocity
                       # at the output stage. The instant proportional rate (even slew-limited
                       # deflection) stepped at 10 fps and read as warping (play13).
LOOK_YAW_VALID = 0.85  # fw from the calibration heading beyond which landmark yaw/pitch
                       # stop being trustworthy (near-profile faces: play9 raw pitch whipped
                       # 0.28 fw in half a second there). Past it the view freezes like a
                       # mouse at the table edge - a physical mouse simply cannot go there,
                       # and following garbage is worse than stopping.
LOOK_YAW_PITCH_DAMP = 0.6    # share of yaw rate given up at full pitch travel: near the
                       # pitch clamp, yaw becomes spin-around-your-feet (gimbal zone);
                       # FPS cameras clamp pitch at ±89.x deg for exactly this reason.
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
LOOK_DRIFT_PITCH_GUARD = 0.12  # fw: pitch drift engages while |pitch offset| <= this, even
                       # though 1.5x the pitch deadband is only ~0.045-0.06 fw. Measured
                       # posture sink is ~0.1 fw (see LOOK_DRIFT_TAU), which the deadband
                       # guard can never absorb: live_play14's working pitch sat at
                       # +0.09..+0.16 fw for minutes, so pitch_pos parked ~+30 px down and
                       # nods felt dead. A held deliberate nod inside the guard decays at
                       # tau 90 s (~20% over a 20 s stare-down) - slow enough to ignore,
                       # fast enough to un-park a settled posture within a session.
LOOK_RECENTRE_CHASE = 0.25   # face widths per second the neutral follows the pose once the
                       # deflection is past look_recenter(_y). Rate-limited on purpose: the
                       # deflection (hence the turn rate) then relaxes smoothly to the
                       # inner point instead of snapping, and while the head keeps turning
                       # faster than the chase the rate stays pinned near full - continuous
                       # rotation in repeated pushes, never past ~26 deg of neck twist.
LOOK_RECENTRE_INNER = 0.35   # where the neutral settles after a chase, as a share of the
                       # active range above the deadband: past the deadband (so the turn
                       # continues at a gentle rate), well short of full deflection.
GUI_CURSOR_SPEED = 1100.0    # px/s pointer speed at full head deflection in GUI-cursor
                       # mode (GameControl.gui_mode, toggled by the "gui" pose):
                       # fast enough to cross a game window in ~1 s, expo-shaped
                       # near centre so menu aim stays controllable. In menus the
                       # pointer is unlocked, so honest relative deltas (uinput on
                       # Linux, SendInput/Quartz elsewhere) move it like a mouse.


class HeadLook:
    """Head direction -> game view: yaw as a stick, pitch as a bounded follow.

    Yaw deflection from the learnt neutral is the stick position: inside
    `look_deadzone` nothing turns (room to correct aim without moving the mouse),
    past it the view turns continuously at a speed weighted by the deflection
    (`look_curve` expo), exactly like holding a tilted stick - Minecraft only ever
    sees relative deltas under pointer lock, and a held deflection keeps turning
    instead of moving-then-pausing-then-catching-up (the old follow model's
    stutter, play5/play6 user report). Past `look_recenter` the neutral chases
    the pose (`_recenter`), so 360 degrees is repeated ~26 deg pushes. Pitch is a
    bounded axis in Minecraft, so it follows instead of rating: the view pitches
    to where the nod points and stops there (a held nod under rate pitch spun the
    view for 12.5 s in play8).

    update() returns (dx, dy, vx, vy) for the existing MotionPump interface: yaw is
    pure rate (dx=0); pitch dy is this frame's step toward the pitch target for the
    current nod, and vy stays 0. x + = right, y + = down.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        # livelier smoothing than face mode's: at 10 fps the calm filter's lag made every
        # turn overshoot ("adjusts way too much", play8); the deadband absorbs the jitter
        self.head = HeadTracker(min_cutoff=2.0, beta=0.3)
        self.defl: list[float] | None = None      # slew-limited stick deflection (fw)
        self._chasing = False                     # yaw recentre latch (see _recenter)
        self.pitch_pos = 0.0                      # pitch follow travel emitted so far (px)
        self._vx_smooth = 0.0                     # ramped yaw rate (px/s, see LOOK_RATE_RAMP_TAU)
        self._yaw_zero: float | None = None       # calibrated heading (valid-range origin)
        self.value = (0.0, 0.0)                   # deflection in ranges: +-1 = full rate
        self.lost_at: float | None = None         # when the face last disappeared
        self._last_t: float | None = None
        self._neutral_at: float | None = None     # when the neutral was learnt (drift warm-up)

    @property
    def calibrating(self) -> bool:
        return self.head.calibrating

    def recalibrate(self) -> None:
        self.head.recalibrate()
        self.defl, self.lost_at, self._last_t = None, None, None
        self._chasing = False
        self.pitch_pos = 0.0
        self._vx_smooth = 0.0
        self._yaw_zero = None
        self._neutral_at = None

    def update(self, face: Sequence[Point] | None, t: float) -> tuple[float, float, float, float]:
        c = self.cfg
        dt = 0.5 if self._last_t is None else min(max(t - self._last_t, 0.0), 0.5)
        self._last_t = t
        off = self.head.update(face, t)
        if off is None:                           # no face / calibrating: stop, no jump later
            if self.head.calibrating:
                self.defl, self.value, self.lost_at = None, (0.0, 0.0), None
                self._neutral_at = None
                self._yaw_zero = None
            elif self.lost_at is None:
                self.lost_at = t                  # brief dropout: freeze, keep the stick
            elif t - self.lost_at > LOOK_FACE_GAP:
                self.defl, self.value = None, (0.0, 0.0)   # gone for good: re-anchor on return
            return 0.0, 0.0, 0.0, 0.0
        if self._neutral_at is None:
            self._neutral_at = t                  # the neutral exists from this frame on
            if self.head.neutral is not None:
                self._yaw_zero = self.head.neutral[0]
        if (self._yaw_zero is not None and self.head.neutral is not None
                and abs(off[0] + self.head.neutral[0] - self._yaw_zero) > LOOK_YAW_VALID):
            # past the valid range (near-profile): landmarks whip, so freeze like a mouse
            # at the table edge instead of following garbage; defl/pitch_pos are kept and
            # the slew ramps back in on return
            return 0.0, 0.0, 0.0, 0.0
        if (self._yaw_zero is not None and self.head.neutral is not None
                and abs(self.head.neutral[0] - self._yaw_zero) > c.look_deadzone
                and abs(off[0] + self.head.neutral[0] - self._yaw_zero) <= c.look_deadzone):
            # head physically back at the calibration heading: snap the (possibly chased)
            # centre to it, or the return would read as a large opposite deflection and
            # spin the view backwards (play9). The heading reached stays; the stick just
            # recentres, like easing a stick back to centre.
            self.head.neutral = (self.head.neutral[0] + off[0], self.head.neutral[1])
            self.head.value = (0.0, off[1])
            self._chasing = False
            off = (0.0, off[1])
        off = self._drift(off, t, dt)
        off = self._recenter(off, dt)
        self.lost_at = None
        if self.defl is None:
            # first frame (or re-anchor after a long absence): adopt the deflection but
            # emit nothing yet, so a teleport cannot fling the view before the slew ramps
            self.defl = list(off)
            self._set_value()
            self.pitch_pos = self._pitch_target()
            self._vx_smooth = 0.0
            return 0.0, 0.0, 0.0, 0.0
        for i in (0, 1):
            reach = (LOOK_SLEW_RATE if i == 0 else LOOK_PITCH_SLEW_RATE) * dt
            step = off[i] - self.defl[i]
            self.defl[i] += max(-reach, min(reach, step))
        self._set_value()
        return 0.0, self._pitch_dy(dt), self._ramped_rate(dt), 0.0

    def _ramped_rate(self, dt: float) -> float:
        """Yaw rate with an attack ramp: while the lean grows or holds, the emitted rate
        approaches its target exponentially (tau LOOK_RATE_RAMP_TAU); easing the head back
        releases instantly, like Tracky Mouse's joystick sector ramp resetting. Stops the
        10 fps rate steps that read as warping, and softens overshoot on quick leans."""
        target = self._rate(0)
        cur = self._vx_smooth
        if abs(target) >= abs(cur) and (target == 0 or cur == 0 or target * cur > 0):
            cur += (target - cur) * (1.0 - math.exp(-dt / LOOK_RATE_RAMP_TAU))
        else:
            cur = target
        self._vx_smooth = cur
        return cur

    def _set_value(self) -> None:
        c = self.cfg
        self.value = (self.defl[0] / c.look_range,
                      self.defl[1] / c.look_range_y * (-1 if c.look_invert_y else 1))

    def _rate(self, i: int) -> float:
        """Yaw stick deflection -> turn speed (px/s). Pitch follows instead (bounded)."""
        c = self.cfg
        dead = c.look_deadzone
        mag = abs(self.defl[i])
        if mag <= dead:
            return 0.0
        frac = min(1.0, (mag - dead) / (c.look_range - dead)) ** c.look_curve
        # clamped at 0: with the edge-boost cap at 2.9x follow, the unclamped
        # factor would go negative at extreme pitch and REVERSE the yaw
        frac *= max(0.0, 1.0 - LOOK_YAW_PITCH_DAMP * abs(self.pitch_pos) / c.look_pitch_follow)
        return math.copysign(frac * c.look_speed, self.defl[i])

    def _pitch_target(self) -> float:
        """Where the pitch follow wants the view (px from level) for the current nod:
        0 inside the deadband, linear to look_pitch_follow at look_range_y, and past
        it the travel keeps growing with an edge boost (capped at
        LOOK_PITCH_EDGE_MAX x follow): a hard nod toward the detection limit is
        exactly where the user wants MORE view pitch, not a saturated ceiling
        (play15 live: "if I nod when detection is about to break it should go up
        or down even more"). The valid-range freeze still stops following at
        truly broken poses (LOOK_YAW_VALID), so the boost zone is the last
        trustworthy stretch, not the garbage beyond it."""
        c = self.cfg
        mag = abs(self.defl[1])
        rng = LOOK_PITCH_RANGE_DOWN if self.defl[1] > 0 else c.look_range_y
        eff = (mag - c.look_deadzone_y) / (rng - c.look_deadzone_y)
        if eff > 1.0:
            eff = min(LOOK_PITCH_EDGE_MAX, eff + LOOK_PITCH_EDGE_BOOST * (eff - 1.0))
        eff = min(max(eff, 0.0), LOOK_PITCH_EDGE_MAX)
        v = math.copysign(eff * c.look_pitch_follow, self.defl[1])
        return -v if c.look_invert_y else v

    def _pitch_dy(self, dt: float) -> float:
        """This frame's pitch step toward the target. A held nod emits once, then stops:
        rate pitch instead spun for 12.5 s during one held left-turn (play8). The step
        is slew-limited (LOOK_PITCH_POS_RATE) so glitchy extreme landmarks cannot snap
        the view; pitch_pos still converges to the target within a few frames."""
        target = self._pitch_target()
        step = target - self.pitch_pos
        max_step = LOOK_PITCH_POS_RATE * dt
        step = max(-max_step, min(max_step, step))
        self.pitch_pos += step
        return step

    def _recenter(self, off: tuple[float, float], dt: float) -> tuple[float, float]:
        """Past the recentre limit the centre follows the head (rate-limited), so a long
        turn is repeated pushes inside a comfortable neck range instead of one twist.

        The neutral walks toward the pose at LOOK_RECENTRE_CHASE fw/s until the yaw
        deflection is back at the inner point (just past the deadband). The chase latches:
        it engages past the limit but only disengages at the inner point - without the
        latch it would stop the moment the deflection dipped under the limit and park at
        full rate (measured). While the head keeps turning faster than the chase, the
        deflection stays past the limit and the rate stays near full - the turn never
        pauses to catch up. When the head stops past the limit, the deflection relaxes to
        the inner point and the turn eases to a gentle rate; putting the head back to
        the (new) centre stops it, like easing a stick back. Yaw only: pitch is bounded
        and follows (`_pitch_dy`), so it never chases - a chased pitch centre turned a
        held nod into 13 s of continuous pitch rotation (play8).
        """
        neutral = self.head.neutral
        if neutral is None:
            return off
        c = self.cfg
        inner = c.look_deadzone + LOOK_RECENTRE_INNER * (c.look_range - c.look_deadzone)
        if not self._chasing and abs(off[0]) > c.look_recenter:
            self._chasing = True                  # engaged: keep chasing to the inner point
        if not self._chasing:
            return off
        if abs(off[0]) <= inner:
            self._chasing = False
            return off
        step = min(abs(off[0]) - inner, LOOK_RECENTRE_CHASE * dt)
        s = 1.0 if off[0] > 0 else -1.0
        self.head.neutral = (neutral[0] + s * step, neutral[1])
        adj = (off[0] - s * step, off[1])
        self.head.value = adj
        return adj

    def _drift(self, off: tuple[float, float], t: float, dt: float) -> tuple[float, float]:
        """Let the neutral follow a posture that keeps changing, so the view does not
        drift away for the rest of the session (measured: the head sinks ~0.1 face
        widths over 15 minutes of play, which is more than the whole up range).

        Two guards, each measured to matter:
        * not during LOOK_DRIFT_WARMUP after calibration - the pose the neutral was
          learnt from is exactly the one being seen, so following it undoes the
          calibration (a 1 s turn came out 5% short without this);
        * per axis, only while that axis's offset is small (<= 1.5x the deadband, except
          pitch whose guard is LOOK_DRIFT_PITCH_GUARD - the measured ~0.1 fw posture sink
          exceeds 1.5x the tiny pitch deadband): posture sink creeps in through small
          offsets, while a deliberate lean - or a turn the recentre chase has just
          settled at its inner point - must keep its neutral, or the rotation would
          slowly die (the chase owns far turns).
        """
        if self._neutral_at is None or t - self._neutral_at < LOOK_DRIFT_WARMUP:
            return off                            # fresh neutral: leave it alone
        neutral = self.head.neutral
        if neutral is None:
            return off
        f = min(1.0, dt / LOOK_DRIFT_TAU)
        if f <= 0.0:
            return off
        # off is already the offset from the neutral, so per axis the neutral walks f of
        # the way towards the pose (neutral + off) and the offset shrinks by that fraction
        new = [neutral[0], neutral[1]]
        adj = [off[0], off[1]]
        for i in (0, 1):
            dead = self.cfg.look_deadzone if i == 0 else self.cfg.look_deadzone_y
            guard = 1.5 * dead
            if i == 1:      # pitch: absorb the measured ~0.1 fw posture sink (see constant)
                guard = max(guard, LOOK_DRIFT_PITCH_GUARD)
            if abs(off[i]) <= guard:
                new[i] += off[i] * f
                adj[i] = off[i] * (1.0 - f)
        self.head.neutral = (new[0], new[1])
        self.head.value = (adj[0], adj[1])
        return self.head.value


def _gui_axis(deflection: float, dead: float, rng: float) -> float:
    """GUI-cursor mode: head deflection (fw) -> pointer velocity (px/s).

    Same deadband as look, then a gentle expo to GUI_CURSOR_SPEED at full
    range: crossing a window at look_speed would crawl, and a saturating
    linear map would park the pointer at the screen edge on any hard lean.
    """
    mag = abs(deflection)
    if mag <= dead:
        return 0.0
    frac = min(1.0, (mag - dead) / max(rng - dead, 1e-9)) ** 1.2
    return math.copysign(frac * GUI_CURSOR_SPEED, deflection)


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
        self.gui_mode = False             # head steers the GUI pointer (inventory/chat/
                                          # menus) instead of the view; "gui" pose toggles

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
        if self.gui_mode and self.look.defl is not None:
            # menus/GUI: the head is a pointer, not a view stick (see gui_mode).
            # dy is dropped: pitch_pos still tracks its target inside HeadLook,
            # so leaving this mode resumes the follow with no jump.
            vx = _gui_axis(self.look.defl[0], self.cfg.look_deadzone, self.cfg.look_range)
            vy = _gui_axis(self.look.defl[1], self.cfg.look_deadzone_y, self.cfg.look_range_y)
            dy = 0.0
        self.velocity = (vx, vy)
        out: list[Command] = [LookVelocity(vx, vy, dx, dy)]   # every frame: keeps the pump alive

        lp, rp = obs.hands.get("left"), obs.hands.get("right")
        la, ledge = self.left.update(self.left_pose.update(lp, obs.world.get("left")), t)
        ra, redge = self.right.update(self.right_pose.update(rp, obs.world.get("right")), t)
        offset = self.stick.update(lp, obs.face, la in WALK_ACTIONS and not self.gui_mode)
        want_keys: list[str] = []
        want_buttons: list[str] = []
        for action, edge in ((la, ledge), (ra, redge)):
            if action == "gui":
                if edge:
                    self.gui_mode = not self.gui_mode
            elif action == "keyboard":
                if edge:
                    out.append(ToggleKeyboard())
            elif action in WALK_ACTIONS:
                if not self.gui_mode:     # no walking while steering a menu pointer
                    want_keys += self._walk_keys(offset)
                if action == "sprint" and not self.gui_mode:
                    want_keys.append(self.cfg.sprint_key)
                elif action == "sneak":   # sneak (shift) still works: shift-click stacks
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
        self.gui_mode = False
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
                    f"(+-1 = full rate, past it recentres)")
            if self.gui_mode:
                look = "GUI CURSOR (head moves pointer) " + look
        rest = "learning rest place" if self.stick.rest is None else (
            f"offset x {self.stick.offset[0]:+.2f} y {self.stick.offset[1]:+.2f}")
        return [f"mode: game   {look}",
                f"left: {self.left.pose or '-'} -> {self.left.active}   "
                f"right: {self.right.pose or '-'} -> {self.right.active}",
                f"walk {rest} (dead zone {self.cfg.walk_deadzone:.2f} face widths)",
                "HELD: " + (" + ".join(held) if held else "-")]


# --- gamepad: imaginary controller ----------------------------------------------------------
PAD_BUMPER_BEND = 12.0    # degrees of extra index bend (pressing the index into the grip)
                          # past its rest curl that counts as LB/RB, like a DualSense bumper
                          # (was 25: a gripped index is already curled - play18 "RB not pressing")
PAD_BUMPER_ADAPT = 0.01   # per-frame share of the index-curl baseline that follows the grip,
                          # like PAD_TRIGGER_ADAPT: lab3 showed LB held on 50% of frames
                          # because the index rest learnt at startup stayed below the grip
                          # the hand settled into
PINCH_TIPS = {"index": 8, "middle": 12, "ring": 16, "pinky": 20}
PINCH_ENTER = {"index": 0.26, "middle": 0.36, "ring": 0.46, "pinky": 0.55}
                          # thumb-tip to fingertip distance (hand sizes) that can start
                          # a pinch per finger (lab4 medians, WORLD landmarks: instructed
                          # pinches 0.18 index / 0.32 middle / 0.43 ring / 0.52 pinky vs
                          # 0.4-1.4 at rest - far fingers reach less far)
PINCH_EXTEND = 22.0       # degrees: a pinch candidate finger must be extended this much
                          # past its grip-rest curl (extend it out to meet the thumb)
PINCH_EXTEND_DIFF = 8.0   # ...and at least this much MORE than the most-extended other
                          # finger: loosening the whole grip during a hard stick push
                          # extends every finger together (gay.jsonl: right pinch
                          # latched during 54 push frames), while a real pinch extends
                          # ONE finger. Thumb-to-CURLED-fingertip contact never fires:
                          # a slow push sweeps there too, indistinguishable.
PINCH_CONTACT = 0.20      # hand sizes: a latched pinch whose tips truly touch fires at
                          # once, and a landing with the thumb this close to a fingertip
                          # is a pinch landing, not a stick-cap landing
PAD_STICK_Y_GAIN_UP = 2.3   # extra gain for UP deflection: thumb travel toward the
                            # fingertips (palm -y) is anatomically ~half the down travel
                            # (gay.jsonl raw ranges: left y -0.11..+0.32, right -0.19..+0.25),
                            # so full up was unreachable at the symmetric 1.5 gain
PAD_STICK_X_GAIN_IN = 1.7   # extra gain for INWARD deflection (left thumb -> user's right,
                            # right thumb -> user's left): inward travel is anatomically
                            # shorter than outward (gay.jsonl #3: "hard time detecting
                            # full right on the left, full left on the right") - and the
                            # centre creeping inward ate what travel remained
PAD_CENTRE_CLAMP = 0.30     # max distance (hand sizes, per axis) the stick centre may
                            # wander from the startup-learnt centre via recentring:
                            # unbounded creep settled the right centre at -0.47 and ate
                            # a whole direction (gay.jsonl #2)
PAD_RECENTRE_PULL = 0.4   # share of the way to the landing spot the centre moves: full
                          # recentring lets repeated landings at a pushed corner creep
                          # the centre INTO the corner until it is unreachable
                          # (gay.jsonl: right centre settled at -0.47, left sank to
                          # y+0.29 - both bottom corners eaten). 40% still converges a
                          # startup bias in a few lift cycles.
PINCH_STICK_OVERRIDE = 0.38  # thumb offset (hand sizes) past which a deliberate stick
                             # push releases a latched pinch (unless truly touching):
                             # a stuck pinch must never freeze the stick
PINCH_EXIT_ADD = 0.12     # hysteresis: a latched pinch releases past enter + this
PINCH_DEBOUNCE = 2        # frames the same fingertip must stay closest before it fires:
                          # in a grip all distances shrink together when the thumb presses
                          # the curled fingers, so the CLOSEST fingertip (winner-take-all)
                          # decides, and only once it stays closest briefly (lab4)
PINCH_BUTTONS = {"right": {"index": "a", "middle": "b", "ring": "x", "pinky": "y"},
                 "left": {"index": "down", "middle": "right", "ring": "left", "pinky": "up"}}
PAD_STICK_GAIN = 1.15             # extra stick gain on top of the per-axis gains: full
                                  # deflection at ~0.16 hand sizes of outward travel
                                  # instead of 0.18 ("heavy stick" - gay.jsonl pushes
                                  # overshoot to a median 0.29 hand sizes at full
                                  # deflection, so the travel was never the limit on
                                  # paper, only the feel). Equivalent config-side:
                                  # stick_range 0.18 -> ~0.16.
# --- reach-press buttons (DEFAULT; pinch above is legacy behind pad_pinch_buttons) ---
# Measured why: pinch recall was ~0 on lab4 (extension almost never holds) and the
# user asked for buttons "without pinch mode" while keeping pinch for legacy.
# A button here is POSITIONAL and HELD (lab3 proved lift-and-land cannot hold one):
# the thumb leaves the cap (confirmed lift, travelled while lifted), enters a
# quadrant around the button cluster, and the button stays down while the thumb
# stays out - the centre is NOT relearnt onto the press spot. An on-cap stick push
# never lifts, so it can never enter a press (gay.jsonl replay: see tests).
PAD_REACH_ENTER = 0.20            # smoothed thumb offset (hand sizes from the stick
                                  # centre) that can start a press: past the stick
                                  # neighbourhood (PAD_LAND_STICK 0.10) and past
                                  # outward full-stick travel (stick_range 0.18).
                                  # Sweeping 0.15-0.24 on gay/lab3 changed nothing
                                  # (the lift + still-landing gates carry the
                                  # separation), so this sits low enough for the
                                  # nearest button (A/D-pad-down)
PAD_REACH_EXIT = 0.14             # ...and back inside this the press releases (the
                                  # thumb is on the stick again)
PAD_REACH_CONFIRM = 2             # still frames at the landing spot before it
                                  # latches (the landing frame counts as the first)
PAD_REACH_STILL = 0.035           # hand sizes/frame: smoothed thumb speed under
                                  # which the thumb counts as settled at a spot.
                                  # A deliberate press lands and stays; a stick
                                  # reposition lands ballistic and keeps moving -
                                  # gay.jsonl replay of a landing-only latch
                                  # without stillness held a button 62-85% of
                                  # rest-present frames, so stillness + travel
                                  # release (below) are what separate them
PAD_REACH_TRAVEL = 0.12           # hand sizes from the press spot: travelling
                                  # this far releases (the user is pushing or
                                  # repositioning, not pressing that spot)
PAD_REACH_SPOT = 0.08             # tolerance around the landing spot while a
                                  # pending press confirms (== PAD_LAND_RESWAY)
PAD_REACH_CLUSTER = {"right": (0.06, -0.20), "left": (-0.06, -0.20)}
                                  # button-cluster centre in thumb-offset coords
                                  # (x+ = user's right, y+ = down, hand sizes from
                                  # the stick centre): just forward of the cap, the
                                  # derived geometry from the reach-peak takes -
                                  # A/D-pad-down nearest the stick, Y/D-pad-up farthest
REACH_BUTTONS = {"right": {"up": "y", "right": "b", "down": "a", "left": "x"},
                 "left": {"up": "up", "right": "right", "down": "down", "left": "left"}}
PAD_TRIGGER_DEAD = 10.0   # degrees of extra middle bend before LT/RT starts to rise
PAD_TRIGGER_ADAPT = 0.012  # per-frame share of the middle-curl baseline that follows the
                           # grip. The rest curl is learnt once, but a hand settles into a
                           # tighter grip over a session, and every extra degree then reads
                           # as a held trigger (play21 live: "lt keeps getting held
                           # sometimes"). ~8 s time constant at the 10 fps the app runs.
PAD_TRIGGER_ADAPT_FAST = 0.04  # faster while the trigger barely reads: a small offset is
                               # drift (a real squeeze passes through it in a frame or two)
PAD_TRIGGER_SMALL = 0.30   # "barely reads" boundary for the fast adaptation
PAD_TRIGGER_GUARD = 0.60   # the baseline only adapts while the trigger reads below this, so
                           # a deliberate squeeze stays a squeeze
PAD_TRIGGER_SMOOTH = 0.40  # share of a new bend reading that reaches the trigger: curl
                           # jitter of a few degrees must not flick LT on and off


def _palm_height(w) -> float:
    """Signed distance of the thumb tip from the knuckle plane (p5,p9,p17),
    in hand sizes. Physical pads: stick caps sit raised, buttons flush, so a
    thumb resting on a cap, hovering to reach a button, or pressing down all
    differ in this height (play18: "the joystick and the buttons are completely
    on different heights"). Sign flips with hand chirality - only the distance
    from the learnt rest height is used, as a gate. 0.0 without world landmarks."""
    if not w or len(w) < 21 or len(w[4]) < 3:
        return 0.0
    p5, p9, p17, p4 = w[5], w[9], w[17], w[4]
    u = tuple(p9[i] - p5[i] for i in range(3))
    v = tuple(p17[i] - p5[i] for i in range(3))
    n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
    ln = math.sqrt(sum(x * x for x in n))
    if not ln:
        return 0.0
    size = max(math.dist(w[0], w[9]), math.dist(w[5], w[17])) or 1.0
    return sum((p4[i] - p5[i]) * n[i] for i in range(3)) / ln / size


def _palm_frame(pts) -> tuple[float, float]:
    """Thumb tip (p4) relative to the index knuckle (p5) in PALM coordinates:
    x along index->pinky knuckle axis, y along wrist->middle-knuckle axis
    (both unit vectors in the points' own space: world 3D when given, else
    2D image), in hand sizes. Because the frame comes from the hand itself,
    rotating the hand does not move the coordinates (image-frame offsets swung
    ~1 hand size with rotation - play18 "wrong direction" sticks), and forward
    pushes (mostly depth in 2D projection) register on the y axis via the 3D
    landmarks.

    The camera never mirrors, so which way along the index->pinky axis is the
    user's right is a property of the HAND SIDE alone (PadHand._orient), not of
    the palm's facing: the old per-frame chirality sign was exactly that
    assumption and it is noise in a gamepad grip, where the palms are edge-on
    to the camera (|cross(ay,ax).z| p50 only 0.13-0.34 on real recordings)."""
    if pts is None or len(pts) < 21:
        return (0.0, 0.0)
    dim = len(pts[0])
    size = max(math.dist(pts[0], pts[9]), math.dist(pts[5], pts[17])) or 1.0

    def sub(a, b):
        return tuple(a[i] - b[i] for i in range(dim))

    def unit(v):
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return tuple(x / n for x in v)

    ax = unit(sub(pts[17], pts[5]))
    ay = unit(sub(pts[9], pts[0]))
    rel = sub(pts[4], pts[5])
    px = sum(rel[i] * ax[i] for i in range(dim)) / size
    py = sum(rel[i] * ay[i] for i in range(dim)) / size
    return (px, py)


class PadHand:
    """One hand on the imaginary controller, held like a DualSense (user redesign, play13+):

    * thumb on the stick cap -> that stick (deflection from the spot it landed on);
    * middle finger pressing into the grip (extra bend past rest) -> LT/RT, analogue;
    * index finger pressing harder (extra bend past PAD_BUMPER_BEND) -> LB/RB;
    * lifting the thumb off the cap springs the stick back to centre, and putting
      it back down re-centres ("the stick resets after u lift finger up");
    * thumb leaving the cap, travelling into a button-cluster quadrant and
      landing STILL there presses that face button (right, from the cluster
      centre: up=Y, right=B, down=A, left=X) / D-pad direction (left), held
      while the thumb stays at the spot and released on return to the stick,
      travel away, or lift-off - positional and held, because lab3 measured
      the old lift-and-land latch (which recentred the spot away) cannot hold
      a button in air. Entry needs a confirmed lift, travel while lifted, and
      a still touchdown, so an on-cap stick push (thumb never leaves the cap)
      can never press, and a ballistic reposition landing recentres instead;
    * legacy pinch buttons (cfg.pad_pinch_buttons, default off): pinching the
      thumb to an extended fingertip presses its button instead (index=A,
      middle=B, ring=X, pinky=Y / D-pad on the left). Kept for legacy's sake:
      lab4 measured its recall at ~0 (extension almost never holds), which is
      why reach-press above is the default;
    * open hand -> Start (right) / Back (left) via the fingers config's "open" entry.
    Ring and pinky do nothing (pinky-lift actions were hard to use - user verdict).
    Rest positions/curls are learnt from the first still frames; the stick centre then
    follows every lift-and-return (the real stick's spring return), so posture drift
    never biases a direction."""

    def __init__(self, cfg: Config, fingers: dict[str, str], side: str = "right"):
        self.cfg, self.fingers, self.side = cfg, fingers, side
        self.pose = PoseTracker(cfg.thumb_out)
        self.samples: list[tuple[float, float, float, float, float, float, float]] = []
        self.seen = 0                           # frames seen while learning the rest
        self.rest: tuple[float, float, float, float, float, float, float] | None = None  # thumb x,y, index/middle curl, thumb height, ring/pinky curl
        self.stick = (0.0, 0.0)
        self.trigger = 0.0
        self.buttons: set[str] = set()
        self.thumb_raw: tuple[float, float] | None = None     # thumb vs index knuckle, no rest yet
        self._off_prev = (0.0, 0.0)             # last frame's offset (take-off spot of a lift)
        self._lifted = False                    # thumb off the stick cap right now
        self._lift_frames = 0                   # how long it has stayed up (a stick release
                                                # is a 1-frame blip, a button reach is not)
        self._off_lift = (0.0, 0.0)             # offset where it left the cap (landing compares)
        self._pinch_finger: str | None = None   # fingertip the thumb is pinching (lab4, legacy)
        self._pinch_count = 0                   # frames it has stayed the closest fingertip
        self._reach_button: str | None = None   # latched reach-press button (held while out)
        self._reach_pending: str | None = None  # quadrant landing still confirming
        self._reach_pending_frames = 0
        self._reach_spot: tuple[float, float] = (0.0, 0.0)   # landing/press spot (offset coords)
        self._reach_lifty = 0                   # consecutive lifted frames while latched
        self._reach_armed = False               # a confirmed lift happened (survives the
                                                # height give-up, so its landing can press)
        self._since_recentre = 999              # frames since the stick centre last moved:
                                                # spurious height-noise landings must not walk
                                                # the centre (lab4: 14+ recentres in 85 s)
        self._await_landing = False             # a give-up ended a lift early: the landing
                                                # still counts when the thumb comes down
        self._await_rh = 0.0                    # pre-lift height reference for that landing
                                                # (the give-up relearns rh to the lifted
                                                # height, so dh alone reads 0 while still up)
        self._gap = 0                           # frames the hand has been undetected
        self._rest0: tuple[float, float] | None = None  # startup centre: recentring clamps
                                                # to within PAD_CENTRE_CLAMP of it
        self._off_s = (0.0, 0.0)                # smoothed thumb offset (jitter otherwise flicks
        self._dh_s = 0.0                        # the stick and fires presses - play18 live)
        self._trig_base = 0.0                   # extra middle-curl degrees learnt as grip
                                                # drift (see PAD_TRIGGER_ADAPT)
        self._bend_s = 0.0                      # smoothed middle bend driving the trigger
        self._bump_base = 0.0                   # extra index-curl degrees learnt as grip
                                                # drift (see PAD_BUMPER_ADAPT)

    @property
    def _orient(self) -> float:
        """Which way along the palm's index->pinky axis is the user's right.

        Fixed by the hand side alone: the camera never mirrors, so for a right
        hand the pinky knuckle (p17) is the user's right of the index knuckle
        (p5) and for a left hand it is the user's left. Measured on the user's
        recordings (one_players2/two_players2): right ax.x median -0.14 (88% of
        frames negative), left +0.11.

        This used to be read per frame from the palm's chirality
        (-sign(cross(ay,ax).z)), which flips on 4-12% of real frames - in a
        gamepad grip the palms are edge-on to the camera, so |cz| is only
        0.13-0.34 and its sign is noise - and every flip inverted the whole
        stick x axis ("sometimes even when u move right it moves left")."""
        return 1.0 if self.side == "right" else -1.0

    def recalibrate(self) -> None:
        self.samples, self.seen, self.rest = [], 0, None
        self.thumb_raw = None
        self._off_prev = (0.0, 0.0)
        self._lifted = False
        self._lift_frames = 0
        self._off_lift = (0.0, 0.0)
        self._pinch_finger, self._pinch_count = None, 0
        self._reach_button, self._reach_pending, self._reach_armed = None, None, False
        self._reach_pending_frames, self._reach_lifty = 0, 0
        self._since_recentre = 999
        self._rest0 = None
        self._await_landing = False
        self._gap = 0
        self._off_s = (0.0, 0.0)
        self._dh_s = 0.0
        self._trig_base = 0.0
        self._bend_s = 0.0
        self._bump_base = 0.0

    @staticmethod
    def thumb(p: Sequence[Point], w=None) -> Point:
        """Thumb tip relative to the index knuckle in PALM coordinates (hand
        sizes), from world landmarks when available (_palm_frame docstring)."""
        pts = w if (w is not None and len(w) >= 21) else p
        return _palm_frame(pts)

    def _reach_classify(self, off: tuple[float, float]) -> str | None:
        """Thumb offset (user coords, hand sizes) -> reach-press button by the
        dominant direction from the button-cluster centre, or None near the
        centre itself (no quadrant is dominant there - the stick cap area)."""
        cx, cy = PAD_REACH_CLUSTER[self.side]
        vx, vy = off[0] - cx, off[1] - cy
        if math.hypot(vx, vy) < 0.08:
            return None
        if abs(vy) >= abs(vx):
            direction = "up" if vy < 0 else "down"
        else:
            direction = "right" if vx > 0 else "left"
        return REACH_BUTTONS[self.side][direction]

    def update(self, p: Sequence[Point] | None, w=None, size=None) -> None:
        if not p:
            # Brief detector dropout: hold the last output (stick, buttons,
            # pinch) rather than stuttering to zero and flickering a held
            # button off - MediaPipe drops one hand for 1-2 frames constantly
            # and for 5-19 at full thumb deflection (gay.jsonl). Past
            # PAD_GAP_FRAMES the hand is really gone and everything releases.
            self._gap += 1
            if self._gap <= PAD_GAP_FRAMES:
                return
            self.stick, self.trigger, self.buttons = (0.0, 0.0), 0.0, set()
            self.thumb_raw = None
            self._off_prev = (0.0, 0.0)
            self._lifted = False
            self._lift_frames = 0
            self._off_lift = (0.0, 0.0)
            self._pinch_finger, self._pinch_count = None, 0
            self._reach_button, self._reach_pending, self._reach_armed = None, None, False
            self._reach_pending_frames, self._reach_lifty = 0, 0
            self._await_landing = False
            self._off_s = (0.0, 0.0)
            self._dh_s = 0.0
            self._bend_s = 0.0
            return
        self._gap = 0
        self.stick, self.trigger, self.buttons = (0.0, 0.0), 0.0, set()
        self.pose.update(p, w)
        if size is not None and len(p) >= 21:
            # Half-out-of-frame hand: MediaPipe hallucinates the occluded part and
            # the palm frame points anywhere - the "sometimes inverted" bursts
            # (gay.jsonl: hands present only ~35%, wrists at the bottom edge).
            # Rest the stick instead of deflecting on garbage. The WRIST leaving
            # the frame does not count: the hand shifts down on far pushes and the
            # knuckles/thumb landmarks stay usable - gating on the wrist zeroed
            # the stick exactly at full deflection (gay2 live).
            W, H = size
            if any(not (-0.08 * W <= q[0] <= 1.08 * W and -0.08 * H <= q[1] <= 1.08 * H)
                   for q in (p[4], p[5], p[9], p[17])):
                self.thumb_raw = None
                self._off_s = (0.0, 0.0)
                self._pinch_finger, self._pinch_count = None, 0
                self._reach_button, self._reach_pending, self._reach_armed = None, None, False
                self._reach_pending_frames, self._reach_lifty = 0, 0
                self._lifted = False
                self._await_landing = False
                return
        _pts = w if (w is not None and len(w) >= 21) else p
        tx, ty = _palm_frame(_pts)
        curl_i = self.pose.curls.get("index", 0.0)
        curl_m = self.pose.curls.get("middle", 0.0)
        curl_r = self.pose.curls.get("ring", 0.0)
        curl_p = self.pose.curls.get("pinky", 0.0)
        hgt = _palm_height(w)
        self.thumb_raw = (tx, ty)
        if self.rest is None:
            self.seen += 1
            # Only non-presenting frames can become the rest: presenting OPEN
            # hands at startup has thumbs spread far from their play position,
            # and a rest learnt there biases every stick direction for the whole
            # session (play18 recording: median thumb offset ~0.9 hand sizes
            # from the learnt rest).
            grip_pose = self.pose.pose != "open"
            if grip_pose and self.samples:      # only steady frames count as the rest: a rest
                med = [median(s[i] for s in self.samples) for i in range(7)]
                slacks = (PAD_REST_SLACK, PAD_REST_SLACK, PAD_CURL_SLACK, PAD_CURL_SLACK,
                          PAD_HEIGHT_SLACK, PAD_CURL_SLACK, PAD_CURL_SLACK)
                if any(abs(v - m) > sl for v, m, sl in
                       zip((tx, ty, curl_i, curl_m, hgt, curl_r, curl_p), med, slacks)):
                    self.samples = []
            if grip_pose:
                self.samples.append((tx, ty, curl_i, curl_m, hgt, curl_r, curl_p))
            if len(self.samples) < REST_FRAMES:
                if self.seen < REST_GIVE_UP:
                    return
                if not self.samples:            # never gripped yet: keep waiting, latch nothing
                    self.seen = 0
                    return
            self.rest = tuple(median(s[i] for s in self.samples) for i in range(7))  # type: ignore[assignment]
            self._rest0 = (self.rest[0], self.rest[1])
        c, (rx, ry, ri, rm, rh, rr, rp) = self.cfg, self.rest
        self._since_recentre += 1
        # Face/D-pad buttons have ONE gate, chosen here: legacy pinch (cfg
        # pad_pinch_buttons, default off - kept for legacy's sake after lab4
        # measured ~0 recall) or reach-press (default, in the lift block below).
        pinch_mode = bool(getattr(self.cfg, "pad_pinch_buttons", False))
        pinch_button = None
        pinch_near = False
        if pinch_mode:
            # pinch: thumb tip to each fingertip. Measured on WORLD landmarks when
            # available (lab4's thresholds are world-based; in 2D the edge-on grip
            # collapses the hand-size normaliser and distances inflate past the gates
            # - live pinches then never register). In a grip all distances shrink
            # together when the thumb presses the curled fingers (lab4), so a
            # candidate fingertip must also be EXTENDED past its grip curl (or truly
            # touching): stick pushes bring the thumb near curled fingertips without
            # extending any finger, and must not fire. Closest gated fingertip wins.
            _q = w if (w is not None and len(w) >= 21) else p
            _size = max(math.dist(_q[0], _q[9]), math.dist(_q[5], _q[17])) or 1.0
            dists = {f: math.dist(_q[4], _q[i]) / _size for f, i in PINCH_TIPS.items()}
            rest_curls = {"index": ri, "middle": rm, "ring": rr, "pinky": rp}
            cur_curls = {"index": curl_i, "middle": curl_m, "ring": curl_r, "pinky": curl_p}
            exts = {f: rest_curls[f] - cur_curls[f] for f in dists}
            gated = {}
            for f, d in dists.items():
                if d >= PINCH_ENTER[f]:
                    continue
                others = max((exts[g] for g in exts if g != f), default=0.0)
                if exts[f] > PINCH_EXTEND and exts[f] >= others + PINCH_EXTEND_DIFF:
                    gated[f] = d
            best = min(gated, key=gated.get) if gated else None
            if best is not None:
                if best == self._pinch_finger:
                    self._pinch_count += 1
                else:
                    self._pinch_finger, self._pinch_count = best, 1
            elif (self._pinch_finger is not None and dists[self._pinch_finger]
                  > PINCH_ENTER[self._pinch_finger] + PINCH_EXIT_ADD):
                self._pinch_finger, self._pinch_count = None, 0
            if self._pinch_finger is not None and dists[self._pinch_finger] > PINCH_CONTACT:
                # A deliberate stick push wins over a loose pinch: thumb far from the
                # centre, off the fingertip, and the finger no longer extended toward
                # the thumb = the user wants the stick, not the button. (A real pinch
                # spot is far from the centre too, so offset alone cannot decide.)
                f = self._pinch_finger
                off_raw = math.hypot(self._orient * (tx - rx), -(ty - ry))
                if off_raw > PINCH_STICK_OVERRIDE and rest_curls[f] - cur_curls[f] <= PINCH_EXTEND:
                    self._pinch_finger, self._pinch_count = None, 0
            pinch_button = (PINCH_BUTTONS[self.side][self._pinch_finger]
                            if self._pinch_finger and (self._pinch_count >= PINCH_DEBOUNCE
                                                       or dists[self._pinch_finger] < PINCH_CONTACT)
                            else None)
            pinch_near = min(dists.values()) < PINCH_CONTACT   # thumb AT a fingertip, not landing
        # unmirrored camera: thumb moving to the user's right = image left, and the
        # palm's index->pinky axis already points that way (see _orient above).
        # off: x+ = user's right, y+ = down (image), in hand sizes from the stick centre.
        off = (self._orient * (tx - rx), -(ty - ry))
        # Smooth before anything uses it: measured palm-frame jitter is ~0.06 hand
        # sizes per frame - as large as a whole stick push - so raw values flick the
        # stick and fire presses (play18 live: buttons fired ~80% of frames).
        self._off_s = (self._off_s[0] + (off[0] - self._off_s[0]) * PAD_OFF_SMOOTH,
                       self._off_s[1] + (off[1] - self._off_s[1]) * PAD_OFF_SMOOTH)
        off_s = self._off_s
        if pinch_button is not None:
            # Thumb busy pinching: hold the smoothed offset at centre so the pinch
            # spot cannot leak into the stick when the pinch releases.
            self._off_s = off_s = (0.0, 0.0)
        self._dh_s += (hgt - rh - self._dh_s) * PAD_OFF_SMOOTH
        dh = self._dh_s
        # Reach-press candidate this frame (default gate): a quadrant the thumb
        # could press from - far enough from the stick centre to have left the
        # cap neighbourhood. Whether it may actually latch is decided by the
        # lift history below (a push never lifts; a reach does).
        reach_dir = (None if pinch_mode or math.hypot(*off_s) < PAD_REACH_ENTER
                     else self._reach_classify(off_s))
        speed = math.hypot(off_s[0] - self._off_prev[0], off_s[1] - self._off_prev[1])
        if self._reach_button is not None:
            # A press releases when the thumb leaves the spot it pressed: back
            # in the stick neighbourhood, travelled PAD_REACH_TRAVEL from the
            # press spot (pushing/repositioning, not pressing), or lifted off
            # again for PAD_LIFT_FRAMES (moving on to another button). The
            # centre never moved while latched, so the stick resumes from the
            # pre-press centre - no recentre onto a press spot, ever.
            if abs(dh) > PAD_LIFT_UP:
                self._reach_lifty += 1
            else:
                self._reach_lifty = 0
            if (math.hypot(*off_s) < PAD_REACH_EXIT
                    or math.hypot(off_s[0] - self._reach_spot[0],
                                  off_s[1] - self._reach_spot[1]) >= PAD_REACH_TRAVEL
                    or self._reach_lifty >= PAD_LIFT_FRAMES):
                self._reach_button, self._reach_pending, self._reach_armed = None, None, False
                self._reach_pending_frames, self._reach_lifty = 0, 0
                self._lifted = False
                self._await_landing = False
                self._lift_frames = 0
        if self._reach_pending is not None and self._reach_button is None and not pinch_mode:
            # A quadrant landing is confirming: it latches only if the thumb
            # then SETTLES there (still, near the spot, still down). Moving on,
            # coming back, or lifting off cancels it back to normal tracking.
            if (math.hypot(*off_s) < PAD_REACH_EXIT or abs(dh) > PAD_LIFT_UP
                    or math.hypot(off_s[0] - self._reach_spot[0],
                                  off_s[1] - self._reach_spot[1]) > PAD_REACH_SPOT
                    or reach_dir is None):
                self._reach_pending, self._reach_armed = None, False
                self._reach_pending_frames = 0
            elif speed < PAD_REACH_STILL:
                self._reach_pending = reach_dir
                self._reach_pending_frames += 1
                if self._reach_pending_frames >= PAD_REACH_CONFIRM:
                    self._reach_button = self._reach_pending
                    self._reach_pending, self._reach_armed = None, False
                    self._reach_pending_frames, self._reach_lifty = 0, 0
                    self._reach_spot = off_s
        if pinch_button is not None or self._reach_button is not None \
                or self._reach_pending is not None:
            if self._reach_button is not None:
                classified = self._reach_classify(off_s)   # sliding between buttons
                if classified is not None:
                    self._reach_button = classified
            pass                     # thumb busy (pinch / reach-press): no lift
                                     # tracking, no recentre - a fingertip or a
                                     # button quadrant is not a stick-cap landing
        elif not self._lifted and not self._await_landing:
            if abs(dh) > PAD_LIFT_UP:
                # Thumb left the cap: the real stick springs back (play18 live: "the
                # stick resets after u lift finger up, ur hand is level or goes on a
                # ball curve"). Take-off spot = the last frame with the thumb still
                # down: the lift and the sideways travel are one ball-curve motion,
                # so this frame's offset is already part-way there.
                self._lifted, self._lift_frames = True, 1
                self._off_lift = self._off_prev
        else:
            # Lifted, or awaiting the landing after a give-up ended the lift early
            # (measuring gay.jsonl: most lifts pass the give-up before the thumb
            # comes down, and the landing then never recentred - the centre stayed
            # biased for the whole session: "right stick only goes top left").
            if self._lifted:
                self._lift_frames += 1
            if (not pinch_mode and self._lifted
                    and self._lift_frames >= PAD_LIFT_FRAMES):
                self._reach_armed = True        # a clear lift: a still landing may press
            awaiting = self._await_landing and not self._lifted
            landed = abs(hgt - self._await_rh) < PAD_LIFT_DOWN if awaiting \
                else abs(dh) < PAD_LIFT_DOWN
            if landed:
                was_await = awaiting
                self._lifted = False
                self._await_landing = False
                moved = math.hypot(off_s[0] - self._off_lift[0], off_s[1] - self._off_lift[1])
                near_stick = math.hypot(*off_s) < PAD_LAND_STICK

                def recentre() -> None:
                    # The centre moves PAD_RECENTRE_PULL of the way to the landing spot
                    # (never all the way: repeated landings at a pushed corner would
                    # creep the centre into the corner and make it unreachable -
                    # gay.jsonl). A startup bias still converges in a few lift cycles.
                    # Height and grip curl are re-learnt too, so a re-centre can never
                    # turn into a phantom lift or a held trigger. Never called for a
                    # pinch landing (above).
                    nonlocal rx, ry, off_s
                    rx += (tx - rx) * PAD_RECENTRE_PULL
                    ry += (ty - ry) * PAD_RECENTRE_PULL
                    if self._rest0 is not None:   # clamp creep: extremes stay reachable
                        rx = min(max(rx, self._rest0[0] - PAD_CENTRE_CLAMP),
                                 self._rest0[0] + PAD_CENTRE_CLAMP)
                        ry = min(max(ry, self._rest0[1] - PAD_CENTRE_CLAMP),
                                 self._rest0[1] + PAD_CENTRE_CLAMP)
                    self.rest = (rx, ry, curl_i, curl_m, hgt, curl_r, curl_p)
                    self._off_s = (0.0, 0.0)
                    self._off_lift = (0.0, 0.0)
                    self._dh_s = 0.0
                    self._bend_s = 0.0
                    self._trig_base = 0.0
                    self._bump_base = 0.0
                    self._reach_pending, self._reach_armed = None, False
                    self._reach_pending_frames, self._reach_lifty = 0, 0
                    self._since_recentre = 0
                    off_s = self._off_s

                if (not pinch_mode and reach_dir is not None and not pinch_near
                        and moved >= PAD_LAND_RESWAY and speed < PAD_REACH_STILL
                        and (self._lift_frames >= PAD_LIFT_FRAMES
                             or self._reach_armed or was_await)):
                    # A reach that lands STILL in a quadrant starts a press
                    # (pending: see above - it latches after PAD_REACH_CONFIRM
                    # still frames, holds while the thumb stays at the spot,
                    # and the centre does not move onto it: lab3's lift-and-land
                    # died because the landing recentred the spot away).
                    # was_await counts too: most real lifts outlast the height
                    # give-up, whose landing is still a deliberate put-down
                    # (gay.jsonl). A same-spot landing (moved < PAD_LAND_RESWAY)
                    # is the spring return and never reaches this branch; a
                    # moving landing is a reposition and recentres as before.
                    self._reach_pending = reach_dir
                    self._reach_spot = off_s
                    self._reach_pending_frames = 1
                    self._reach_armed = False
                elif (self._lift_frames < PAD_LIFT_FRAMES and not was_await) or pinch_near:
                    pass                     # height noise, or a fingertip: centre stays
                elif moved >= PAD_LAND_RESWAY and self._since_recentre >= PAD_RECENTRE_MIN:
                    recentre()               # travelled landing: the user put the thumb
                                             # down somewhere deliberate (gay.jsonl: most
                                             # landings travel 0.09-0.49 hand sizes) - that
                                             # spot is the new centre, biases and all fixed
                elif near_stick and self._since_recentre >= PAD_RECENTRE_STICK_MIN:
                    recentre()               # back on the cap: centre follows small drift
                elif (moved < PAD_LAND_RESWAY and self._since_recentre >= PAD_RECENTRE_SAME_MIN
                      and (self._lift_frames >= 5 or was_await)):
                    recentre()               # deliberate push-and-release on the same spot
                                             # (long clear lift separates it from noise)
        if self._lifted and self._lift_frames >= PAD_LIFT_GIVE_UP:
            # No real button reach lasts this long: the height baseline has drifted
            # (wrist tilt), and holding the stick dead for the rest of the session is
            # the worst failure ("when u press a button it doesnt go back to
            # joystick"). Re-learnt from here, the stick comes back at once - but the
            # landing still counts when the thumb comes down (see _await_landing).
            self._lifted = False
            self._await_landing = True
            self._await_rh = rh
            self._lift_frames = 0
            self.rest = (self.rest[0], self.rest[1], self.rest[2], self.rest[3], hgt,
                         self.rest[5], self.rest[6])
            rh = hgt
            self._dh_s = 0.0
        face_button = pinch_button if pinch_mode else self._reach_button
        if face_button is not None:
            # Pinching a fingertip (legacy) / holding a reach-press quadrant IS
            # the face/D-pad button; the thumb is busy, so the stick reads 0
            # until it releases (pinch opens / thumb returns to the cap area).
            self.buttons.add(face_button)
            self.stick = (0.0, 0.0)
        elif self._lifted and self._lift_frames >= PAD_LIFT_FRAMES:
            self.stick = (0.0, 0.0)              # confirmed lift: the spring is out
        else:
            # Stick-only y gain: the palm's wrist->finger axis travels ~0.35 hand
            # sizes against ~0.9 across the palm (measured), so forward/back needs
            # boosting to have the same authority as left/right. Up gets more
            # (PAD_STICK_Y_GAIN_UP): toward-the-fingertips travel is ~half a down
            # push (gay.jsonl ranges), so full up was unreachable. off y+ = down.
            y_gain = PAD_STICK_Y_GAIN_UP if off_s[1] < 0 else PAD_STICK_Y_GAIN
            # Inward (toward body centre) x travel is anatomically shorter than
            # outward: left hand inward is +x (user's right), right hand inward -x.
            inward = (off_s[0] > 0) == (self.side == "left")
            x_gain = PAD_STICK_X_GAIN_IN if inward else 1.0
            stick_off = (off_s[0] * x_gain * PAD_STICK_GAIN,
                         off_s[1] * y_gain * PAD_STICK_GAIN)
            self.stick = stick_vector(stick_off, c.stick_deadzone, c.stick_range)
        self._off_prev = self._off_s    # the "still on the cap" spot the next lift takes off from
        # trigger: middle finger pressing into the grip (analogue by extra bend).
        # The rest curl is learnt once; the hand then settles into a tighter grip, and
        # every extra degree of that would read as a held LT for the rest of the session
        # (play21 live). So the baseline follows the grip slowly, but only while the
        # trigger is not being deliberately squeezed (PAD_TRIGGER_GUARD).
        bend = curl_m - rm - self._trig_base
        self._bend_s += (bend - self._bend_s) * PAD_TRIGGER_SMOOTH
        self.trigger = 0.0
        if self._bend_s > PAD_TRIGGER_DEAD:
            self.trigger = max(0.0, min(1.0,
                                      (self._bend_s - PAD_TRIGGER_DEAD) / c.trigger_range))
        if self.trigger < PAD_TRIGGER_GUARD and curl_m > rm + self._trig_base:
            # Only ever learn a *tighter* grip. Relaxing the hand is not drift: a looser
            # middle finger already reads 0, and letting the baseline go negative there
            # would make the normal grip read as a squeeze when it comes back.
            rate = (PAD_TRIGGER_ADAPT_FAST if self.trigger < PAD_TRIGGER_SMALL
                    else PAD_TRIGGER_ADAPT)
            self._trig_base += (curl_m - rm - self._trig_base) * rate
        # bumper: index finger pressing harder than its grip curl. Same drift as the
        # trigger (lab3: LB held on 50% of frames - left rest learnt at 77 deg vs a
        # ~125 deg grip, a 20-50 deg stuck bend, the same range as a deliberate press).
        # Magnitude cannot separate drift from a press, duration can: the baseline
        # follows any positive bend slowly (tau ~100 frames), so a grip learnt wrong
        # fixes itself in ~10 s while a press of a few seconds still fires; a bumper
        # held deliberately for >10 s releases itself, which beats stuck-on forever.
        bend_i = curl_i - ri - self._bump_base
        if bend_i > PAD_BUMPER_BEND:
            self.buttons.add("lb" if self.side == "left" else "rb")
        if bend_i > 0:
            self._bump_base += bend_i * PAD_BUMPER_ADAPT
        # open hand -> Start/Back (config "open" entry names the button). Suppressed
        # while pinching or at a fingertip: extending a finger to meet the thumb
        # can read as "open" (back fired 8.9% of gay.jsonl).
        if face_button is None and not pinch_near and all(self.pose.state[1:]):
            self.buttons.add(self.fingers.get(
                "open", "back" if self.side == "left" else "start"))
            self.trigger = 0.0


def assign_players(obs: AirObservation, n: int, state: dict | None = None) -> list[tuple]:
    """Per-player (left, right, left_world, right_world) assignments for n people.

    n == 1 is exactly the legacy single-player result (obs.hands, untouched).

    For n > 1 the assignment is STATEFUL across frames (state carries face tracks and
    hand bindings; GamepadControl passes no state, so a process-wide one is kept on
    this function - callers/tests may pass a fresh dict per session to isolate):
    player indices must not follow the detector's biggest-first face order, because
    leaning forward swaps that order (19 swaps / 694 two-face frames in
    two_players2.jsonl) and every size swap used to swap the pads. So faces are
    matched to STABLE slots by nose position (gate 2 face widths; measured nose
    motion p99 is 0.14 fw/frame), a slot freed after 45 missed frames, and a frame
    where NO face matches ANY track resets the tracks (new session / camera jump
    rather than both players teleporting). A slot's candidate hand per frame is the
    nearest still-unused hand on the correct side of its nose (image-right = their
    left hand, camera never mirrored) among hands whose NEAREST face is that slot -
    the nearest-face restriction stops player 0's empty left side claiming player
    2's hand. Candidates then go through binding hysteresis: a slot stays bound to
    its hand (nearest hand to the bound centre, gate 1.5 fw) and only rebinds to a
    challenger that wins the candidate slot for 5 consecutive frames, so a hand
    hovering at the midline cannot flip pads on jitter, while a sustained crossing
    does rebind. Player 0 also comes from this pool when hands_all is present: the
    legacy obs.hands are the detector's first two hands and belonged to the other
    face's neighbourhood in ~70% of two_players2 frames - player 2's hands driving
    player 1's pad. With no hands_all at all, player 0 keeps the legacy hands."""
    legacy0 = (obs.hands.get("left"), obs.hands.get("right"),
               obs.world.get("left"), obs.world.get("right"))
    if n <= 1:
        return [legacy0]
    faces = [f for f in (obs.faces or ([obs.face] if obs.face else [])) if f]
    if not faces:
        return [legacy0] + [(None, None, None, None)] * (n - 1)
    if state is None:
        state = getattr(assign_players, "_state", None)
        if state is None:
            state = {}
            assign_players._state = state
    state.setdefault("faces", {})
    state.setdefault("bind", {})
    tracks: dict[int, list] = state["faces"]      # slot -> [nose x, y, fw, missed]
    bind: dict[tuple[int, str], dict] = state["bind"]
    for slot in [s for s, tr in tracks.items() if tr[3] > 45]:
        del tracks[slot]
        for key in [k for k in bind if k[0] == slot]:
            del bind[key]

    # --- match detected faces to stable slots (greedy, nearest first) ---
    pairs = []
    for slot, (tx, ty, tfw, _m) in tracks.items():
        for fi, f in enumerate(faces):
            fw = face_width(f) or tfw or 1.0
            pairs.append((math.hypot(f[1][0] - tx, f[1][1] - ty) / max(tfw, fw, 1.0), slot, fi))
    pairs.sort()
    slot_face: dict[int, list] = {}
    used_slots: set[int] = set()
    used_faces: set[int] = set()
    for rel, slot, fi in pairs:
        if rel > 2.0:
            break
        if slot in used_slots or fi in used_faces:
            continue
        used_slots.add(slot)
        used_faces.add(fi)
        slot_face[slot] = faces[fi]
    if tracks and not slot_face:
        tracks.clear()
        bind.clear()
        used_slots = set()
    for fi, f in enumerate(faces):
        if fi in used_faces:
            continue
        free = [s for s in range(n) if s not in used_slots and s not in tracks]
        if not free:
            break
        slot_face[free[0]] = f
        used_slots.add(free[0])
        used_faces.add(fi)
    for slot in list(tracks):
        if slot not in slot_face:
            tracks[slot][3] += 1
    for slot, f in slot_face.items():
        tracks[slot] = [f[1][0], f[1][1], face_width(f) or 1.0, 0]

    # --- hands: candidate per slot/side, then binding hysteresis ---
    pool = obs.hands_all or []
    centres = [palm_centre(h) for h in pool]
    used: set[int] = set()
    out: list[tuple] = []
    for slot in range(n):
        face = slot_face.get(slot)
        if face is None or not pool:
            out.append(legacy0 if slot == 0 and not pool else (None, None, None, None))
            continue
        nose = face[1]
        fw = face_width(face) or 1.0
        gate = 1.5 * fw
        picked: dict[str, int] = {}
        for side in ("left", "right"):
            key = (slot, side)
            b = bind.get(key)
            bound_j = None
            if b is not None:
                near = [(math.dist(centres[j], b["centre"]), j)
                        for j in range(len(pool)) if j not in used]
                if near:
                    d, j = min(near)
                    if d <= gate:
                        bound_j = j
            cand_j = None
            best = None
            for j in range(len(pool)):
                if j in used:
                    continue
                home = min(slot_face, key=lambda s: math.dist(centres[j], slot_face[s][1]))
                if home != slot or (centres[j][0] > nose[0]) != (side == "left"):
                    continue
                d = math.dist(centres[j], nose)
                if best is None or d < best:
                    best, cand_j = d, j
            chosen = None
            if b is None:
                chosen = cand_j
                if chosen is not None:
                    bind[key] = {"centre": centres[chosen], "missed": 0,
                                 "pend": None, "pend_n": 0}
            elif bound_j is not None and cand_j == bound_j:
                chosen = cand_j
                b["pend"], b["pend_n"] = None, 0      # bound hand won again: streak reset
            elif bound_j is not None and cand_j is None:
                chosen = bound_j
                b["pend"], b["pend_n"] = None, 0
            elif cand_j is not None:
                # challenger (the bound hand is gone, or another hand wins the
                # candidate): rebind only after 5 consecutive frames of it
                if b["pend"] is not None and math.dist(centres[cand_j], b["pend"]) <= gate:
                    b["pend"] = centres[cand_j]
                    b["pend_n"] += 1
                else:
                    b["pend"], b["pend_n"] = centres[cand_j], 1
                if b["pend_n"] >= 5:
                    chosen = cand_j
                else:
                    chosen = bound_j
            else:
                b["missed"] += 1
                b["pend"], b["pend_n"] = None, 0
                if b["missed"] > 20:
                    del bind[key]
            if chosen is not None:
                b2 = bind.get(key)
                if b2 is not None:
                    b2["centre"], b2["missed"] = centres[chosen], 0
                    if chosen == cand_j and bound_j != cand_j:
                        b2["pend"], b2["pend_n"] = None, 0
                used.add(chosen)
                picked[side] = chosen

        def pick(s):
            j = picked.get(s)
            if j is None:
                return None, None
            w = obs.world_all[j] if j < len(obs.world_all) else None
            return pool[j], w

        left, left_w = pick("left")
        right, right_w = pick("right")
        out.append((left, right, left_w, right_w))
    return out


class GamepadControl:
    """Virtual Xbox 360 pad output: one PadUpdate per frame per player.

    With cfg.gamepad_players > 1 (default 1) each detected person gets their own
    PadHand pair, bound to a stable face slot (face identity tracked across
    frames with hand-binding hysteresis - see assign_players), and their own
    virtual pad."""

    def __init__(self, cfg: Config, players: int = 1):
        self.cfg = cfg
        self._assign_state: dict = {}   # face-slot/hand-binding tracks (assign_players)
        self.players = [(PadHand(cfg, cfg.pad_left_fingers, side="left"),
                         PadHand(cfg, cfg.pad_right_fingers, side="right"))
                        for _ in range(players)]
        self.left, self.right = self.players[0]      # player 0 (back-compat)
        self.states = [NEUTRAL] * len(self.players)
        self.state = NEUTRAL                          # player 0's state

    @property
    def gesture(self) -> str:
        return f"left {self.left.pose.pose or '-'} | right {self.right.pose.pose or '-'}"

    def recalibrate(self) -> None:
        for left, right in self.players:
            left.recalibrate()
            right.recalibrate()
        self._assign_state = {}         # fresh face slots/hand bindings after recalibration

    def update(self, obs: AirObservation | None, size: tuple[int, int], t: float) -> list[Command]:
        obs = obs or AirObservation()
        out: list[Command] = []
        for i, (hands, (left, right)) in enumerate(zip(
                assign_players(obs, len(self.players), self._assign_state), self.players)):
            lh, rh, lw, rw = hands
            left.update(lh, lw, size)
            right.update(rh, rw, size)
            st = PadState(*left.stick, *right.stick,
                          frozenset(left.buttons | right.buttons),
                          lt=left.trigger, rt=right.trigger)
            self.states[i] = st
            out.append(PadUpdate(st, player=i))
        self.state = self.states[0]
        return out

    def finish(self) -> list[Command]:
        for left, right in self.players:
            left.pose.reset()
            right.pose.reset()
        self.states = [NEUTRAL] * len(self.players)
        self.state = NEUTRAL
        return [PadUpdate(NEUTRAL, player=i) for i in range(len(self.players))]

    def status(self) -> list[str]:
        s = self.state
        cal = [f"P{i + 1} {n}" for i, (l, r) in enumerate(self.players)
               for n, h in (("left", l), ("right", r)) if h.rest is None]

        def th(h: PadHand) -> str:               # raw thumb: shows whether it is seen moving
            base = "-" if h.thumb_raw is None else f"{h.thumb_raw[0]:+.2f},{h.thumb_raw[1]:+.2f}"
            if h._reach_button:                  # reach-press latch (default button mode)
                return base + f" press:{h._reach_button}"
            return base + (f" pinch:{h._pinch_finger[0]}" if h._pinch_finger else "")

        lines = [f"mode: gamepad   L ({s.lx:+.2f},{s.ly:+.2f}) thumb {th(self.left)}   "
                 f"R ({s.rx:+.2f},{s.ry:+.2f}) thumb {th(self.right)}   "
                 f"LT {s.lt:.2f}  RT {s.rt:.2f}",
                 "BUTTONS: " + (" ".join(sorted(s.buttons)) or "-")]
        for i in range(1, len(self.players)):
            left, right = self.players[i]
            st = self.states[i]
            lines.append(f"P{i + 1}: L ({st.lx:+.2f},{st.ly:+.2f}) thumb {th(left)}   "
                         f"R ({st.rx:+.2f},{st.ry:+.2f}) thumb {th(right)}   "
                         f"LT {st.lt:.2f}  RT {st.rt:.2f}   "
                         + (" ".join(sorted(st.buttons)) or "-"))
        if cal:
            lines.insert(0, "CALIBRATING " + " + ".join(cal)
                         + " hand: hold the imaginary controller still, thumbs resting")
        return lines
