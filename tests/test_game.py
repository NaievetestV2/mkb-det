"""Game mode (keyboard + mouse) and gamepad mode. Hand/face landmarks are SYNTHETIC."""
import math
import subprocess
import sys
import time
import types

import pytest

import synth
from conftest import ROOT
from gesturectl import game_keymap as gk
from gesturectl.commands import (KeyDown, KeyUp, LookVelocity, MouseDown, MouseUp, MoveBy,
                                 PadUpdate, Scroll, Tap, ToggleKeyboard)
from gesturectl.config import Config
from gesturectl.detector import AirObservation
from gesturectl.game_control import (HeadLook, GameControl, GamepadControl, PoseAction,
                                     LOOK_FACE_GAP, LOOK_PITCH_EDGE_BOOST, LOOK_PITCH_EDGE_MAX,
                                     LOOK_PITCH_RANGE_DOWN, PAD_GAP_FRAMES, assign_players,
                                     stick_vector)
from gesturectl.gamepad import NEUTRAL, PadState, RecordingGamepad
from gesturectl.head import head_angles
from gesturectl.hotkeys import GlobalHotkeys
from gesturectl.output import Executor, MotionPump, RecordingBackend
from gesturectl.pipeline import Pipeline

DT = 1 / 30
H = synth.SIZE[1]


FW = 120.0                       # synth.face() is 120 px wide


def to3d(pts):
    """Flat 'world' points from 2D ones (enough for joint angles in tests)."""
    return [(x / 1000, y / 1000, 0.0) for x, y in pts]


class Driver:
    def __init__(self, control, world=False):
        self.c, self.t, self.out, self.world = control, 0.0, [], world

    def frame(self, left=None, right=None, face=None, n=1):
        for _ in range(n):
            hands = {k: v for k, v in (("left", left), ("right", right)) if v is not None}
            world = {k: to3d(v) for k, v in hands.items()} if self.world else {}
            self.out += self.c.update(AirObservation(face, hands, world), synth.SIZE, self.t)
            self.t += DT
        return self

    def up(self, left=None, right=None, face=None, dz=0.03, n=1):
        """Like frame(), but the thumb tip is lifted `dz` off the palm plane (world
        units) - the physical 'thumb off the cap' that presses nothing but frees the
        thumb to land on a button."""
        for _ in range(n):
            hands = {k: v for k, v in (("left", left), ("right", right)) if v is not None}
            world = {}
            for k, v in hands.items():
                w = [list(p) for p in to3d(v)]
                w[4][2] += dz
                world[k] = [tuple(p) for p in w]
            self.out += self.c.update(AirObservation(face, hands, world), synth.SIZE, self.t)
            self.t += DT
        return self

    def inputs(self):
        return [c for c in self.out if not isinstance(c, (MoveBy, LookVelocity, PadUpdate))]

    def clear(self):
        self.out = []
        return self


def walk_hand(dx_user=0.0, dy=0.0, name="open"):
    """Left hand moved by (dx_user, dy) FACE WIDTHS as the user sees it (mirrored preview)."""
    return synth.pose(name, offset=(-dx_user * FW, dy * FW))


def game(**cfg):
    return Driver(GameControl(Config(**cfg)))


FACE = synth.face()


def start_walking(d, name="open"):
    return d.frame(left=walk_hand(name=name), face=FACE, n=10)   # rest place learnt


# --- pose maps -------------------------------------------------------------------------
def test_default_maps_are_valid():
    for m in (gk.GAME_LEFT_DEFAULT, gk.GAME_RIGHT_DEFAULT):
        gk.parse_map(m, gk.validate_game_action)
    for m in (gk.PAD_LEFT_DEFAULT, gk.PAD_RIGHT_DEFAULT):
        gk.parse_fingers(m)


@pytest.mark.parametrize("action, ok", [
    ("walk", True), ("sprint", True), ("sneak", True), ("rest", True), ("key:space", True),
    ("key:ctrl+w", True), ("tap:f5", True), ("tap:e", True), ("mouse:left", True),
    ("mouse:middle", True), ("scroll:down", True), ("mouse:side", False), ("scroll:left", False),
    ("tap:", False), ("tap:ctrl+e", False), ("pen", False), ("stick", False), ("pad:a", False)])
def test_validate_game_action(action, ok):
    if ok:
        gk.validate_game_action(action)
    else:
        with pytest.raises(ValueError):
            gk.validate_game_action(action)


@pytest.mark.parametrize("fingers, ok", [
    ({"middle": "a", "open": "start"}, True), ({"index": "rb", "pinky": "up"}, True),
    ({"thumb": "a"}, False), ({"middle": "z"}, False), ({"middle": "pad:a"}, False)])
def test_parse_fingers(fingers, ok):
    if ok:
        assert gk.parse_fingers(fingers) == fingers
    else:
        with pytest.raises(ValueError):
            gk.parse_fingers(fingers)


@pytest.mark.parametrize("bad", [{"walk_keys": "wasdx"}, {"walk_keys": "w a "}, {"sprint_key": "hyper"},
                                 {"look_deadzone": 0.2, "look_range": 0.1},
                                 {"look_deadzone": 0.9}, {"look_deadzone_y": 0.5},
                                 {"look_recenter": 0.1},
                                 {"walk_deadzone": 1.5}, {"game_left_poses": {"open": "pad:a"}},
                                 {"pad_right_fingers": {"thumb": "a"}}, {"look_invert_y": 1},
                                 {"stick_deadzone": 0.5}, {"wink_ratio": 0.9}])
def test_config_rejects_bad_game_values(bad):
    with pytest.raises(ValueError):
        Config.from_dict(bad)


def test_config_game_maps_merge_with_defaults():
    cfg = Config.from_dict({"game_right_poses": {"fist": "key:f"}})
    assert cfg.game_right_poses["fist"] == "key:f"
    assert cfg.game_right_poses["index"] == "mouse:right"


# --- building blocks -----------------------------------------------------------------
def test_pose_action_hold_edge_walk_at_once_and_release_on_loss():
    pa = PoseAction({"fist": "mouse:left", "open": "walk"}, hold=0.3)
    assert pa.update("fist", 0.0) == ("rest", False)
    assert pa.update("fist", 0.29) == ("rest", False)
    assert pa.update("fist", 0.31) == ("mouse:left", True)
    assert pa.update("fist", 0.40) == ("mouse:left", False)
    assert pa.update(None, 0.43) == ("rest", False)           # hand gone: at once
    assert pa.update("open", 0.5) == ("walk", True)            # walking needs no hold
    left = PoseAction({"thumb": "tap:e"}, hold=0.3, default="walk")
    assert left.update("index+middle", 0.0) == ("walk", True)  # unmapped left pose walks


def test_stick_vector_dead_zone_and_saturation():
    assert stick_vector((0.03, 0.0), 0.05, 0.12) == (0.0, 0.0)
    x, y = stick_vector((0.0, -0.085), 0.05, 0.12)
    assert x == 0 and y == pytest.approx(-0.5)
    x, y = stick_vector((1.0, 1.0), 0.05, 0.12)
    assert x == pytest.approx(2 ** -0.5) and y == pytest.approx(2 ** -0.5)


def settle(fs, face, frames=30, t0=0.0):
    t = t0
    for _ in range(frames):
        out = fs.update(face, t)
        t += DT
    return out, t


def follow(look, face, frames=30, t0=0.0):
    """Feed one face for some frames; return (total follow dx, dy, last speed, t)."""
    t, tx, ty, v = t0, 0.0, 0.0, (0.0, 0.0)
    for _ in range(frames):
        dx, dy, vx, vy = look.update(face, t)
        tx, ty, v = tx + dx, ty + dy, (vx, vy)
        t += DT
    return tx, ty, v, t


def calibrated(cfg=None):
    look = HeadLook(cfg or Config())
    *_, t = follow(look, synth.face())
    assert not look.calibrating
    return look, t


def test_view_turns_only_past_the_deadband_and_stops_at_centre():
    """Stick semantics (user redesign after play5/6): inside look_deadzone the view does
    not move at all (room to correct aim); leaning the head past it turns continuously
    at a rate weighted by the deflection; head back at centre, the turn stops at once
    (no parked offset, no catch-up - the heading simply stays where it rotated to)."""
    cfg = Config()
    look, t = calibrated(cfg)
    turn = cfg.look_deadzone + 0.5 * (cfg.look_range - cfg.look_deadzone)   # half deflection
    *_, v_last, t = follow(look, synth.face(nose=(-turn * FW, 0)), frames=int(2 / DT), t0=t)     # user turns right (ramp settled)
    expect = cfg.look_speed * (0.5 ** cfg.look_curve)
    assert v_last[0] == pytest.approx(expect, rel=0.05) and v_last[1] == 0
    _, _, v_last, t = follow(look, synth.face(), t0=t)                        # head back to centre
    assert v_last == (0.0, 0.0)                                               # turn stopped, no drift home


def test_yaw_rate_ramps_up_while_held_and_releases_cleanly():
    """Tracky Mouse's joystick ramp (and eViacam's velocity low-pass): a held lean's rate
    eases up over ~1 s instead of stepping at the 10 fps frame rate (play13 warping), and
    stops cleanly when the head comes back inside the deadband - no decay tail."""
    look, t = calibrated()
    rates = []
    for _ in range(30):
        *_, vx, vy = look.update(synth.face(nose=(-0.5 * FW, 0)), t)
        rates.append(vx)
        t += DT
    assert rates[-1] > rates[10] > rates[2] >= 0          # still ramping while held
    for _ in range(20):
        *_, vx, vy = look.update(synth.face(), t)
        t += DT
    assert vx == 0.0                                      # released, no tail


def test_small_turns_inside_the_deadband_do_not_move():
    look, t = calibrated()
    *_, v, t = follow(look, synth.face(nose=(-0.04 * FW, 0)), t0=t)   # inside the 0.05 deadband
    assert v == (0.0, 0.0)
    *_, v, _ = follow(look, synth.face(nose=(-0.14 * FW, 0)), t0=t)   # just past it: a creep
    assert 0 < v[0] < 0.05 * Config().look_speed


def test_nodding_pitches_the_view_and_stays_there():
    """Pitch follows (bounded axis): a held nod pitches the view partway and STAYS -
    under rate pitch a held nod during a left turn spun the view for 12.5 s (play8)."""
    cfg = Config()
    look, t = calibrated(cfg)
    nod = cfg.look_deadzone_y + 0.5 * (cfg.look_range_y - cfg.look_deadzone_y)
    _, ty, v, t = follow(look, synth.face(nose=(0, -nod * FW)), t0=t)    # up-nod (down has its own range)
    assert ty == pytest.approx(-0.5 * cfg.look_pitch_follow, rel=0.15)  # pitched halfway up
    assert v == (0.0, 0.0)                                               # follow, not rate
    _, ty2, _, _ = follow(look, synth.face(nose=(0, -nod * FW)), t0=t)   # nod held still...
    assert abs(ty2) < 5                                                  # ...view stays put


def test_full_deflection_gives_full_rate_at_the_wide_edge():
    cfg = Config()
    look, t = calibrated(cfg)
    dx, dy, (vx, vy), _ = follow(look, synth.face(nose=(-0.85 * FW, 0)), frames=int(3 / DT), t0=t)
    assert (dx, dy) == (0.0, 0.0)                                    # pure rate, no follow jumps
    assert vx == pytest.approx(cfg.look_speed, rel=0.05) and vy == 0           # at the wide edge: full rate
    # held there for 10 s more: by default the chase is retired (look_recenter past the
    # valid edge), so the head stays leaned, the neutral stays put, and the rate holds -
    # turning around is repeated pushes (lean, return, lean), not one twisted hold.
    neutral0 = look.head.neutral
    *_, v, _ = follow(look, synth.face(nose=(-0.85 * FW, 0)), frames=int(10 / DT), t0=t)
    assert look.head.neutral == neutral0
    assert v[0] == pytest.approx(cfg.look_speed, rel=0.05)


def test_view_stops_when_the_head_comes_back_to_neutral():
    """No park and no catch-up (the old follow model's slack-park measured in play5 -
    view sat ~43% of a range off-centre while the head was forward - and the
    move-pause-move-again stutter reported in play6): head leaned = turning at a
    steady rate, head back at centre = stopped within a few frames of slew."""
    cfg = Config()
    look, t = calibrated(cfg)
    _, ty, v, t = follow(look, synth.face(nose=(0, 0.5 * FW)), frames=90, t0=t)   # nod past the pitch range
    # past look_range_y the edge boost keeps gaining travel, capped at EDGE_MAX x follow
    assert ty == pytest.approx(LOOK_PITCH_EDGE_MAX * cfg.look_pitch_follow, rel=0.1) and v == (0.0, 0.0)
    *_, v, t = follow(look, synth.face(), frames=30, t0=t)           # head back at centre
    assert v[0] == pytest.approx(0, abs=1) and v[1] == pytest.approx(0, abs=1)
    assert abs(look.value[1]) < 0.05                                 # stopped, nothing parked


def test_jitter_inside_the_deadband_does_not_move():
    look, t = calibrated()
    total = 0.0
    for i in range(60):
        *_, vx, vy = look.update(synth.face(nose=(0.4 if i % 2 else -0.4, 0.4)), t)   # +-0.003 fw
        total += abs(vx) + abs(vy)
        t += DT
    assert total == 0


def test_leaning_or_sitting_back_does_not_turn_the_view():
    """An older version turned the view when the user leaned or sat back (bug report)."""
    look, t = calibrated()
    moved = [(x * 0.5 + 100, y * 0.5 + 60) for x, y in synth.face()]   # further away + shifted
    dx, dy, v, _ = follow(look, moved, t0=t)
    assert (dx, dy, v) == (0.0, 0.0, (0.0, 0.0))


def test_losing_the_face_does_not_jump_the_view():
    look, t = calibrated()
    _, _, _, t = follow(look, None, frames=5, t0=t)
    dx, dy, vx, vy = look.update(synth.face(nose=(-0.2 * FW, 0)), t)   # back, head turned
    assert dx == 0 and dy == 0 and vx == pytest.approx(0, abs=1) and vy == pytest.approx(0, abs=1)
    _, _, v, _ = follow(look, synth.face(nose=(-0.2 * FW, 0)), frames=30, t0=t + DT)
    assert 0 < v[0] < 0.2 * Config().look_speed       # then it ramps to rate, never a whip


def test_a_brief_dropout_keeps_the_head_position():
    """The camera loses the face for a frame now and then (measured: every other frame
    in one run). Forgetting the stick position on EVERY missing frame re-anchored the
    deflection from raw values each time, so jitter drove the view while sitting still
    (user report: "rotates all around when I'm not moving")."""
    look, t = calibrated()
    *_, v, t = follow(look, synth.face(nose=(-0.25 * FW, 0)), t0=t)   # leaned: turning
    defl, value = list(look.defl), look.value
    assert v[0] > 0
    dx, dy, vx, vy = look.update(None, t)
    assert (dx, dy, vx, vy) == (0.0, 0.0, 0.0, 0.0)   # the view stops without a face
    assert look.defl == defl and look.value == value   # but the stick position is kept
    dx, dy, vx, vy = look.update(synth.face(nose=(-0.25 * FW, 0)), t + DT)
    assert vx == pytest.approx(v[0], rel=0.05)         # resumes at the same rate, no jump
    assert look.defl[0] == pytest.approx(defl[0], abs=0.001)


def test_a_face_gone_for_good_is_forgotten():
    """After LOOK_FACE_GAP without a face the position is dropped, so someone who looks
    away and comes back differently does not fling the view (the original no-jump rule)."""
    look, t = calibrated()
    *_, t = follow(look, synth.face(nose=(-0.1 * FW, 0)), t0=t)
    for _ in range(int(LOOK_FACE_GAP / DT) + 2):
        look.update(None, t)
        t += DT
    assert look.defl is None                          # gone for good
    dx, dy, vx, vy = look.update(synth.face(nose=(-0.2 * FW, 0)), t)
    assert (dx, dy, vx, vy) == (0.0, 0.0, 0.0, 0.0)    # back elsewhere: re-anchor, still no jump
    _, _, v, _ = follow(look, synth.face(nose=(-0.2 * FW, 0)), frames=30, t0=t + DT)
    assert v[0] > 0                                    # then the stick takes over from there


def test_invert_y_and_recalibrate():
    cfg = Config(look_invert_y=True)
    look, t = calibrated(cfg)
    _, ty, _, t = follow(look, synth.face(nose=(0, 0.08 * FW)), t0=t)
    assert ty < 0                                               # down is up when inverted
    look.recalibrate()
    assert look.calibrating
    assert look.update(synth.face(nose=(0, 60)), t) == (0.0, 0.0, 0.0, 0.0)


def test_calibration_waits_for_a_still_head():
    """Turning the head while the program starts must not become the neutral: a neutral
    taken mid-turn makes the view drift or spin for ever (user report)."""
    look, t = HeadLook(Config()), 0.0
    for i in range(30):                             # turning the head the whole time
        look.update(synth.face(nose=(-40 if i % 2 else 40, 0)), t)
        t += DT
    assert look.calibrating                         # no neutral was taken from a moving head
    *_, t = follow(look, synth.face(), t0=t)        # then look straight ahead, still
    assert not look.calibrating


def test_calibration_never_gets_stuck_when_the_head_keeps_moving():
    look, t = HeadLook(Config()), 0.0
    for i in range(160):                            # never still, for about 5 seconds
        look.update(synth.face(nose=(-60 if i % 2 else 60, 0)), t)
        t += DT
    assert not look.calibrating                     # a neutral is used anyway, never stuck


def test_calibration_give_up_uses_the_longest_still_stretch():
    """With a second person in the room the head angle flickered every frame, so no run
    ever reached 20 still frames and the give-up latched onto the single frame it stopped
    on: the neutral came out 11 degrees off and the view sat offset all session
    (user report: "still rotates all around when I'm not moving")."""
    look, t = HeadLook(Config()), 0.0
    for _ in range(19):                             # a steady head, but never 20 in a row
        look.update(synth.face(nose=(-30, 0)), t)
        t += DT
    for i in range(131):                            # then constant flicker up to the give-up
        look.update(synth.face(nose=(-60 if i % 2 else 60, 0)), t)
        t += DT
    assert not look.calibrating
    for _ in range(28):                             # back to the steady pose; the smoothed
        look.update(synth.face(nose=(-30, 0)), t)   # signal needs ~20 frames to converge
        t += DT
    # the neutral IS that pose: at most the dead zone is left over (0.03/0.28 = 0.107).
    # A neutral taken from a flicker frame would read 0.65..1.1 here (flicker sat
    # 0.07 fw from this pose).
    assert abs(look.value[0]) < 0.15


def test_a_posture_that_stays_put_becomes_the_new_neutral():
    """Sitting still is not still over a session: the head sank ~0.1 face widths over
    15 minutes of play (measured) - more than the whole up range - so a neutral taken
    at the start left the view on the ground and "up" unreachable by the end."""
    cfg = Config()
    look, t = calibrated(cfg)
    face = synth.face(nose=(0, 0.05 * FW))             # a little lower than at calibration
    for _ in range(int(400 / DT)):                     # 400 s of play in that posture
        look.update(face, t)
        t += DT
    assert abs(look.value[1]) < 0.02                   # neutral followed: no slow sink


def test_a_settled_pitch_posture_within_the_sink_guard_becomes_neutral():
    """live_play14: the working pitch sat ~+0.1 fw from the calibration neutral for
    minutes (settling in / leaning toward the screen). 1.5x the pitch deadband was
    0.045 fw, so pitch drift never engaged and pitch_pos parked ~+30 px pitched down -
    nods moved it only +-15 px around the park and looking up/down felt dead. The pitch
    drift guard is the measured sink size (LOOK_DRIFT_PITCH_GUARD)."""
    cfg = Config()
    look, t = calibrated(cfg)
    face = synth.face(nose=(0, 0.10 * FW))              # settled ~0.10 fw below neutral pitch
    for _ in range(int(40 / DT)):                       # past the drift warm-up: parked
        look.update(face, t)
        t += DT
    assert look.pitch_pos > 20                          # the park the user felt
    for _ in range(int(300 / DT)):                      # keep sitting there: drift absorbs it
        look.update(face, t)
        t += DT
    assert abs(look.value[1]) < 0.05
    assert abs(look.pitch_pos) < 5                      # view back at level in the settled posture


def test_hard_nod_past_the_comfort_range_keeps_gaining_pitch_travel():
    """Play15 live request: ordinary nods follow as before, but a hard nod toward the
    detection limit must keep gaining view pitch instead of saturating at
    look_range_y ("if I nod when detection is about to break it should go up or
    down even more") - capped at LOOK_PITCH_EDGE_MAX x follow."""
    cfg = Config()
    look, t = calibrated(cfg)
    *_, t = follow(look, synth.face(nose=(0, -cfg.look_range_y * FW)), t0=t)   # up-nod at the range
    assert look.pitch_pos == pytest.approx(-cfg.look_pitch_follow, rel=0.1)
    # down side: the eye-pitch measure saturates near +0.18 fw (play18), so its
    # range is half-size - a natural hard down-nod already reaches the edge cap,
    # while a nod at the down-range itself sits at plain follow on that range.
    *_, t = follow(look, synth.face(nose=(0, 0.18 * FW)), frames=90, t0=t)
    assert look.pitch_pos == pytest.approx(LOOK_PITCH_EDGE_MAX * cfg.look_pitch_follow, rel=0.1)
    *_, t = follow(look, synth.face(nose=(0, LOOK_PITCH_RANGE_DOWN * FW)), frames=60, t0=t)
    assert look.pitch_pos == pytest.approx(cfg.look_pitch_follow, rel=0.1)


def test_gui_cursor_mode_steers_the_pointer_and_suppresses_walking():
    """Inventory/chat navigation (play15): the "gui" pose toggles a mode where head
    deflection drives the pointer (LookVelocity at cursor gain, no pitch follow dy)
    and the walk stick is suppressed - right-hand clicks/scrolls still work."""
    d = game()
    d.frame(face=FACE, n=40)
    d.frame(left=synth.pose("middle+ring"), face=FACE, n=30)
    assert d.c.gui_mode
    d.clear()
    d.frame(face=synth.face(nose=(-0.4 * FW, 0.2 * FW)), n=10)           # head turned + nodded
    lv = [c for c in d.out if isinstance(c, LookVelocity)]
    assert lv[-1].vx > 100 and lv[-1].vy > 0 and lv[-1].dy == 0
    d.clear()
    d.frame(left=walk_hand(dy=-0.9), face=FACE, n=15)                    # stick pushed "forward"
    assert not [c for c in d.inputs() if isinstance(c, KeyDown)]         # ...but no walking keys
    d.frame(face=FACE, n=5)
    d.frame(left=synth.pose("middle+ring"), face=FACE, n=30)             # toggle back off
    assert not d.c.gui_mode


def test_gui_keyboard_pose_and_easy_esc_pose():
    """Left thumb+index toggles the on-screen keyboard (chat/search typing in GUIs);
    left index+middle (an easy V) is the alternative Esc beside thumb+pinky."""
    d = game()
    d.frame(face=FACE, n=40)
    d.frame(left=synth.pose("thumb+index"), face=FACE, n=30)
    assert any(isinstance(c, ToggleKeyboard) for c in d.out)
    d.clear()
    d.frame(left=synth.pose("index+middle"), face=FACE, n=30)
    assert Tap("esc") in d.out


def test_ring_and_pinky_count_extended_at_relaxed_curls():
    """Ring/pinky often cannot reach the 95-degree straight band in isolation
    (shared extensors - play15 live): a ring bent ~110 degrees still counts as
    extended in 3D, and a short 2D reach counts in the 2D fallback."""
    from gesturectl.hand_pose import PoseTracker, finger_curl

    pts = [list(p) for p in synth.hand(ring=True, pinky=True)]
    pip = pts[14]
    c, s = math.cos(math.radians(95)), math.sin(math.radians(95))
    for i in (15, 16):      # bend the ring tip segment ~95 degrees at the PIP joint
        dx, dy = pts[i][0] - pip[0], pts[i][1] - pip[1]
        pts[i] = [pip[0] + dx * c - dy * s, pip[1] + dx * s + dy * c]
    w = [tuple(p) + (0.0,) for p in pts]
    curl = finger_curl(w, (0, 13, 14, 15, 16))
    assert 95.0 < curl < 120.0                       # the unrelaxed band would call it folded
    pose = PoseTracker().raw(synth.hand(ring=True, pinky=True), w)
    assert "ring" in pose.split("+") and "pinky" in pose.split("+")

    pts2 = [list(p) for p in synth.hand(ring=True)]
    wrist, pip2 = pts2[0], pts2[14]
    ux, uy = pip2[0] - wrist[0], pip2[1] - wrist[1]
    n = math.hypot(ux, uy)
    pts2[16] = [wrist[0] + ux / n * (0.94 * n), wrist[1] + uy / n * (0.94 * n)]   # 94% of PIP reach
    pose2 = PoseTracker().raw([tuple(p) for p in pts2])
    assert "ring" in pose2.split("+")


def test_evdev_pad_writes_map_state_to_axes_buttons_hat():
    """Linux virtual pad (gamepad._Evdev360Pad): PadState -> evdev writes.
    vgamepad 0.2.0's Linux backend creates no kernel device (measured), so
    Linux ships this native mapping instead; Windows keeps vgamepad."""
    pytest.importorskip("evdev")
    from evdev import ecodes
    from gesturectl.gamepad import PadState, _pad_writes

    w = {(t, c): v for t, c, v in _pad_writes(PadState(
        lx=1.0, ly=-1.0, lt=0.5, buttons=frozenset({"a", "up", "right"})))}
    assert w[(ecodes.EV_ABS, ecodes.ABS_X)] == 32767
    assert w[(ecodes.EV_ABS, ecodes.ABS_Y)] == -32767       # ly down-positive: stick up = -max
    assert w[(ecodes.EV_ABS, ecodes.ABS_Z)] == 128          # round(0.5 * 255)
    assert w[(ecodes.EV_ABS, ecodes.ABS_HAT0X)] == 1
    assert w[(ecodes.EV_ABS, ecodes.ABS_HAT0Y)] == -1
    assert w[(ecodes.EV_KEY, ecodes.BTN_A)] == 1 and w[(ecodes.EV_KEY, ecodes.BTN_B)] == 0


def test_a_turn_held_far_keeps_turning_at_near_full_rate():
    """Holding the head far turned (inside the valid range) is how a long turn is asked
    for on the wide grid: the deflection stays near the top of the range and the view
    keeps turning at near-full rate indefinitely - no saturation pause, no chase needed.
    Turning around is repeated pushes: lean, return to centre, lean again."""
    cfg = Config()
    look, t = calibrated(cfg)
    face = synth.face(nose=(-0.8 * FW, 0))             # far lean, inside valid range, held still
    for _ in range(int(60 / DT)):
        look.update(face, t)
        t += DT
    _, _, vx, vy = look.update(face, t)
    assert 0 < vx <= cfg.look_speed and vy == 0         # still turning, bounded by the cap
    assert abs(look.defl[0]) < cfg.look_range           # deflection held at the lean, not chased away


def test_status_says_why_the_view_stopped():
    """User question: "if turning stops it either means it can't detect the face or the
    face is not moved yet" - the preview has to tell those apart."""
    d = game()
    d.frame(face=FACE, n=30)
    assert any("look x" in line for line in d.c.status())
    d.frame(face=None, n=2)
    assert any("FACE LOST" in line for line in d.c.status())
    d.c.recalibrate()
    assert any("CALIBRATING" in line for line in d.c.status())


def test_head_is_a_stick_deadband_then_weighted_turn():
    """Stick semantics: inside the deadband a casual turn does nothing (room for error);
    leaned further, the view turns continuously at a rate weighted by the deflection -
    the user holds the lean to keep turning, recentres the head to stop."""
    cfg = Config()
    look, t = calibrated(cfg)
    _, _, v, t = follow(look, synth.face(nose=(-0.04 * FW, 0)), t0=t)     # ~3 deg, in the deadband
    assert v == (0.0, 0.0)
    _, _, v, _ = follow(look, synth.face(nose=(-0.2 * FW, 0)), t0=t)      # ~15 deg lean
    assert 0 < v[0] < cfg.look_speed                 # turning, weighted - not full rate yet


def test_beyond_the_valid_yaw_range_the_view_freezes():
    """Play9: at raw yaw ~-1.1 fw (near-profile) the landmarks themselves whipped (raw
    pitch swung 0.28 fw in half a second) and the view followed the garbage. Past
    LOOK_YAW_VALID from the calibration heading the view freezes - the table edge a
    physical mouse stops at - keeping the stick state, and resumes on return."""
    look, t = calibrated()
    *_, v, t = follow(look, synth.face(nose=(-0.5 * FW, 0)), t0=t)   # turning, inside valid range
    assert v[0] > 0
    for _ in range(6):                                        # out to near-profile: the filter
        look.update(synth.face(nose=(-1.1 * FW, 0)), t)       # settles past the valid limit...
        t += DT
    defl = list(look.defl)
    assert look.update(synth.face(nose=(-1.1 * FW, 0)), t) == (0.0, 0.0, 0.0, 0.0)   # ...and freezes
    assert look.defl == defl                                          # state kept, not chased
    *_, v, _ = follow(look, synth.face(nose=(-0.5 * FW, 0)), t0=t + DT)
    assert v[0] > 0                                                   # resumes inside the range


def test_returning_to_screen_centre_stops_the_turn_after_a_chase():
    """After the centre has chased a long turn, bringing the head physically back to the
    calibration heading must stop the view - not read as a large opposite deflection and
    spin it backwards (play9 t=113.9: vx flipped to full opposite on return). Tested on a
    deliberately narrow custom grid, since the default wide grid retires the chase."""
    cfg = Config(look_range=0.4, look_recenter=0.6)
    look, t = calibrated(cfg)
    *_, v, t = follow(look, synth.face(nose=(-0.75 * FW, 0)), frames=int(3 / DT), t0=t)  # long turn, centre chases
    assert v[0] > 0 and look.head.neutral[0] > 0.15                      # centre followed the head
    *_, v, _ = follow(look, synth.face(), frames=6, t0=t)                # head back to screen centre
    assert v[0] == pytest.approx(0, abs=1)                               # stopped, no unwind spin


def test_yaw_eases_off_at_full_pitch():
    """At full pitch travel (near Minecraft's ±89.89 clamp) yaw becomes spin-around-your-
    feet; the yaw rate is damped there (gimbal zone), full rate at level pitch."""
    cfg = Config()
    look, t = calibrated(cfg)
    *_, v, _ = follow(look, synth.face(nose=(-0.3 * FW, 0.5 * FW)), frames=90, t0=t)   # yawed + fully nodded down
    assert look.pitch_pos == pytest.approx(LOOK_PITCH_EDGE_MAX * cfg.look_pitch_follow, abs=5)
    assert v[0] == pytest.approx(0, abs=1)     # fully damped at the clamp - clamped, never reversed


def test_pitch_measure_ignores_the_yaw_droop():
    """Play8: turning far left drooped the old forehead/chin pitch measure by ~0.1 fw
    (corr(yaw,pitch) +0.43 on the user's recordings - the view corkscrewed while turning).
    The eye-line pitch measure stays flat under the same constructed yaw geometry, while
    a real nod (nose moving down) still reads as pitch."""
    def pts(nose, chin_x, fore_x, cl, cr):
        p = [(320.0, 240.0)] * 478
        p[234], p[454] = cl, cr
        p[10], p[152] = (fore_x, 170.0), (chin_x, 350.0)
        p[33], p[263] = (260.0, 220.0), (380.0, 220.0)
        p[1] = nose
        return p
    yaw0, pitch0 = head_angles(pts((320, 270), 320, 320, (260, 260), (380, 260)))
    yaw1, pitch1 = head_angles(pts((262, 272), 352, 296, (292, 254), (378, 264)))
    assert abs(yaw1 - yaw0) > 0.3                    # genuinely yawed in the construction
    assert abs(pitch1 - pitch0) < 0.06               # ...but pitch barely moves
    _, pitch2 = head_angles(pts((320, 294), 320, 320, (260, 260), (380, 260)))
    assert pitch2 - pitch0 > 0.15                    # a real nod still reads clearly


def test_still_head_jitter_at_two_metres_does_not_move():
    """Jitter of a face seen far away is about 0.005 face widths; the deadband swallows it."""
    look, t = calibrated()
    total = 0.0
    for i in range(60):
        *_, vx, vy = look.update(synth.face(nose=(0.6 if i % 2 else -0.6, 0.6)), t)
        total += abs(vx) + abs(vy)
        t += DT
    assert total == 0


# --- game mode: walking -------------------------------------------------------------
@pytest.mark.parametrize("dx, dy, keys", [(0, -0.5, ["w"]), (0, 0.5, ["s"]), (-0.5, 0, ["a"]),
                                          (0.5, 0, ["d"]), (0.5, -0.5, ["w", "d"]),
                                          (0.1, -0.1, [])])
def test_walk_directions(dx, dy, keys):
    d = start_walking(game())
    assert d.inputs() == []                                    # rest place learnt, standing
    d.frame(left=walk_hand(dx, dy), face=FACE, n=3)
    assert sorted(d.c.keys) == sorted(keys)


def test_walking_is_measured_from_the_face_not_the_image():
    """Leaning (face and hand move together) does not walk."""
    d = start_walking(game())
    lean = 0.8 * FW
    face = synth.face(nose=(lean, 0))
    face = [(x + lean, y) if i != 1 else (x, y) for i, (x, y) in enumerate(face)]
    d.frame(left=synth.pose("open", offset=(lean, 0)), face=face, n=3)
    assert d.c.keys == []


def test_walk_rest_is_not_latched_from_a_moving_hand():
    """Play5: the left hand entered the frame already sweeping up/down to walk with.
    The rest give-up latched mid-sweep (from the one sample a reset had just kept), so
    every later sweep extreme read as full forward/back - "walking got worse". A sweep
    never holds still for REST_FRAMES, so no rest may be learnt from one; holding the
    hand still afterwards still learns it (the README startup flow)."""
    d = game()
    for i in range(60):                                   # well past the old give-up cap
        d.frame(left=walk_hand(0, 1.5 * math.sin(i * 0.5)), face=FACE, n=1)
    assert d.c.stick.rest is None and d.c.keys == []      # never latched, never walked
    d.frame(left=walk_hand(), face=FACE, n=10)            # hold still at the rest place
    assert d.c.stick.rest is not None and d.c.keys == []
    d.frame(left=walk_hand(0, -0.5), face=FACE, n=3)      # and now walking works
    assert sorted(d.c.keys) == ["w"]


def test_walk_rest_give_up_uses_a_truly_still_stretch():
    """A hand resting with slight jitter never collects 8 samples within REST_SLACK of a
    fixed median if it wanders slowly, so the give-up may use the longest TRULY still
    stretch (>=5 frames, <0.06 fw spread). A sweep's turning points drift 0.15+ fw through
    any 5-frame window (play5 measured) and can never qualify - see the sweep test above."""
    d = game()
    for i in range(40):                                   # moving hand first (seen builds up)
        d.frame(left=walk_hand(0, 1.2 * math.sin(i * 0.6)), face=FACE, n=1)
    assert d.c.stick.rest is None
    for i in range(6):                                    # then resting with slight jitter
        d.frame(left=walk_hand(0, 0.02 if i % 2 else -0.02), face=FACE, n=1)
    assert d.c.stick.rest is not None                     # learnt via the give-up stretch
    d.frame(left=walk_hand(0, -0.5), face=FACE, n=3)
    assert sorted(d.c.keys) == ["w"]


def test_rest_place_survives_pose_changes_and_short_loss():
    d = start_walking(game())
    d.frame(left=walk_hand(0, -0.5, "fist"), face=FACE, n=3)   # fist = sprint, same rest place
    assert sorted(d.c.keys) == ["ctrl", "w"]
    d.frame(face=FACE, n=5).frame(left=walk_hand(0, -0.5), face=FACE, n=3)
    assert d.c.keys == ["w"]


def test_walk_keys_have_hysteresis_and_release():
    d = start_walking(game())
    d.frame(left=walk_hand(0, -0.40), face=FACE, n=3)
    assert d.c.keys == ["w"]
    d.frame(left=walk_hand(0, -0.30), face=FACE, n=3)          # below 0.35 but above 0.245: keep
    assert d.c.keys == ["w"]
    d.frame(left=walk_hand(0, -0.15), face=FACE, n=3)
    assert d.c.keys == [] and d.inputs() == [KeyDown("w"), KeyUp("w")]


def test_sneak_adds_its_key_and_recalibrate_relearns_rest():
    d = start_walking(game(), "index")
    assert d.c.keys == ["shift"]
    d.c.recalibrate()
    assert d.c.stick.rest is None and d.c.look.calibrating


def test_azerty_walk_keys():
    d = start_walking(game(walk_keys="zqsd"))
    d.frame(left=walk_hand(-0.5, -0.5), face=FACE, n=3)
    assert sorted(d.c.keys) == ["q", "z"]


def test_menu_pose_stops_walking():
    d = start_walking(game())
    d.frame(left=walk_hand(0, -0.5), face=FACE, n=3)
    d.frame(left=synth.pose("thumb+middle"), face=FACE, n=15)
    assert KeyUp("w") in d.inputs() and Tap("e") in d.inputs() and d.c.keys == []


# --- game mode: actions ----------------------------------------------------------------
def test_right_fist_holds_attack_until_pose_changes():
    d = game().frame(right=synth.pose("fist"), n=15)
    assert d.inputs() == [MouseDown("left")]
    d.frame(right=synth.pose("open"), n=3)
    assert d.inputs() == [MouseDown("left"), MouseUp("left")]


def test_jump_while_walking_both_hands_at_once():
    d = start_walking(game())
    d.frame(left=walk_hand(0, -0.5), right=synth.pose("index+middle"), face=FACE, n=15)
    assert set(d.c.keys) == {"w", "space"}


def test_taps_and_scroll_fire_once_per_pose():
    d = game().frame(left=synth.pose("thumb+middle"), right=synth.pose("index+pinky"), n=40)
    assert sorted(map(repr, d.inputs())) == sorted(map(repr, [Tap("e"), Scroll(-1)]))
    d.frame(left=synth.pose("open"), right=synth.pose("open"), n=4)
    d.frame(left=synth.pose("pinky"), right=synth.pose("thumb+index"), n=15)
    assert Tap("f5") in d.inputs() and Scroll(1) in d.inputs()


def test_hand_leaving_releases_its_inputs_at_once():
    d = start_walking(game())
    d.frame(right=synth.pose("fist"), left=walk_hand(0, -0.5), face=FACE, n=15)
    d.clear().frame(face=FACE, n=1)                            # both hands gone, one frame
    assert sorted(map(repr, d.inputs())) == sorted(map(repr, [KeyUp("w"), MouseUp("left")]))


def test_finish_releases_everything():
    d = start_walking(game())
    d.frame(left=walk_hand(0, -0.5), right=synth.pose("fist"), face=FACE, n=15)
    out = d.c.finish()
    assert set(map(repr, out)) == {repr(KeyUp("w")), repr(MouseUp("left")),
                                   repr(LookVelocity(0.0, 0.0))}
    assert d.c.keys == [] and d.c.buttons == []


def test_poses_with_3d_points_match_2d():
    d = Driver(GameControl(Config()), world=True).frame(right=synth.pose("fist"), n=15)
    assert d.inputs() == [MouseDown("left")]


# --- game mode: looking ------------------------------------------------------------------
def looks(d):
    return [c for c in d.out if isinstance(c, LookVelocity)]


def test_game_sends_look_every_frame_pure_rate():
    cfg = Config()
    d = game().frame(face=synth.face(), n=25)                   # calibration
    d.clear().frame(face=synth.face(nose=(-100, 0)), n=int(3 / DT))      # 3 s (rate ramp settled), head leaned far right
    v = looks(d)
    assert len(v) == int(3 / DT)                                         # one every frame
    assert all(x.dx == 0 and x.dy == 0 for x in v)              # pure rate: no follow jumps
    assert v[-1].vx == pytest.approx(cfg.look_speed, rel=0.05) and v[-1].vy == 0
    assert not any(isinstance(c, MoveBy) for c in d.out)        # no per-frame jumps


def test_straight_ahead_and_no_face_do_not_move():
    d = game().frame(face=synth.face(), n=25).frame(face=synth.face(nose=(0.3, 0.3)), n=10).frame(n=10)
    assert all(x == LookVelocity(0.0, 0.0) for x in looks(d))


def test_finish_stops_the_view_turning():
    d = game().frame(face=synth.face(), n=25).frame(face=synth.face(nose=(-60, 0)), n=20)
    assert looks(d)[-1].vx > 0
    assert LookVelocity(0.0, 0.0) in d.c.finish()


# --- continuous look output (MotionPump) ---------------------------------------------------
def test_windows_look_delivery_is_a_relative_sendinput_event():
    """pynput's move() is GetCursorPos+SetCursorPos on EVERY platform - an
    absolute warp that pointer-locked games never see as raw motion ("game mode
    doesnt rotate on windows 11", live). The Windows mover must post a real
    MOUSEEVENTF_MOVE relative event instead."""
    import ctypes
    from gesturectl import output as gout
    m = gout.Win32RelativeMover.__new__(gout.Win32RelativeMover)   # no windll off-Windows
    sent = []

    def fake_send(n, ptr, size):
        inp = ctypes.cast(ptr, ctypes.POINTER(gout._Input)).contents
        sent.append((inp.type, inp.u.mi.dx, inp.u.mi.dy, inp.u.mi.dwFlags))
        return 1

    m._send, m._warned = fake_send, False
    m(7, -3)
    m(0, 0)                                   # nothing to inject
    assert sent == [(gout.INPUT_MOUSE, 7, -3, gout.MOUSEEVENTF_MOVE)]
    # layout matches Windows: INPUT is 40 bytes on x64, 28 on 32-bit
    assert ctypes.sizeof(gout._Input) in (28, 40)
    assert ctypes.sizeof(gout._MouseInput) in (24, 32)


def test_windows_platform_selects_the_sendinput_mover(monkeypatch):
    from gesturectl import output as gout

    class FakeWin:
        def __call__(self, dx, dy):
            pass

    monkeypatch.setattr(gout, "Win32RelativeMover", FakeWin)
    monkeypatch.setattr(gout.sys, "platform", "win32")
    mover = gout.PynputBackend.relative_mover(None)     # platform branch only
    assert isinstance(mover, FakeWin)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def run_pump(vx, vy, seconds, rate=120, keep_alive=True):
    moves, clock = [], Clock()
    pump = MotionPump(lambda dx, dy: moves.append((dx, dy)), rate=rate, clock=clock)
    pump.set(vx, vy)
    pump.tick()                                                 # t = 0: starts the clock
    for i in range(int(seconds * rate)):
        clock.t = (i + 1) / rate
        if keep_alive and i % 4 == 0:                            # camera frames at 30 fps
            pump.set(vx, vy)
        pump.tick()
    return moves, pump


def test_pump_spreads_the_motion_into_small_steady_steps():
    moves, _ = run_pump(900.0, 0.0, 1.0)
    assert sum(dx for dx, _ in moves) == pytest.approx(900, abs=2)
    assert len(moves) >= 115                                    # ~120 moves, not 30 jumps
    assert max(abs(dx) for dx, _ in moves) <= 8                 # 7.5 px each at 120 Hz


def test_pump_keeps_sub_pixel_motion_at_low_speed():
    moves, _ = run_pump(0.0, -10.0, 1.0)
    assert sum(dy for _, dy in moves) in (-9, -10)
    assert all(dy == -1 for _, dy in moves)


def test_pump_spreads_a_follow_distance_over_one_frame():
    moves, clock = [], Clock()
    pump = MotionPump(lambda dx, dy: moves.append((dx, dy)), rate=120, clock=clock)
    pump.tick()
    for frame in range(30):                                     # 30 fps, 40 px per frame
        clock.t = frame / 30
        pump.set(0.0, 0.0, 40.0, -10.0)
        for k in range(1, 5):
            clock.t = frame / 30 + k / 120
            pump.tick()
    assert sum(m[0] for m in moves) == pytest.approx(1200, abs=1)   # exact: follow is a distance
    assert sum(m[1] for m in moves) == pytest.approx(-300, abs=1)
    assert max(abs(m[0]) for m in moves[8:]) <= 11              # ~10 px a tick, not 40 at once
    pump.halt()
    clock.t += 0.01
    assert pump.tick() == (0, 0)


def test_pump_stops_by_itself_when_updates_stop():
    moves, _ = run_pump(600.0, 0.0, 1.0, keep_alive=False)
    assert sum(dx for dx, _ in moves) <= 600 * 0.3 + 6          # only until the 0.3 s timeout


def test_executor_feeds_the_pump_and_safe_stop_stops_it():
    b = RecordingBackend()
    ex = Executor(b, (100, 100), Config())
    ex.pump_thread = False
    ex.execute(LookVelocity(500.0, 0.0), 0)
    pump = ex.pump
    pump.clock = Clock()
    pump.set(500.0, 0.0)
    pump.clock.t = 0.0
    pump.tick()
    pump.clock.t = 0.02
    pump.tick()
    assert b.calls[-1] == ("move_rel", 10, 0)
    ex.safe_stop()
    pump.clock.t = 0.04
    assert pump.tick() == (0, 0)


def test_pump_thread_moves_and_stops():
    moves = []
    pump = MotionPump(lambda dx, dy: moves.append((dx, dy)), rate=200)
    pump.start()
    try:
        pump.set(1000.0, 0.0)
        time.sleep(0.15)
    finally:
        pump.stop()
    total = sum(dx for dx, _ in moves)
    assert 50 <= total <= 300 and len(moves) >= 5
    n = len(moves)
    time.sleep(0.05)
    assert len(moves) == n                                      # stopped


# --- gamepad mode: imaginary controller ----------------------------------------------------
def pad(**cfg):
    players = cfg.pop("players", 1)
    return Driver(GamepadControl(Config(**cfg), players=players), world=True)


def pinch_pad(**cfg):
    """Legacy pinch buttons (pad_pinch_buttons=True, set as an attribute until
    the config field lands - PadHand reads it via getattr with a False default,
    so reach-press is the default in pad())."""
    players = cfg.pop("players", 1)
    c = Config(**cfg)
    c.pad_pinch_buttons = True
    return Driver(GamepadControl(c, players=players), world=True)


def last_state(d):
    return [c for c in d.out if isinstance(c, PadUpdate)][-1].state


def grip(thumb=(0.0, 0.0), index="bent", middle=False, ring=False, pinky=False,
         side="right"):
    """A hand holding the imaginary pad: fingers curled, thumb moved by `thumb`
    (hand sizes, as the user sees it: + x = right, + y = down).

    The real grip is MIRRORED relative to the presenting (palm-to-camera) synth
    hand above: measured on the user's own recordings (one_players2/two_players2)
    the right hand's pinky knuckle sits image-LEFT of its index knuckle (ax.x
    median -0.14, 88% of frames) and its thumb tip is image-right of the index
    (+0.51 hand sizes). The camera never mirrors, so the left hand keeps the
    unmirrored shape. Tests that check a direction use the side they mean."""
    pts = synth.hand(index=index == "straight", middle=middle, ring=ring, pinky=pinky)
    # synth's default thumb sits 0.48 hand sizes from the folded index tip; measured
    # on lab4 the real grip rests at ~0.6 (and stick pushes stay >=0.37 away) - the
    # synth thumb would false-fire pinches on stick pushes.
    pts[4] = (pts[4][0] - 18, pts[4][1] + 14)
    if side == "right":
        pts = [(2 * pts[0][0] - x, y) for x, y in pts]
    size = max(math.dist(pts[0], pts[9]), math.dist(pts[5], pts[17]))
    x, y = pts[4]
    pts[4] = (x - thumb[0] * size, y + thumb[1] * size)         # unmirrored image
    return pts


def bent_middle(deg, base=None):
    """The synth grip with the middle finger bent `deg` more degrees out of the palm
    plane (world z) - an extra middle curl the flat synth hand cannot express.

    Returns 3-D world points; `[(x, y) for x, y, *_ in bent_middle(...)]` are the
    matching 2-D landmarks when a test drives PadHand directly."""
    base = base if base is not None else grip()
    w = to3d(base)
    p9, p10 = w[9], w[10]
    seg = math.dist(p9, p10)
    v = tuple((p10[i] - p9[i]) / seg for i in range(3))
    a = math.radians(deg)
    d = (0.0, v[1] * math.cos(a) - v[2] * math.sin(a), v[1] * math.sin(a) + v[2] * math.cos(a))
    p11 = tuple(p10[i] + seg * d[i] for i in range(3))
    p12 = tuple(p11[i] + seg * d[i] for i in range(3))
    out = list(w)
    out[11], out[12] = p11, p12
    return out


def test_multi_person_detector_searches_full_frame():
    """ROI zoom tracks the primary face only - with num_people > 1 it cropped
    player 2 out entirely (play18 live: "only detects 1 hands"). Multi-person
    detection must run full-frame; single-player keeps the zoom."""
    pytest.importorskip("mediapipe")
    if not (ROOT / "models" / "face_landmarker.task").exists():
        pytest.skip("no models")
    from gesturectl.detector import AirDetector

    one = AirDetector("models", num_people=1)
    try:
        assert one.region is not None and one.face_region is not None
    finally:
        one.close()
    two = AirDetector("models", num_people=2)
    try:
        assert two.region is None and two.face_region is None
    finally:
        two.close()


def test_rest_is_learnt_from_grip_pose_not_presenting_hands():
    """Startup rest from open presenting hands biased every stick direction by
    ~1 hand size (play18 recording). Rest samples only count in grip pose
    (index+middle curled, as holding the pad)."""
    d = pad()
    d.frame(left=synth.pose("open"), right=synth.pose("open"), n=30)
    assert d.c.left.rest is None and d.c.right.rest is None
    d.frame(left=grip(), right=grip(), n=10)
    assert d.c.left.rest is not None and d.c.right.rest is not None


def test_steady_thumb_recentres_a_biased_rest():
    """The stick centre follows the physical spring return: lift the thumb off the
    cap and put it back down, and the centre converges on that spot over a few
    lift cycles (partial pull per landing - PAD_RECENTRE_PULL), so a biased
    startup rest stops eating one direction (play18: median thumb ~0.9 hand
    sizes off the startup rest; gay.jsonl: 0.37)."""
    d = pad().frame(left=grip(), right=grip(), n=10)      # rest learnt centred
    biased = grip(thumb=(0.30, 0.30))
    d.frame(left=biased, n=20)
    assert abs(d.c.states[0].lx) > 0.5                    # pushing it reads as a push
    for _ in range(4):
        d.up(left=biased, n=7)                            # clear lift off the cap
        d.frame(left=biased, n=5)                         # land back on the same spot
        d.frame(left=biased, n=40)                        # same-spot rate limit passes
    assert abs(d.c.states[0].lx) < 0.2                    # converged onto the play spot


def test_lifted_thumb_springs_the_stick_back():
    """A real stick springs to centre the moment you let go. Lifting the thumb off
    the cap must zero the stick even while the thumb is still pushed out
    (play18 live: "the stick resets after u lift finger up")."""
    d = pad().frame(left=grip(), right=grip(), n=10)
    d.frame(right=grip(thumb=(0.30, 0)), n=5)
    assert last_state(d).rx > 0.5
    d.up(right=grip(thumb=(0.30, 0)), n=4)
    assert (last_state(d).rx, last_state(d).ry) == (0.0, 0.0)


def test_stick_click_by_height_drop():
    """L3/R3 was removed with the height model: a thumb-height drop cannot be told
    from the lift used to reach buttons with one webcam (play18: the click fired on
    most frames, toggling sprint/crouch at random), so no stick click is emitted."""
    d = pad().frame(left=grip(), right=grip(), n=10)
    w = [list(p) for p in to3d(grip())]
    w[4][2] -= 0.03                                       # thumb pressed to/below the plane
    d.out += d.c.update(AirObservation(hands={"left": grip()},
                                       world={"left": [tuple(p) for p in w]}), synth.SIZE, d.t)
    d.t += DT
    assert {"ls", "rs"} & last_state(d).buttons == set()


def test_palm_frame_thumb_ignores_hand_rotation():
    """Thumb offset is measured in palm coordinates (knuckle axes), so rotating
    the whole hand in the image does not move the stick (image-frame offsets
    swung ~1 hand size with rotation - play18 wrong-direction sticks)."""
    from gesturectl.game_control import PadHand

    pts = grip(thumb=(0.1, -0.05))
    c1 = PadHand.thumb(pts)
    cx, cy = pts[0]
    ca, sa = math.cos(math.radians(40)), math.sin(math.radians(40))
    rot = [(cx + (x - cx) * ca - (y - cy) * sa, cy + (x - cx) * sa + (y - cy) * ca) for x, y in pts]
    c2 = PadHand.thumb(rot)
    assert abs(c1[0] - c2[0]) < 0.01 and abs(c1[1] - c2[1]) < 0.01


def test_gamepad_thumbs_are_the_sticks():
    d = pad().frame(left=grip(), right=grip(), n=10)            # rest learnt
    assert last_state(d) == NEUTRAL
    d.frame(left=grip(thumb=(0, -0.30)), right=grip(thumb=(0.32, 0)), n=10)   # at full stick travel
    s = last_state(d)
    # abs=0.05 main-axis: palm-projection scale on synth geometry;
    # abs=0.15 cross-axis: synth palm axes are skewed, so a pure push leaks ~0.1 lateral
    assert (s.lx, s.ly) == (pytest.approx(0, abs=0.15), pytest.approx(-1, abs=0.05))
    assert (s.rx, s.ry) == (pytest.approx(1, abs=0.05), pytest.approx(0, abs=0.15))


def test_gamepad_small_thumb_wobble_is_ignored():
    d = pad().frame(left=grip(), n=10).frame(left=grip(thumb=(0.01, 0.01)), n=1)
    assert (last_state(d).lx, last_state(d).ly) == (0.0, 0.0)


def test_middle_press_is_trigger_and_index_press_is_bumper():
    """DualSense grip (user redesign): middle finger pressing into the hand (extra bend
    past rest) is the analogue trigger; index pressing harder is the bumper. Resting
    with both fingers straight, then pressing both curled fires lt+lb / rt+rb."""
    d = pad().frame(left=grip(index="straight", middle=True),
                    right=grip(index="straight", middle=True), n=10)
    d.frame(left=grip(), right=grip(), n=3)
    s = last_state(d)
    assert s.lt == pytest.approx(1.0) and s.rt == pytest.approx(1.0)
    assert {"lb", "rb"} <= s.buttons


def test_a_settled_tighter_grip_does_not_hold_the_trigger():
    """play21 live: "lt also keeps getting held sometimes". The rest curl is learnt
    once; a hand that then settles into a slightly tighter grip reads every extra
    degree as a squeeze and LT stays on for the rest of the session. The baseline
    now follows that drift (and only while it is small), so LT goes back to 0."""
    from gesturectl.game_control import PadHand
    cfg = Config()
    h = PadHand(cfg, cfg.pad_right_fingers, side="right")
    rest3 = to3d(grip(middle=True))
    for _ in range(12):
        h.update(grip(middle=True), rest3)
    assert h.rest is not None
    bent3 = bent_middle(20, grip(middle=True))
    bent2 = [(x, y) for x, y, *_ in bent3]
    peak = 0.0
    for _ in range(100):
        h.update(bent2, bent3)
        peak = max(peak, h.trigger)
    assert peak > 0.1                       # it did read as a squeeze at first...
    assert h.trigger < 0.05                 # ...and the baseline learnt it, so LT is off


def test_a_settled_tighter_grip_does_not_hold_the_bumper():
    """lab3 companion to the trigger drift: LB was held on 50% of frames because the
    index rest learnt at startup stayed below the grip the hand settled into. The
    index baseline now follows that drift (only while the bumper is not firing)."""
    from gesturectl.game_control import PadHand
    cfg = Config()
    h = PadHand(cfg, cfg.pad_left_fingers, side="left")
    rest2, rest3 = grip(index="straight", middle=True), to3d(grip(index="straight", middle=True))
    for _ in range(12):
        h.update(rest2, rest3)
    assert h.rest is not None
    bent2, bent3 = grip(middle=True), to3d(grip(middle=True))   # index now bent (grip settles)
    h.update(bent2, bent3)
    assert "lb" in h.buttons                              # reads as a press at first...
    for _ in range(300):
        h.update(bent2, bent3)
    assert "lb" not in h.buttons                          # ...then the baseline learnt it


def test_a_deliberate_squeeze_is_not_eaten_by_the_trigger_drift():
    """The drift guard must never eat a real squeeze: squeezing the middle finger
    hard and holding it keeps LT at full, however long it is held."""
    from gesturectl.game_control import PadHand
    cfg = Config()
    h = PadHand(cfg, cfg.pad_right_fingers, side="right")
    rest3 = to3d(grip(middle=True))
    for _ in range(12):
        h.update(grip(middle=True), rest3)
    bent3 = bent_middle(45, grip(middle=True))
    bent2 = [(x, y) for x, y, *_ in bent3]
    for _ in range(200):
        h.update(bent2, bent3)
    assert h.trigger == pytest.approx(1.0)


def pinched(tip, **kw):
    """The grip with the thumb tip put on the given fingertip (a pinch)."""
    pts = grip(**kw)
    pts[4] = pts[tip]
    return pts


def test_pinch_needs_a_differentially_extended_finger():
    """lab4 + gay.jsonl: a thumb merely NEAR a curled fingertip (every stick push
    toward the fingers looks like that), and even resting ON a curled fingertip,
    must not fire - the fingertip has to be extended out to meet the thumb, and
    extended MORE than the other fingers (grip loosening during a hard push
    extends them all together)."""
    d = pinch_pad().frame(left=grip(), right=grip(), n=10)
    near = grip()                                       # thumb 0.24 hand sizes from the
    size = max(math.dist(near[0], near[9]), math.dist(near[5], near[17]))
    near[4] = (near[8][0] + 0.24 * size, near[8][1])    # bent index tip, thumb near it
    d.frame(right=near, n=4)
    assert "a" not in last_state(d).buttons             # near + curled: no press
    d.frame(right=pinched(8), n=4)                      # thumb ON the curled index tip
    assert "a" not in last_state(d).buttons             # still no press: curled, not extended
    ext = grip(index="straight")                        # index extended toward the thumb...
    ext[4] = (ext[8][0] + 0.24 * size, ext[8][1])       # ...thumb the same 0.24 away
    d.frame(right=ext, n=4)
    assert "a" in last_state(d).buttons                 # differentially extended: press fires


def test_a_landing_after_the_give_up_still_recentres():
    """gay.jsonl live: "right stick only goes top left" - the centre learnt at
    startup sat 0.37 hand sizes off the play spot and NEVER corrected, because
    most lifts outlasted the height give-up (which ends the lift state) and the
    eventual landing was then never processed. A landing after a give-up still
    recentres on the spot it came down on."""
    d = pad().frame(left=grip(), right=grip(), n=10)
    d.frame(right=grip(thumb=(0.30, 0)), n=5)               # thumb pushed right (play spot)
    assert last_state(d).rx > 0.5
    d.up(right=grip(thumb=(0.30, 0)), n=16)                 # lift held past the give-up...
    assert last_state(d).rx > 0.5                           # ...stick back via give-up relearn
    d.frame(right=grip(thumb=(0.30, 0)), n=6)               # thumb comes down on the same spot
    for _ in range(3):                                      # repeated cycles converge the centre
        d.frame(right=grip(thumb=(0.30, 0)), n=45)          # (partial pull per landing)
        d.up(right=grip(thumb=(0.30, 0)), n=16)
        d.frame(right=grip(thumb=(0.30, 0)), n=6)
    assert last_state(d).rx < 0.2


def test_a_hard_stick_push_releases_a_loose_pinch():
    """A latched pinch must never freeze the stick: pushing the thumb hard away
    from the fingertip is the user asking for the stick, instantly - no waiting
    for the distance to drift past the exit threshold while the stick sits dead."""
    d = pinch_pad().frame(left=grip(), right=grip(), n=10)
    near = grip(index="straight")
    size = max(math.dist(near[0], near[9]), math.dist(near[5], near[17]))
    near[4] = (near[8][0] + 0.25 * size, near[8][1])
    d.frame(right=near, n=3)
    assert "a" in last_state(d).buttons               # loose pinch latched (extended index)
    d.frame(right=grip(thumb=(0.45, 0)), n=4)         # hard push right, thumb off the fingertip
    s = last_state(d)
    assert "a" not in s.buttons and s.rx > 0.3        # pinch released, stick answers at once



def test_inward_deflection_gets_extra_gain():
    """gay.jsonl #3 live: full right on the LEFT stick and full left on the RIGHT
    stick are hard to reach - inward thumb travel (toward body centre) is
    anatomically shorter than outward. Same thumb distance must deflect further
    inward than outward, both hands. (Excursion 0.10, was 0.14: PAD_STICK_GAIN
    lightened the stick, so at 0.14 the outward side now saturates too and the
    inward/outward gap the gain exists to create is no longer visible.)"""
    d = pad().frame(left=grip(side="left"), right=grip(), n=10)
    d.frame(left=grip(side="left", thumb=(0.10, 0)), n=10)    # left thumb -> user's right (inward)
    inward_l = last_state(d).lx
    d.frame(left=grip(side="left", thumb=(-0.10, 0)), n=10)   # left thumb -> user's left (outward)
    outward_l = last_state(d).lx
    assert inward_l > 0.9 and outward_l < -0.3
    assert inward_l > abs(outward_l) + 0.2
    d.frame(right=grip(thumb=(-0.10, 0)), n=10)               # right thumb -> user's left (inward)
    inward_r = last_state(d).rx
    d.frame(right=grip(thumb=(0.10, 0)), n=10)                # right thumb -> user's right (outward)
    outward_r = last_state(d).rx
    assert inward_r < -0.9 and outward_r > 0.3
    assert abs(inward_r) > outward_r + 0.2


def test_centre_creep_is_clamped_so_extremes_stay_reachable():
    """Repeated landings at a pushed spot pull the centre only part-way each time
    (PAD_RECENTRE_PULL) AND never more than PAD_CENTRE_CLAMP from the startup
    centre: the spot must still deflect hard after many cycles, instead of
    becoming the centre and eating the direction (gay.jsonl #2/#3).

    Reach-press changed what a far travelled landing IS: lift + travel + land
    in a quadrant now presses (held) instead of recentring, so these cycles
    press D-pad left while the thumb stays out - the centre must not move onto
    the spot either way, and afterwards the same spot pushed on-cap (no lift)
    still deflects to the extreme."""
    d = pad().frame(left=grip(side="left"), right=grip(), n=10)
    spot = grip(side="left", thumb=(-0.50, 0))
    for _ in range(4):
        d.up(left=spot, n=7)
        d.frame(left=spot, n=5)
        assert "left" in last_state(d).buttons and last_state(d).lx == 0.0   # held press
        d.frame(left=grip(side="left"), n=4)                                  # thumb back: release
        assert "left" not in last_state(d).buttons
    d.frame(left=spot, n=10)                       # on-cap push to the same spot
    assert d.c.states[0].lx < -0.4     # extreme still deflects; centre never crept there


def test_a_detector_blip_holds_the_stick_but_a_real_loss_releases():
    """MediaPipe drops one hand for 1-2 frames constantly and for 5-19 frames
    at full thumb deflection (gay.jsonl live: "drops detection when i go in
    those corners"). A blip inside PAD_GAP_FRAMES must not stutter the stick
    to zero or flicker a held button off; past it the hand is really gone and
    everything releases."""
    d = pad().frame(left=grip(side="left"), right=grip(), n=10)
    d.frame(right=grip(thumb=(0.30, 0)), n=6)          # pushed hard right
    pushed = last_state(d).rx
    assert pushed > 0.5
    d.frame(n=PAD_GAP_FRAMES)                          # hand undetected, within the hold
    assert last_state(d).rx == pushed                  # output held through the blip
    d.frame(n=1)                                       # one frame past the hold
    s = last_state(d)
    assert (s.rx, s.ry) == (0.0, 0.0) and s.buttons == set()


def test_a_hand_half_out_of_frame_rests_the_stick():
    """gay.jsonl: hands present only ~35% of frames, wrists at the bottom edge -
    MediaPipe hallucinates the occluded part and the palm frame points anywhere
    ("sometimes inverted"). A truncated hand must rest the stick, not deflect it
    on garbage landmarks."""
    d = pad().frame(left=grip(), right=grip(), n=10)
    low = [(x, y + 180) for x, y in grip(thumb=(0.45, 0))]   # thumb tip pushed past the frame edge
    d.frame(right=low, n=5)
    s = last_state(d)
    assert (s.rx, s.ry) == (0.0, 0.0) and s.buttons == set()


def test_pinching_a_fingertip_presses_its_button():
    """Legacy pinch buttons (pad_pinch_buttons=True; reach-press is the default
    now - see test_reach_press_*): the named finger extends out to meet the
    thumb (differential extension - see
    test_pinch_needs_a_differentially_extended_finger). Index=A, middle=B,
    ring=X, pinky=Y on the right; mirrored on the left (index=down ... pinky=up)."""
    d = pinch_pad().frame(left=grip(), right=grip(), n=10)
    for tip, btn, kw in ((8, "a", dict(index="straight")), (12, "b", dict(middle=True)),
                         (16, "x", dict(ring=True)), (20, "y", dict(pinky=True))):
        d.frame(right=pinched(tip, **kw), n=4)
        s = last_state(d)
        assert btn in s.buttons and s.rx == 0.0          # thumb busy: stick reads 0
        d.frame(right=grip(), n=3)                        # release: thumb back on the cap
        assert btn not in last_state(d).buttons
    d.frame(left=pinched(8, side="left", index="straight"), n=4)
    assert "down" in last_state(d).buttons
    d.frame(left=grip(side="left"), n=3)
    d.frame(left=pinched(20, side="left", pinky=True), n=4)
    assert "up" in last_state(d).buttons


def test_landing_where_it_lifted_is_not_a_button():
    """Pushing the stick and letting go is not a press: the thumb lifts and lands
    on the same spot (the real spring return), so no button may fire there. The
    centre moves only part-way per landing (PAD_RECENTRE_PULL) so repeated
    landings at a pushed corner cannot creep the centre into it - three cycles
    converge the spot to centre."""
    d = pad().frame(left=grip(), right=grip(), n=10)
    d.frame(right=grip(thumb=(0.30, 0)), n=5)
    assert last_state(d).rx > 0.5
    for _ in range(4):
        d.up(right=grip(thumb=(0.30, 0)), n=7)                          # clear lift while pushed out
        d.frame(right=grip(thumb=(0.30, 0)), n=5)                       # land back on it
        assert last_state(d).buttons == set()
        d.frame(right=grip(thumb=(0.30, 0)), n=40)                      # let the rate limit pass
    assert (last_state(d).rx, last_state(d).ry) == (0.0, 0.0)       # converged to centre


def test_returning_to_the_stick_after_a_pinch_never_presses_one():
    """play20 live: "when u press a button it doesnt go back to joystick". Two
    related hazards, both lab-measured: (1) the thumb coming back from a button
    must read as the stick again, never as another press; (2) a pinch landing
    must NOT recentre the stick onto the fingertip spot - lab4 logged 14 such
    recentres and the stick agreement collapsed to chance. The centre the user
    had before the pinch is the centre after it."""
    d = pinch_pad().frame(left=grip(), right=grip(), n=10)
    d.frame(right=pinched(12, middle=True), n=4)                  # pinch middle (extended): B held
    assert "b" in last_state(d).buttons
    d.frame(right=grip(), n=4)                                  # thumb back on the cap
    s = last_state(d)
    assert s.buttons == set()                                   # no button: spring return
    assert (s.rx, s.ry) == (0.0, 0.0)                           # stick centred again
    d.frame(right=grip(thumb=(0.30, 0)), n=5)                   # centre unmoved by the pinch
    assert last_state(d).rx > 0.5


def test_reach_press_holds_until_the_thumb_returns():
    """Default buttons are reach-presses now (pinch recall ~0 on lab4; user asked
    for buttons without pinch mode): lift off the cap, travel into a quadrant,
    and the button HOLDS - through the landing and while the thumb stays out -
    releasing only when the thumb comes back to the stick neighbourhood. The
    centre never moves onto the press spot, so the stick after release reads
    from the pre-press centre."""
    d = pad().frame(left=grip(), right=grip(), n=10)
    d.up(right=grip(thumb=(0.35, 0)), n=6)                  # lift + travel right (B quadrant)
    assert (last_state(d).rx, last_state(d).ry) == (0.0, 0.0)   # lifted: stick sprung out
    d.frame(right=grip(thumb=(0.35, 0)), n=4)               # land STILL there: press latches...
    s = last_state(d)
    assert "b" in s.buttons and s.rx == 0.0                 # ...and STAYS held (lab3 fix)
    assert "b" in last_state(d).buttons
    d.frame(right=grip(thumb=(0.35, 0)), n=20)              # held indefinitely, no give-up release
    assert "b" in last_state(d).buttons
    d.frame(right=grip(), n=4)                              # thumb back on the cap: released
    s = last_state(d)
    assert s.buttons == set() and (s.rx, s.ry) == (0.0, 0.0)
    d.frame(right=grip(thumb=(0.30, 0)), n=6)               # centre unmoved by the press
    assert last_state(d).rx > 0.5


def test_reach_press_directions_follow_the_cluster():
    """Dominant direction from the cluster centre: right hand up=Y right=B
    down=A left=X; left hand is the D-pad in the same geometry."""
    d = pad().frame(left=grip(side="left"), right=grip(), n=10)
    for thumb, btn in (((0, -0.35), "y"), ((0.35, 0), "b"), ((0, 0.35), "a"), ((-0.35, 0), "x")):
        d.up(right=grip(thumb=thumb), n=6)
        d.frame(right=grip(thumb=thumb), n=3)
        assert btn in last_state(d).buttons, thumb
        d.frame(right=grip(), n=4)
        assert btn not in last_state(d).buttons
    for thumb, btn in (((0, -0.35), "up"), ((0.35, 0), "right"), ((0, 0.35), "down"), ((-0.35, 0), "left")):
        d.up(left=grip(side="left", thumb=thumb), n=6)
        d.frame(left=grip(side="left", thumb=thumb), n=3)
        assert btn in last_state(d).buttons, thumb
        d.frame(left=grip(side="left"), n=4)
        assert btn not in last_state(d).buttons


def test_a_plain_stick_push_never_presses():
    """The reach gate needs a lift: pushing the stick hard on-cap - every
    direction, past PAD_REACH_ENTER - deflects the stick and presses nothing
    (the gay.jsonl false-fire check: button-held frames during pushes ~0)."""
    d = pad().frame(left=grip(side="left"), right=grip(), n=10)
    for thumb in ((0.45, 0), (-0.45, 0), (0, 0.45), (0, -0.45), (0.35, 0.35)):
        d.frame(right=grip(thumb=thumb), n=6)
        s = last_state(d)
        assert not (s.buttons & {"a", "b", "x", "y"}), thumb
        assert max(abs(s.rx), abs(s.ry)) > 0.5, thumb
        d.frame(right=grip(), n=4)


def test_a_reach_press_holds_through_a_detector_blip():
    """PAD_GAP_FRAMES holds a latched reach-press through a brief dropout like
    it holds the stick; past the gap the hand is gone and the press releases."""
    d = pad().frame(left=grip(), right=grip(), n=10)
    d.up(right=grip(thumb=(0.35, 0)), n=6)
    d.frame(right=grip(thumb=(0.35, 0)), n=3)               # still landing: press latched
    assert "b" in last_state(d).buttons
    d.frame(n=PAD_GAP_FRAMES)                               # both hands undetected, within the hold
    assert "b" in last_state(d).buttons                     # press held, not flickered off
    d.frame(n=1)                                            # one frame past the hold
    assert "b" not in last_state(d).buttons


def test_stick_x_is_the_users_right_on_both_hands():
    """The stick's x is the user's right for each hand. It used to come from a
    per-frame palm chirality sign, which flips on 4-12% of real frames (palms are
    edge-on in a gamepad grip: |cross(ay,ax).z| p50 0.13-0.34) and inverted the
    whole axis ("sometimes even when u move right it moves left"). The hand side
    alone fixes it: right ax.x median -0.14, left +0.11 on real recordings."""
    d = pad().frame(left=grip(side="left"), right=grip(), n=10)
    d.frame(left=grip(side="left", thumb=(0.30, 0)), right=grip(thumb=(0.30, 0)), n=10)
    s = last_state(d)
    assert s.lx > 0.5 and s.rx > 0.5                    # both hands: push right = right
    d.frame(left=grip(side="left", thumb=(-0.30, 0)), right=grip(thumb=(-0.30, 0)), n=10)
    s = last_state(d)
    assert s.lx < -0.5 and s.rx < -0.5                  # and the other way round


def test_one_frame_of_height_noise_does_not_drop_the_stick():
    """The thumb-height signal is the noisiest thing we have: 10-40% of real frames
    cross the lift threshold for a frame or two. A short blip must not spring the
    stick back nor move the centre (play20: the stick "moves then stops")."""
    d = pad().frame(left=grip(), right=grip(), n=10)
    d.frame(right=grip(thumb=(0.30, 0)), n=5)
    assert last_state(d).rx > 0.5
    d.up(right=grip(thumb=(0.30, 0)), n=1)                    # one noisy frame
    assert last_state(d).rx > 0.5                             # stick untouched
    d.frame(right=grip(thumb=(0.30, 0)), n=5)                 # back down on the same spot
    assert last_state(d).rx > 0.5 and last_state(d).buttons == set()


def test_a_lift_that_never_ends_gives_the_stick_back():
    """A button reach is a short gesture. If the thumb reads "lifted" for over a
    second it is wrist tilt against a stale height baseline, not a reach - holding
    the stick dead for the rest of the session is the worst failure (play20:
    "when u press a button it doesnt go back to joystick"), so the baseline is
    re-learnt and the stick comes back."""
    d = pad().frame(left=grip(), right=grip(), n=10)
    d.frame(right=grip(thumb=(0.30, 0)), n=5)                # stick pushed and settled
    assert last_state(d).rx > 0.5
    d.up(right=grip(thumb=(0.30, 0)), n=2)                   # short blip: stick untouched
    assert last_state(d).rx > 0.5
    d.up(right=grip(thumb=(0.30, 0)), n=16)                   # ...but it never comes down
    assert last_state(d).rx > 0.5                             # stick alive again
    assert last_state(d).buttons == set()


def test_gamepad_face_does_nothing_and_finish_is_neutral():
    d = pad().frame(face=synth.face(nose=(60, 0)), n=5)
    assert len([c for c in d.out if isinstance(c, PadUpdate)]) == 5
    assert last_state(d) == NEUTRAL
    assert d.c.finish() == [PadUpdate(NEUTRAL)]


def test_gamepad_recalibrate_relearns_rest():
    d = pad().frame(left=grip(), n=10)
    d.c.recalibrate()
    d.frame(left=grip(thumb=(0, -0.6)), n=10)                  # new rest = pushed thumb
    assert last_state(d).ly == 0.0


def test_gamepad_rest_is_learnt_from_a_still_hand():
    """A rest caught while the thumb is still travelling makes the stick read a constant
    offset (and shifts the trigger's zero) for the rest of the session."""
    d = pad()
    for i in range(8):                                          # thumb on its way to the grip
        d.frame(left=grip(thumb=(i * 0.06, 0)), right=grip(thumb=(i * 0.06, 0)), n=1)
    assert d.c.left.rest is None and d.c.right.rest is None     # not from a moving hand
    d.frame(left=grip(), right=grip(), n=10)                    # then hold still
    assert d.c.left.rest is not None and d.c.right.rest is not None
    assert last_state(d) == NEUTRAL


def test_gamepad_a_natural_thumb_push_moves_the_stick():
    """A real 1 cm stick push is ~0.15 hand sizes: clearly past the jitter floor
    (0.06) but not full travel - it must give a proportional, not saturated, read."""
    d = pad().frame(left=grip(), right=grip(), n=10)
    d.frame(left=grip(), right=grip(thumb=(0.20, 0)), n=5)     # 5 frames: smoothed offset settles
    assert 0.2 < last_state(d).rx < 1.0


# --- executor and backends -----------------------------------------------------------------
def test_executor_game_commands_and_safe_stop():
    b = RecordingBackend()
    ex = Executor(b, (100, 100), Config())
    ex.execute_all([MoveBy(3, -2), MoveBy(0, 0), MouseDown("left"), MouseDown("left"),
                    MouseDown("right"), MouseUp("middle"), KeyDown("w")], 0)
    assert b.calls == [("move_rel", 3, -2), ("mouse_down", "left"), ("mouse_down", "right"),
                       ("key_down", "w")]
    ex.safe_stop()
    assert b.calls[-3:] == [("key_up", "w"), ("mouse_up", "right"), ("mouse_up", "left")]


def test_executor_gamepad_and_reset_on_stop():
    g = RecordingGamepad()
    ex = Executor(RecordingBackend(), (100, 100), Config(), gamepad=g)
    ex.execute(PadUpdate(PadState(lx=2.0, buttons=frozenset({"a"}))), 0)
    assert g.states[-1].lx == 1.0                               # clamped
    ex.safe_stop()
    assert g.states[-1] == NEUTRAL
    with pytest.raises(RuntimeError):
        Executor(RecordingBackend(), (100, 100), Config()).execute(PadUpdate(NEUTRAL), 0)


class FakeVX360:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda **kw: self.calls.append((name, kw))


@pytest.fixture
def fake_vgamepad(monkeypatch):
    buttons = types.SimpleNamespace(**{n: n for n in (
        "XUSB_GAMEPAD_A", "XUSB_GAMEPAD_B", "XUSB_GAMEPAD_X", "XUSB_GAMEPAD_Y",
        "XUSB_GAMEPAD_LEFT_SHOULDER", "XUSB_GAMEPAD_RIGHT_SHOULDER", "XUSB_GAMEPAD_LEFT_THUMB",
        "XUSB_GAMEPAD_RIGHT_THUMB", "XUSB_GAMEPAD_BACK", "XUSB_GAMEPAD_START",
        "XUSB_GAMEPAD_GUIDE", "XUSB_GAMEPAD_DPAD_UP", "XUSB_GAMEPAD_DPAD_DOWN",
        "XUSB_GAMEPAD_DPAD_LEFT", "XUSB_GAMEPAD_DPAD_RIGHT")})
    mod = types.SimpleNamespace(XUSB_BUTTON=buttons, VX360Gamepad=FakeVX360)
    monkeypatch.setitem(sys.modules, "vgamepad", mod)
    return mod


def test_vgamepad_backend_maps_state(fake_vgamepad):
    if sys.platform.startswith("linux"):
        pytest.skip("Linux uses the native evdev pad (see _pad_writes test)")
    from gesturectl.gamepad import VGamepadBackend
    be = VGamepadBackend()
    be.update(PadState(lx=0.5, ly=-1.0, rx=0.2, ry=0.4, buttons=frozenset({"a", "rt"})))
    calls = be._pad.calls
    assert ("left_joystick_float", {"x_value_float": 0.5, "y_value_float": 1.0}) in calls  # y up
    assert ("right_joystick_float", {"x_value_float": 0.2, "y_value_float": -0.4}) in calls
    assert ("right_trigger_float", {"value_float": 1.0}) in calls
    assert ("left_trigger_float", {"value_float": 0.0}) in calls
    assert ("press_button", {"button": "XUSB_GAMEPAD_A"}) in calls
    assert calls[-1] == ("update", {})
    be._pad.calls.clear()
    be.update(NEUTRAL)
    assert ("release_button", {"button": "XUSB_GAMEPAD_A"}) in be._pad.calls
    assert not any(c[0] == "press_button" for c in be._pad.calls)
    be.reset()
    assert be._pad.calls[-2:] == [("reset", {}), ("update", {})]


def test_vgamepad_missing_gives_clear_error(monkeypatch):
    from gesturectl.gamepad import GamepadUnavailable, VGamepadBackend
    if sys.platform.startswith("linux"):
        monkeypatch.setitem(sys.modules, "evdev", None)         # import fails
        with pytest.raises(GamepadUnavailable, match="pip install evdev"):
            VGamepadBackend()
    else:
        monkeypatch.setitem(sys.modules, "vgamepad", None)      # import fails
        with pytest.raises(GamepadUnavailable, match="pip install vgamepad"):
            VGamepadBackend()


def test_multiplayer_assignment_groups_hands_by_face_and_side():
    """Two people in frame: player 2's hands are the ones near player 2's face, left/right
    by side of their nose (image-right = their left); player 0 keeps the primary hands."""
    def blob(x, y):
        return [(float(x), float(y))] * 21
    f1 = synth.face()
    f2 = [(x + 400, y) for x, y in synth.face()]
    h1l, h1r, h2l, h2r = blob(390, 300), blob(250, 300), blob(790, 300), blob(650, 300)
    obs = AirObservation(face=f1, hands={"left": h1l, "right": h1r},
                         faces=[f1, f2], hands_all=[h1l, h1r, h2l, h2r])
    got = assign_players(obs, 2)
    assert got[0][0] is h1l and got[0][1] is h1r
    assert got[1][0] is h2l and got[1][1] is h2r
    assert assign_players(obs, 1)[0][0] is h1l          # default 1: legacy path untouched


def test_gamepad_two_players_each_get_their_own_pad():
    """cfg.gamepad_players=2: each person's thumbs drive their own PadUpdate(player=i)."""
    d = pad(players=2)
    f2 = [(x + 400, y) for x, y in synth.face()]
    def shifted(pts):
        return [(x + 400, y) for x, y in pts]
    p1l, p1r = grip(), grip()
    def shifted(pts, dx=0):
        return [(x + 400 + dx, y) for x, y in pts]
    p2l, p2r = shifted(grip(), 60), shifted(grip(), -60)
    w1l, w1r, w2l, w2r = to3d(p1l), to3d(p1r), to3d(p2l), to3d(p2r)
    obs = AirObservation(face=synth.face(), hands={"left": p1l, "right": p1r},
                         world={"left": w1l, "right": w1r},
                         faces=[synth.face(), f2], hands_all=[p1l, p1r, p2l, p2r],
                         world_all=[w1l, w1r, w2l, w2r])
    for _ in range(10):
        d.c.update(obs, (1280, 480), d.t)   # player 2's hands live past x=640: wide frame
        d.t += DT
    p2r_moved = shifted(grip(thumb=(0.30, 0)), -60)
    obs2 = AirObservation(face=synth.face(), hands={"left": p1l, "right": p1r},
                          world={"left": w1l, "right": w1r},
                          faces=[synth.face(), f2],
                          hands_all=[p1l, p1r, p2l, p2r_moved],
                          world_all=[w1l, w1r, w2l, to3d(p2r_moved)])
    for _ in range(5):                      # smoothed offset needs a few frames to settle
        out = d.c.update(obs2, (1280, 480), d.t)
        d.t += DT
    pads = [c for c in out if isinstance(c, PadUpdate)]
    assert [c.player for c in pads] == [0, 1]
    assert pads[0].state == NEUTRAL and pads[1].state.rx > 0.3


def _mp_blob(x, y):
    return [(float(x), float(y))] * 21


def _mp_scaled(face, cx, cy, s):
    return [(cx + (x - cx) * s, cy + (y - cy) * s) for x, y in face]


def test_face_size_swap_does_not_swap_the_pads():
    """Player indices follow the PERSON (nose tracked across frames), not the
    detector's biggest-first order: player 2 leaning in (bigger face, listed
    first) must keep pad 1, and player 0's pad must keep player 0's hands."""
    f_a, f_b = synth.face(), [(x + 400, y) for x, y in synth.face()]
    a_l, a_r = _mp_blob(430, 420), _mp_blob(210, 420)
    b_l, b_r = _mp_blob(830, 420), _mp_blob(610, 420)
    state: dict = {}
    def obs(faces):
        return AirObservation(face=faces[0], hands={"left": a_l, "right": a_r},
                              faces=faces, hands_all=[a_l, a_r, b_l, b_r])
    for _ in range(3):
        got = assign_players(obs([f_a, f_b]), 2, state)
    assert got[0][0] is a_l and got[0][1] is a_r
    assert got[1][0] is b_l and got[1][1] is b_r
    f_b_big = _mp_scaled(f_b, 720, 270, 1.8)      # player 2 leans in: now biggest
    for _ in range(3):
        got = assign_players(obs([f_b_big, f_a]), 2, state)
    assert got[0][0] is a_l and got[0][1] is a_r   # pads did NOT swap with size order
    assert got[1][0] is b_l and got[1][1] is b_r


def test_hovering_hand_stays_bound_through_candidate_jitter():
    """A neighbouring hand that alternately wins player 0's candidate slot for a
    single frame (it crosses nearer player 0's nose, then back) must not steal
    the binding: the bound hand keeps driving pad 0 every frame."""
    f_a, f_b = synth.face(), [(x + 400, y) for x, y in synth.face()]
    a_l, a_r = _mp_blob(470, 420), _mp_blob(210, 420)
    b_l, b_r = _mp_blob(830, 420), _mp_blob(610, 420)
    intruder = _mp_blob(380, 420)       # nearer A's nose than a_l: wins candidate when present
    state: dict = {}
    def obs(hands):
        return AirObservation(face=f_a, hands={"left": a_l, "right": a_r},
                              faces=[f_a, f_b], hands_all=hands)
    base = [a_l, a_r, b_l, b_r]
    for _ in range(3):
        assign_players(obs(base), 2, state)
    for i in range(12):
        hands = base + [intruder] if i % 2 else base
        got = assign_players(obs(hands), 2, state)
        assert got[0][0] is a_l, f"frame {i}: pad 0 left was stolen by the jittering hand"


def test_crossing_hand_rebinds_only_after_sustained_evidence():
    """A challenger hand that stays the candidate for 5+ frames takes over the
    slot; before that the bound hand still drives the pad."""
    f_a, f_b = synth.face(), [(x + 400, y) for x, y in synth.face()]
    a_l, a_r = _mp_blob(470, 420), _mp_blob(210, 420)
    b_l, b_r = _mp_blob(830, 420), _mp_blob(610, 420)
    crosser = _mp_blob(380, 420)        # sustained: nearer A's nose than a_l every frame
    state: dict = {}
    def obs(hands):
        return AirObservation(face=f_a, hands={"left": a_l, "right": a_r},
                              faces=[f_a, f_b], hands_all=hands)
    for _ in range(3):
        assign_players(obs([a_l, a_r, b_l, b_r]), 2, state)
    got = None
    for i in range(4):                  # evidence gathering: still bound to a_l
        got = assign_players(obs([a_l, a_r, b_l, b_r, crosser]), 2, state)
        assert got[0][0] is a_l, f"frame {i}: rebound too early"
    got = assign_players(obs([a_l, a_r, b_l, b_r, crosser]), 2, state)
    assert got[0][0] is crosser         # 5th consecutive frame: sustained, rebind


def test_recording_gamepad_keeps_players_separate():
    from gesturectl.gamepad import RecordingGamepad
    g = RecordingGamepad()
    g.update(PadState(lx=0.5), player=1)
    assert g.states == [] and g.states_by_player[1][-1].lx == 0.5
    g.update(PadState(buttons=frozenset({"a"})))
    assert g.states[-1].buttons == frozenset({"a"})


def test_vgamepad_backend_one_device_per_player(monkeypatch):
    made = []
    from gesturectl import gamepad as gpmod
    from gesturectl.gamepad import VGamepadBackend
    if sys.platform.startswith("linux"):
        class FakeEvdev:
            def __init__(self):
                self.states = []
                made.append(self)
            def set_state(self, s):
                self.states.append(s)
            def reset(self):
                self.states.append(PadState())
        monkeypatch.setattr(gpmod, "_Evdev360Pad", FakeEvdev)
        be = VGamepadBackend()
        be.update(PadState(lx=0.5), player=1)
        assert len(made) == 2 and made[1] is be._pads[1]
        assert made[1].states[-1].lx == 0.5
        assert made[0].states == []                   # player 1 did not touch player 0's pad
        return
    class Fake:
        def __init__(self):
            self.calls = []
            made.append(self)
        def __getattr__(self, name):
            return lambda **kw: self.calls.append((name, kw))
    buttons = types.SimpleNamespace(**{n: n for n in (
        "XUSB_GAMEPAD_A", "XUSB_GAMEPAD_B", "XUSB_GAMEPAD_X", "XUSB_GAMEPAD_Y",
        "XUSB_GAMEPAD_LEFT_SHOULDER", "XUSB_GAMEPAD_RIGHT_SHOULDER", "XUSB_GAMEPAD_LEFT_THUMB",
        "XUSB_GAMEPAD_RIGHT_THUMB", "XUSB_GAMEPAD_BACK", "XUSB_GAMEPAD_START",
        "XUSB_GAMEPAD_GUIDE", "XUSB_GAMEPAD_DPAD_UP", "XUSB_GAMEPAD_DPAD_DOWN",
        "XUSB_GAMEPAD_DPAD_LEFT", "XUSB_GAMEPAD_DPAD_RIGHT")})
    monkeypatch.setitem(sys.modules, "vgamepad",
                        types.SimpleNamespace(XUSB_BUTTON=buttons, VX360Gamepad=Fake))
    be = VGamepadBackend()
    be.update(PadState(lx=0.5), player=1)
    assert len(made) == 2 and made[1] is be._pads[1]
    assert ("left_joystick_float", {"x_value_float": 0.5, "y_value_float": 0.0}) in made[1].calls
    assert made[0].calls == []                        # player 1 did not touch player 0's pad


def test_bluetooth_hid_report_encoding():
    from gesturectl.btpad import REPORT_DESCRIPTOR, encode_report
    assert encode_report(NEUTRAL) == bytes((0, 0, 8, 128, 128, 128, 128, 0, 0))
    r = encode_report(PadState(lx=1.0, ly=-1.0, buttons=frozenset({"a", "start", "ls", "up", "right", "lt"})))
    assert r[0] == 0b10000001 and r[1] & 0b001 == 0b001 and r[2] == 1     # A+Start, LS, hat up-right
    assert r[3] == 255 and r[4] == 0 and r[7] == 255                     # axes clamped, lt button = full
    assert REPORT_DESCRIPTOR[:6] == bytes((0x05, 0x01, 0x09, 0x05, 0xA1, 0x01))
    assert REPORT_DESCRIPTOR[-1] == 0xC0


def test_bluetooth_backend_drops_players_without_an_adapter(monkeypatch, capsys):
    """One BT adapter per pad (a phone pairs by BD_ADDR): player 1 on hci1
    with no such adapter is dropped with one warning, not a crash."""
    from gesturectl import btpad as bt

    made = []

    class FakePad:
        def __init__(self, name, adapter="hci0"):
            if adapter != "hci0":
                raise bt.GamepadUnavailable(f"adapter {adapter} not found")
            self.name, self.adapter, self.states = name, adapter, []
            made.append(self)

        def update(self, s):
            self.states.append(s)

        def reset(self):
            pass

    monkeypatch.setattr(bt, "BtHidPad", FakePad)
    be = bt.BtHidBackend()
    be.update(PadState(lx=0.5), player=0)
    be.update(PadState(lx=0.5), player=1)      # no hci1: dropped
    be.update(PadState(lx=0.5), player=1)      # still dropped, warned only once
    assert [p.adapter for p in made] == ["hci0"]
    assert made[0].states[-1].lx == 0.5
    assert capsys.readouterr().out.count("updates dropped") == 1


def test_recording_gamepad_echoes_button_changes_only():
    lines = []
    g = RecordingGamepad(echo=lines.append)
    for s in (NEUTRAL, PadState(lx=0.3), PadState(buttons=frozenset({"a"})), PadState(buttons=frozenset({"a"}))):
        g.update(s)
    assert lines == ["pad buttons: -", "pad buttons: a"]


# --- hotkeys, pipeline, CLI ---------------------------------------------------------------
def test_global_hotkeys_queue_f8_f9_only():
    hk = GlobalHotkeys()
    for name in ("f8", "f9", "f5", None):
        hk.on_press(types.SimpleNamespace(name=name))
    hk.on_press("a")                                           # character keys have no .name
    assert hk.drain() == ["pause", "recalibrate"]
    assert hk.drain() == []


class FakeDetector:
    def __init__(self, obs):
        self.obs = obs

    def detect(self, frame, t):
        return self.obs


def test_pipeline_game_pause_releases_and_recentre():
    import numpy as np
    b = RecordingBackend()
    cfg = Config()
    obs = AirObservation(face=synth.face(), hands={"right": synth.pose("fist")})
    pipe = Pipeline("game", FakeDetector(obs), Executor(b, (100, 100), cfg), cfg)
    frame = np.zeros((480, 640, 3), np.uint8)
    for i in range(15):
        res = pipe.process(frame, i * DT)
    assert ("mouse_down", "left") in b.calls and res.status[0].startswith("mode: game")
    pipe.recalibrate()
    assert pipe.control.look.calibrating
    pipe.set_paused(True)
    assert b.calls[-1] == ("mouse_up", "left")


def test_startup_countdown_delays_the_first_neutral_and_the_first_click():
    """The neutral comes from the first still frames, and "still" is not enough: a
    session whose first frames were taken while the user looked away learned a neutral
    0.41 face widths off their play pose, and the view was dragged at full speed for
    82% of the session. The countdown holds everything back until the prompt is read."""
    import numpy as np
    b = RecordingBackend()
    cfg = Config()
    obs = AirObservation(face=synth.face(), hands={"right": synth.pose("fist")})
    pipe = Pipeline("game", FakeDetector(obs), Executor(b, (100, 100), cfg), cfg,
                    startup_countdown=10.0)
    frame = np.zeros((480, 640, 3), np.uint8)
    for t in (0.0, 2.0, 5.0, 9.0):
        pipe.process(frame, t)
    assert pipe.control.look.calibrating            # no neutral yet
    assert pipe.startup_left(9.0) == pytest.approx(1.0)
    assert not any(c[0] == "mouse_down" for c in b.calls)   # hands hidden too
    for i in range(30):                             # countdown over: now it learns
        pipe.process(frame, 10.0 + i * DT)
    assert not pipe.control.look.calibrating
    assert any(c[0] == "mouse_down" for c in b.calls)


def test_pipeline_gamepad_pause_centres_pad():
    import numpy as np
    g = RecordingGamepad()
    cfg = Config()
    cfg.pad_pinch_buttons = True        # legacy pinch gate (see pinch_pad)
    obs = AirObservation(hands={"right": grip()}, world={"right": to3d(grip())})
    pipe = Pipeline("gamepad", FakeDetector(obs), Executor(RecordingBackend(), (100, 100), cfg,
                                                           gamepad=g), cfg)
    frame = np.zeros((480, 640, 3), np.uint8)
    for i in range(15):
        pipe.process(frame, i * DT)
    obs.hands["right"] = pinched(8, index="straight")   # extended index meets thumb: button A
    obs.world["right"] = to3d(obs.hands["right"])
    for i in range(15, 22):
        pipe.process(frame, i * DT)
    assert g.states[-1].buttons == {"a"}
    pipe.set_paused(True)
    assert g.states[-1] == NEUTRAL


def run_main(*args):
    return subprocess.run([sys.executable, str(ROOT / "main.py"), *args],
                          capture_output=True, text=True, timeout=60)


def test_cli_lists_game_modes():
    r = run_main("--help")
    assert "game" in r.stdout and "gamepad" in r.stdout


def test_cli_gamepad_without_vgamepad_is_exit_2():
    try:
        import vgamepad  # noqa: F401
        pytest.skip("vgamepad is installed here")
    except Exception:
        pass
    r = run_main("gamepad")
    assert r.returncode == 2 and "pip install vgamepad" in r.stderr
