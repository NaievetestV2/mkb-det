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
                                 PadUpdate, Scroll,
                                 Tap)
from gesturectl.config import Config
from gesturectl.detector import AirObservation
from gesturectl.game_control import (FaceStick, GameControl, GamepadControl, PoseAction,
                                     stick_vector)
from gesturectl.gamepad import NEUTRAL, PadState, RecordingGamepad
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


@pytest.mark.parametrize("nose_dx, expect", [(0, 0.0), (-3, 0.0), (-60, 1.0), (60, -1.0)])
def test_face_stick_directions_and_dead_zone(nose_dx, expect):
    fs = FaceStick(Config())
    _, t = settle(fs, synth.face())                            # calibrates straight ahead
    (x, y), _ = settle(fs, synth.face(nose=(nose_dx, 0)), t0=t)
    assert x == pytest.approx(expect, abs=1e-3) and y == 0     # user turns right = nose to smaller x


def test_face_stick_ignores_moving_closer_or_sideways():
    """The old version turned the view when the user leaned or sat back (bug report)."""
    fs = FaceStick(Config())
    _, t = settle(fs, synth.face())
    moved = [(x * 0.5 + 100, y * 0.5 + 60) for x, y in synth.face()]   # further away + shifted
    (x, y), _ = settle(fs, moved, t0=t)
    assert (x, y) == (0.0, 0.0)


def test_face_stick_dead_zone_has_hysteresis():
    cfg = Config()
    fs = FaceStick(cfg)
    _, t = settle(fs, synth.face())
    just_out = -(cfg.look_deadzone * 1.1) * FW
    (x, _), t = settle(fs, synth.face(nose=(just_out, 0)), t0=t)
    assert x > 0
    (x, _), t = settle(fs, synth.face(nose=(just_out * 0.8, 0)), t0=t)   # back inside, above 70 %
    assert x > 0
    (x, _), t = settle(fs, synth.face(nose=(just_out * 0.4, 0)), t0=t)
    assert x == 0


def test_face_stick_curve_invert_and_recalibrate():
    cfg = Config(look_invert_y=True)
    fs = FaceStick(cfg)
    _, t = settle(fs, synth.face())
    (_, y), t = settle(fs, synth.face(nose=(0, 60)), t0=t)
    assert y == pytest.approx(-1.0, abs=1e-3)                   # down is up when inverted
    fs.recalibrate()
    assert fs.calibrating
    assert fs.update(synth.face(nose=(0, 60)), t) == (0.0, 0.0)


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
    d.frame(left=synth.pose("thumb"), face=FACE, n=15)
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
    d = game().frame(left=synth.pose("thumb"), right=synth.pose("index+pinky"), n=40)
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


def test_head_turn_turns_the_view_at_full_speed():
    d = game().frame(face=synth.face(), n=25)                   # calibration
    d.frame(face=synth.face(nose=(-60, 0)), n=15)                # let the smoothing settle
    d.clear().frame(face=synth.face(nose=(-60, 0)), n=30)        # 1 s, head turned right
    v = looks(d)
    assert len(v) == 30                                         # a speed every frame
    assert all(x.vx == pytest.approx(Config().look_speed) and x.vy == 0 for x in v)
    assert not any(isinstance(c, MoveBy) for c in d.out)        # no per-frame jumps


def test_slow_look_keeps_a_small_speed():
    cfg = Config(look_speed=10.0)
    d = Driver(GameControl(cfg)).frame(face=synth.face(), n=25)
    d.frame(face=synth.face(nose=(0, 60)), n=15)
    d.clear().frame(face=synth.face(nose=(0, 60)), n=30)
    assert looks(d)[-1] == LookVelocity(0.0, 10.0)


def test_straight_ahead_small_wobble_and_no_face_do_not_move():
    d = game().frame(face=synth.face(), n=25).frame(face=synth.face(nose=(3, 2)), n=10).frame(n=10)
    assert all(v == LookVelocity(0.0, 0.0) for v in looks(d))


def test_finish_stops_the_view_turning():
    d = game().frame(face=synth.face(), n=25).frame(face=synth.face(nose=(-60, 0)), n=20)
    assert looks(d)[-1].vx > 0
    assert LookVelocity(0.0, 0.0) in d.c.finish()


# --- continuous look output (MotionPump) ---------------------------------------------------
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
    return Driver(GamepadControl(Config(**cfg)), world=True)


def last_state(d):
    return [c for c in d.out if isinstance(c, PadUpdate)][-1].state


def grip(thumb=(0.0, 0.0), index="bent", middle=False, ring=False, pinky=False):
    """A hand holding the imaginary pad: fingers curled, thumb moved by `thumb`
    (hand sizes, as the user sees it: + x = right, + y = down)."""
    pts = synth.hand(index=index == "straight", middle=middle, ring=ring, pinky=pinky)
    size = max(math.dist(pts[0], pts[9]), math.dist(pts[5], pts[17]))
    x, y = pts[4]
    pts[4] = (x - thumb[0] * size, y + thumb[1] * size)         # unmirrored image
    return pts


def test_gamepad_thumbs_are_the_sticks():
    d = pad().frame(left=grip(), right=grip(), n=10)            # rest learnt
    assert last_state(d) == NEUTRAL
    d.frame(left=grip(thumb=(0, -0.6)), right=grip(thumb=(0.6, 0)), n=1)
    s = last_state(d)
    assert (s.lx, s.ly) == (pytest.approx(0, abs=1e-6), pytest.approx(-1))
    assert (s.rx, s.ry) == (pytest.approx(1), pytest.approx(0, abs=1e-6))


def test_gamepad_small_thumb_wobble_is_ignored():
    d = pad().frame(left=grip(), n=10).frame(left=grip(thumb=(0.05, 0.05)), n=1)
    assert (last_state(d).lx, last_state(d).ly) == (0.0, 0.0)


def test_gamepad_index_bend_is_trigger_and_straightening_is_bumper():
    d = pad().frame(left=grip(index="straight"), right=grip(), n=10)
    d.frame(left=grip(index="bent"), right=grip(index="straight"), n=5)
    s = last_state(d)
    assert s.lt == pytest.approx(1.0) and "rb" in s.buttons and s.rt == 0.0


def test_gamepad_lifted_fingers_are_buttons():
    d = pad().frame(left=grip(), right=grip(), n=10)
    d.frame(left=grip(pinky=True), right=grip(middle=True), n=5)
    assert last_state(d).buttons == {"y", "a"}
    d.frame(left=grip(), right=grip(middle=True, ring=True, pinky=True, index="straight"), n=5)
    assert last_state(d).buttons == {"start"}                  # open hand: only Start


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
    monkeypatch.setitem(sys.modules, "vgamepad", None)          # import fails
    with pytest.raises(GamepadUnavailable, match="pip install vgamepad"):
        VGamepadBackend()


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


def test_pipeline_gamepad_pause_centres_pad():
    import numpy as np
    g = RecordingGamepad()
    cfg = Config()
    obs = AirObservation(hands={"right": synth.pose("index+middle")})
    pipe = Pipeline("gamepad", FakeDetector(obs), Executor(RecordingBackend(), (100, 100), cfg,
                                                           gamepad=g), cfg)
    frame = np.zeros((480, 640, 3), np.uint8)
    for i in range(15):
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
