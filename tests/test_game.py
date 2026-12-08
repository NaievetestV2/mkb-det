"""Game mode (keyboard + mouse) and gamepad mode. Hand/face landmarks are SYNTHETIC."""
import subprocess
import sys
import types

import pytest

import synth
from conftest import ROOT
from gesturectl import game_keymap as gk
from gesturectl.commands import (KeyDown, KeyUp, MouseDown, MouseUp, MoveBy, PadUpdate, Scroll,
                                 Tap)
from gesturectl.config import Config
from gesturectl.detector import AirObservation
from gesturectl.game_control import (FaceStick, GameControl, GamepadControl, PoseAction,
                                     stick_vector)
from gesturectl.gamepad import NEUTRAL, PadState, RecordingGamepad
from gesturectl.hotkeys import GlobalHotkeys
from gesturectl.output import Executor, RecordingBackend
from gesturectl.pipeline import Pipeline

DT = 1 / 30
H = synth.SIZE[1]


class Driver:
    def __init__(self, control):
        self.c, self.t, self.out = control, 0.0, []

    def frame(self, left=None, right=None, face=None, n=1):
        for _ in range(n):
            hands = {k: v for k, v in (("left", left), ("right", right)) if v is not None}
            self.out += self.c.update(AirObservation(face, hands), synth.SIZE, self.t)
            self.t += DT
        return self

    def inputs(self):
        return [c for c in self.out if not isinstance(c, (MoveBy, PadUpdate))]

    def clear(self):
        self.out = []
        return self


def walk_hand(dx_user=0.0, dy=0.0, name="open"):
    """Left hand moved by (dx_user, dy) pixels as the user sees it (mirrored preview)."""
    return synth.pose(name, offset=(-dx_user, dy))


def game(**cfg):
    return Driver(GameControl(Config(**cfg)))


def start_walking(d, name="open"):
    return d.frame(left=walk_hand(name=name), n=12)          # pose held -> walk active, anchored


# --- pose maps -------------------------------------------------------------------------
def test_default_maps_are_valid():
    for m in (gk.GAME_LEFT_DEFAULT, gk.GAME_RIGHT_DEFAULT):
        gk.parse_map(m, gk.validate_game_action)
    for m in (gk.PAD_LEFT_DEFAULT, gk.PAD_RIGHT_DEFAULT):
        gk.parse_map(m, gk.validate_pad_action)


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


@pytest.mark.parametrize("action, ok", [
    ("stick", True), ("sprint", True), ("pad:a", True), ("pad:lt+rt", True), ("pad:up", True),
    ("pad:z", False), ("pad:", False), ("walk", False), ("key:w", False)])
def test_validate_pad_action(action, ok):
    if ok:
        gk.validate_pad_action(action)
    else:
        with pytest.raises(ValueError):
            gk.validate_pad_action(action)


@pytest.mark.parametrize("bad", [{"walk_keys": "wasdx"}, {"walk_keys": "w a "}, {"sprint_key": "hyper"},
                                 {"look_deadzone": 0.1, "look_range": 0.05},
                                 {"walk_deadzone": 0.2}, {"game_left_poses": {"open": "pad:a"}},
                                 {"pad_right_poses": {"fist": "mouse:left"}}, {"look_invert_y": 1}])
def test_config_rejects_bad_game_values(bad):
    with pytest.raises(ValueError):
        Config.from_dict(bad)


def test_config_game_maps_merge_with_defaults():
    cfg = Config.from_dict({"game_right_poses": {"fist": "key:f"}})
    assert cfg.game_right_poses["fist"] == "key:f"
    assert cfg.game_right_poses["index"] == "mouse:right"


# --- building blocks -----------------------------------------------------------------
def test_pose_action_hold_edge_and_immediate_release_on_loss():
    pa = PoseAction({"fist": "mouse:left"}, hold=0.25, stable_frames=2)
    assert pa.update("fist", 0.0) == ("rest", False)          # debounce
    assert pa.update("fist", 0.05) == ("rest", False)         # accepted now, timer starts
    assert pa.update("fist", 0.29) == ("rest", False)          # 0.24 s held
    assert pa.update("fist", 0.31) == ("mouse:left", True)
    assert pa.update("fist", 0.40) == ("mouse:left", False)
    assert pa.update(None, 0.43) == ("rest", False)           # no debounce on hand loss


def test_stick_vector_dead_zone_and_saturation():
    assert stick_vector((0.03, 0.0), 0.05, 0.12) == (0.0, 0.0)
    x, y = stick_vector((0.0, -0.085), 0.05, 0.12)
    assert x == 0 and y == pytest.approx(-0.5)
    x, y = stick_vector((1.0, 1.0), 0.05, 0.12)
    assert x == pytest.approx(2 ** -0.5) and y == pytest.approx(2 ** -0.5)


@pytest.mark.parametrize("nose_dx, expect", [(0, 0.0), (-5, 0.0), (-60, 1.0), (60, -1.0)])
def test_face_stick_directions_and_dead_zone(nose_dx, expect):
    fs = FaceStick(Config())
    fs.update(synth.face(), synth.SIZE)                        # neutral
    x, y = fs.update(synth.face(nose=(nose_dx, 0)), synth.SIZE)
    assert x == pytest.approx(expect) and y == 0               # user turns right = nose to smaller x


def test_face_stick_curve_invert_and_recalibrate():
    cfg = Config(look_invert_y=True)
    fs = FaceStick(cfg)
    fs.update(synth.face(), synth.SIZE)
    half = cfg.look_deadzone + (cfg.look_range - cfg.look_deadzone) / 2
    _, y = fs.update(synth.face(nose=(0, half * H)), synth.SIZE)
    assert y == pytest.approx(-(0.5 ** cfg.look_curve))        # down is up when inverted
    fs.recalibrate()
    assert fs.update(synth.face(nose=(0, half * H)), synth.SIZE) == (0.0, 0.0)


# --- game mode: walking -------------------------------------------------------------
@pytest.mark.parametrize("dx, dy, keys", [(0, -40, ["w"]), (0, 40, ["s"]), (-40, 0, ["a"]),
                                          (40, 0, ["d"]), (40, -40, ["w", "d"]), (10, -10, [])])
def test_walk_directions(dx, dy, keys):
    d = start_walking(game())
    assert d.inputs() == []                                    # anchored where the pose started
    d.frame(left=walk_hand(dx, dy), n=3)
    assert sorted(d.c.keys) == sorted(keys)


def test_walk_keys_have_hysteresis_and_release():
    d = start_walking(game())
    d.frame(left=walk_hand(0, -0.06 * H), n=3)
    assert d.c.keys == ["w"]
    d.frame(left=walk_hand(0, -0.04 * H), n=3)                 # below 0.05 but above 0.035: keep
    assert d.c.keys == ["w"]
    d.frame(left=walk_hand(0, -0.02 * H), n=3)
    assert d.c.keys == [] and d.inputs() == [KeyDown("w"), KeyUp("w")]


def test_sprint_and_sneak_add_their_key():
    d = start_walking(game(), "index+middle")
    d.frame(left=walk_hand(0, -40, "index+middle"), n=3)
    assert sorted(d.c.keys) == ["ctrl", "w"]
    d2 = start_walking(game(), "index")
    assert d2.c.keys == ["shift"]


def test_azerty_walk_keys():
    d = start_walking(game(walk_keys="zqsd"))
    d.frame(left=walk_hand(-40, -40), n=3)
    assert sorted(d.c.keys) == ["q", "z"]


def test_stopping_the_walk_pose_releases_walk_keys():
    d = start_walking(game())
    d.frame(left=walk_hand(0, -40), n=3)
    d.frame(left=synth.pose("fist"), n=3)
    assert d.inputs()[-1] == KeyUp("w") and d.c.keys == []


# --- game mode: actions ----------------------------------------------------------------
def test_right_fist_holds_attack_until_pose_changes():
    d = game().frame(right=synth.pose("fist"), n=12)
    assert d.inputs() == [MouseDown("left")]
    d.frame(right=synth.pose("open"), n=3)
    assert d.inputs() == [MouseDown("left"), MouseUp("left")]


def test_jump_while_walking_both_hands_at_once():
    d = start_walking(game())
    d.frame(left=walk_hand(0, -40), right=synth.pose("index+middle"), n=12)
    assert set(d.c.keys) == {"w", "space"}


def test_taps_and_scroll_fire_once_per_pose():
    d = game().frame(left=synth.pose("thumb"), right=synth.pose("index+pinky"), n=40)
    assert sorted(map(repr, d.inputs())) == sorted(map(repr, [Tap("e"), Scroll(-1)]))
    d.frame(left=synth.pose("fist"), right=synth.pose("open"), n=3)
    d.frame(left=synth.pose("pinky"), right=synth.pose("thumb+index"), n=12)
    assert Tap("f5") in d.inputs() and Scroll(1) in d.inputs()


def test_hand_leaving_releases_its_inputs_at_once():
    d = game().frame(right=synth.pose("fist"), left=walk_hand(), n=12)
    d.frame(left=walk_hand(0, -40), right=synth.pose("fist"), n=3)
    d.clear().frame(n=1)                                       # both hands gone, one frame
    assert sorted(map(repr, d.inputs())) == sorted(map(repr, [KeyUp("w"), MouseUp("left")]))


def test_finish_releases_everything():
    d = start_walking(game())
    d.frame(left=walk_hand(0, -40), right=synth.pose("fist"), n=12)
    out = d.c.finish()
    assert set(map(repr, out)) == {repr(KeyUp("w")), repr(MouseUp("left"))}
    assert d.c.keys == [] and d.c.buttons == []


# --- game mode: looking ------------------------------------------------------------------
def test_head_turn_turns_the_view_at_full_speed():
    d = game().frame(face=synth.face(), n=2)
    d.clear().frame(face=synth.face(nose=(-60, 0)), n=30)       # 1 s, head turned right
    moves = [c for c in d.out if isinstance(c, MoveBy)]
    assert sum(m.dx for m in moves) == pytest.approx(Config().look_speed, abs=2)
    assert all(m.dy == 0 for m in moves)


def test_slow_look_accumulates_sub_pixel_motion():
    cfg = Config(look_speed=10.0)                              # 1/3 px per frame at full turn
    d = Driver(GameControl(cfg)).frame(face=synth.face(), n=2)
    d.clear().frame(face=synth.face(nose=(0, 60)), n=30)
    assert sum(c.dy for c in d.out if isinstance(c, MoveBy)) in (9, 10)


def test_straight_ahead_and_no_face_do_not_move():
    d = game().frame(face=synth.face(), n=10).frame(face=synth.face(nose=(4, 3)), n=10).frame(n=10)
    assert not any(isinstance(c, MoveBy) for c in d.out)


# --- gamepad mode -----------------------------------------------------------------------
def pad(**cfg):
    return Driver(GamepadControl(Config(**cfg)))


def last_state(d):
    return [c for c in d.out if isinstance(c, PadUpdate)][-1].state


def test_gamepad_left_stick_from_hand_and_buttons_from_poses():
    d = pad().frame(left=walk_hand(), n=12)
    d.frame(left=walk_hand(0, -0.12 * H), right=synth.pose("index+middle"), n=12)
    s = last_state(d)
    assert s.lx == pytest.approx(0, abs=1e-6) and s.ly == pytest.approx(-1)
    assert s.buttons == {"a"}


def test_gamepad_sprint_clicks_left_stick_and_triggers():
    d = pad().frame(left=walk_hand(name="index+middle"), right=synth.pose("fist"), n=12)
    assert last_state(d).buttons == {"ls", "rt"}


def test_gamepad_right_stick_from_face():
    d = pad().frame(face=synth.face(), n=2).frame(face=synth.face(nose=(60, 0)), n=1)
    assert last_state(d).rx == pytest.approx(-1)


def test_gamepad_every_frame_sends_state_and_finish_is_neutral():
    d = pad().frame(n=5)
    assert len([c for c in d.out if isinstance(c, PadUpdate)]) == 5
    assert d.c.finish() == [PadUpdate(NEUTRAL)]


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
    for i in range(12):
        res = pipe.process(frame, i * DT)
    assert ("mouse_down", "left") in b.calls and res.status[0].startswith("mode: game")
    pipe.recalibrate()
    assert pipe.control.look.neutral is None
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
    for i in range(12):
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
