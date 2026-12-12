"""Keyboard layouts, Executor/backends, Pipeline, platform helpers."""
import numpy as np
import pytest

import synth
from gesturectl import keyboard_layouts as kl
from gesturectl import platform_support as plat
from gesturectl.commands import Click, Move, Press, Release, Scroll, ToggleKeyboard
from gesturectl.config import Config
from gesturectl.output import Executor, RecordingBackend
from gesturectl.pipeline import Pipeline, make_controller


# --- layouts ----------------------------------------------------------------
@pytest.mark.parametrize("layout", [kl.EN, kl.EN_SHIFT, kl.TH, kl.TH_SHIFT])
def test_row_lengths_match_physical_keyboard(layout):
    assert [len(r) for r in layout] == [12, 12, 11, 10]


@pytest.mark.parametrize("layout", [kl.EN, kl.EN_SHIFT, kl.TH, kl.TH_SHIFT])
def test_no_duplicate_keys(layout):
    keys = "".join(layout)
    assert len(set(keys)) == len(keys)


def test_kedmanee_home_row_and_shift_pairs():
    assert kl.TH[2] == "ฟหกดเ้่าสวง"
    # same position = same physical key: unshifted/shifted pairs on a Kedmanee keyboard
    pairs = {"ภ": "๓", "ด": "โ", "ร": "ณ", "ก": "ฏ", "ท": "?", "ๅ": "+", "ฝ": "ฦ"}
    for low, high in pairs.items():
        r = next(i for i, row in enumerate(kl.TH) if low in row)
        assert kl.TH_SHIFT[r][kl.TH[r].index(low)] == high


def test_all_44_thai_consonants_reachable_except_obsolete():
    consonants = {chr(c) for c in range(0x0E01, 0x0E2F)} - {"ฃ", "ฅ"}
    assert consonants <= set("".join(kl.TH + kl.TH_SHIFT))


@pytest.mark.parametrize("ch, combining", [("ั", True), ("ิ", True), ("่", True), ("็", True),
                                           ("ำ", True), ("ก", False), ("เ", False), ("a", False)])
def test_combining_marks_get_dotted_circle(ch, combining):
    assert kl.is_combining(ch) is combining
    assert kl.key_label(ch) == ("◌" + ch if combining else ch)


def test_shift_is_one_shot_and_language_toggle():
    s = kl.KeyboardState()
    assert s.rows() == kl.EN            # default English in every mode (play18)
    s.toggle_shift()
    assert s.rows() == kl.EN_SHIFT
    s.after_type()
    assert s.rows() == kl.EN
    s.toggle_language()
    assert s.rows() == kl.TH


# --- Executor ---------------------------------------------------------------
def make_exec(**kw):
    b = RecordingBackend()
    return b, Executor(b, (1920, 1080), Config(), **kw)


def test_move_maps_and_clamps_to_screen():
    b, e = make_exec()
    e.execute(Move(-3, 9), 0.0)
    e2b, e2 = make_exec()
    e2.execute(Move(1, 1), 0.0)
    assert b.calls == [("move", 0, 1079)] and e2b.calls == [("move", 1919, 1079)]


def test_move_is_smoothed():
    b, e = make_exec()
    e.execute(Move(0, 0), 0.0)
    e.execute(Move(1, 1), 1 / 30)
    x = b.calls[-1][1]
    assert 0 < x < 1919


def test_other_commands_reach_backend():
    toggled = []
    b, e = make_exec(on_toggle_keyboard=lambda: toggled.append(1))
    e.execute_all([Click("left"), Click("right"), Press(), Release(), Scroll(-1), ToggleKeyboard()], 0)
    assert b.calls == [("click", "left"), ("click", "right"), ("press",), ("release",), ("scroll", -1)]
    assert toggled == [1]


def test_safe_stop_releases_only_when_held():
    b, e = make_exec()
    e.safe_stop()
    assert b.calls == []
    e.execute(Press(), 0)
    e.safe_stop()
    e.safe_stop()
    assert b.calls == [("press",), ("release",)]


def test_executor_rejects_bad_input():
    with pytest.raises(ValueError):
        Executor(RecordingBackend(), (0, 1080), Config())
    _, e = make_exec()
    with pytest.raises(TypeError):
        e.execute("click", 0)


def test_recording_backend_echo_skips_moves():
    lines = []
    b = RecordingBackend(echo=lines.append)
    b.move(1, 2)
    b.click("left")
    b.type_text("ก")
    assert lines == ["click left", "type ก"]


# --- Pipeline (fake detector, no camera) ------------------------------------
class FakeDetector:
    def __init__(self, seq):
        self.seq = iter(seq)

    def detect(self, frame, t):
        return next(self.seq)


FRAME = np.zeros((480, 640, 3), np.uint8)


def make_pipeline(seq, mode="hand"):
    b = RecordingBackend()
    toggled = []
    e = Executor(b, (1920, 1080), Config(), on_toggle_keyboard=lambda: toggled.append(1))
    return b, toggled, Pipeline(mode, FakeDetector(seq), e, Config())


def test_pipeline_end_to_end_click_and_toggle():
    seq = [synth.point()] * 5 + [synth.pinch_index()] * 6 + [synth.open_hand()] * 3 + [synth.fist()] * 40
    b, toggled, p = make_pipeline(seq)
    for i in range(len(seq)):
        p.process(FRAME, i / 30)
    kinds = [c[0] for c in b.calls]
    assert kinds.count("move") >= 3 and ("click", "left") in b.calls and toggled == [1]


def test_pipeline_pause_releases_drag_and_blocks_output():
    seq = [synth.pinch_index()] * 30 + [synth.pinch_index()] * 10
    b, _, p = make_pipeline(seq)
    for i in range(30):
        p.process(FRAME, i / 30)
    assert ("press",) in b.calls
    p.set_paused(True)
    assert b.calls[-1] == ("release",)
    n = len(b.calls)
    for i in range(30, 40):
        r = p.process(FRAME, i / 30)
        assert r.commands == []
    assert len(b.calls) == n


def test_pipeline_shutdown_releases_drag():
    b, _, p = make_pipeline([synth.pinch_index()] * 30)
    for i in range(30):
        p.process(FRAME, i / 30)
    p.shutdown()
    assert b.calls[-1] == ("release",) and b.calls.count(("release",)) == 1


def test_pipeline_status_lines():
    _, _, p = make_pipeline([synth.point()])
    r = p.process(FRAME, 0)
    assert r.status[0].startswith("mode: hand") and "pinch R" in r.status[1]
    _, _, p = make_pipeline([synth.face()], mode="face")
    r = p.process(FRAME, 0)
    assert "EAR L 0.30" in r.status[1]


def test_make_controller_rejects_unknown_mode():
    with pytest.raises(ValueError):
        make_controller("feet", Config())


@pytest.mark.parametrize("session, xwayland, warned", [
    ("wayland", False, False),     # variable says Wayland, but the X server is a real one
    ("x11", True, True),           # the X server is XWayland whatever the variable says
    ("wayland", True, True),
    ("x11", False, False)])
def test_wayland_check_trusts_the_x_server(session, xwayland, warned):
    notes = plat.environment_warnings({"XDG_SESSION_TYPE": session, "DISPLAY": ":0"}, "linux",
                                      xwayland=xwayland)
    assert bool(notes) is warned


def test_x_server_check_without_server_is_unknown():
    assert plat.x_server_is_xwayland(":987") is None


# --- platform helpers ---------------------------------------------------------
def test_thai_font_choice_and_fallback():
    key = plat.os_key()
    first = plat._THAI_FONTS[key][0]
    assert plat.thai_font([first, "Arial"]) == first
    assert plat.thai_font(["Arial"]) == "TkDefaultFont"


@pytest.mark.parametrize("env, os_name, expect", [
    ({"XDG_SESSION_TYPE": "wayland", "DISPLAY": ":0"}, "linux", "Wayland"),
    ({}, "linux", "DISPLAY"),
    ({"XDG_SESSION_TYPE": "x11", "DISPLAY": ":0"}, "linux", None),
    ({}, "mac", "Accessibility"),
    ({}, "win", None),
])
def test_environment_warnings(env, os_name, expect):
    notes = plat.environment_warnings(env, os_name, xwayland=None)   # X server not asked
    if expect is None:
        assert notes == []
    else:
        assert len(notes) == 1 and expect in notes[0]


def test_dpi_awareness_is_noop_off_windows():
    if not plat.IS_WINDOWS:
        assert plat.enable_dpi_awareness() is False


def test_camera_backends_listed_for_this_os():
    import cv2
    backends = plat.camera_backends()
    assert backends[-1] == cv2.CAP_ANY and len(backends) >= 2


# --- X11 typer keysym rule (pure) ----------------------------------------------
@pytest.mark.parametrize("ch, keysym", [("a", 0x61), ("~", 0x7E), ("é", 0xE9),
                                        ("ก", 0x01000E01), ("ั", 0x01000E31), ("฿", 0x01000E3F)])
def test_x11_keysym_for_character(ch, keysym):
    from gesturectl.x11_typer import X11UnicodeTyper
    assert X11UnicodeTyper.keysym_for(ch) == keysym


def test_x11_typer_recognises_its_own_left_over_keycode():
    """A killed run leaves the borrowed keycode mapped on the X server (the mapping
    outlives the process); it must be recognised and taken back, or each run drains
    two keycodes until the Thai tests fail with 'no spare X keycodes to borrow'."""
    from gesturectl.x11_typer import X11UnicodeTyper
    borrowed = [0x01000E33] * 4 + [0] * 6          # what _set writes, server-padded
    assert X11UnicodeTyper._borrowed(borrowed)
    assert not X11UnicodeTyper._borrowed([0] * 10)  # a genuinely empty keycode: found anyway
    assert not X11UnicodeTyper._borrowed([0x6B, 0, 0x6B, 0] + [0] * 6)   # a real layout
    assert not X11UnicodeTyper._borrowed([0x01000E33, 0x01000E31, 0, 0] + [0] * 6)
