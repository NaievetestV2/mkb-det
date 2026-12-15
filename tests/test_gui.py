"""GUI + real OS input tests. Need tkinter and a display.

Linux: tools/run_tests.sh starts Xvfb + the Openbox window manager (click-to-focus)
so the focus test means something. On Windows/macOS run pytest on a desktop session.
"""
import os
import threading
import time

import numpy as np
import pytest

import synth
from conftest import needs_gui
from gesturectl.config import Config
from gesturectl.output import RecordingBackend

pytestmark = needs_gui


@pytest.fixture
def root():
    import tkinter as tk
    r = tk.Tk()
    r.geometry("300x100+0+0")
    yield r
    try:
        r.destroy()
    except tk.TclError:
        pass


def pump(root, seconds=0.3):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        root.update()
        time.sleep(0.01)


# --- VirtualKeyboard (recorded output) ----------------------------------------
def test_keyboard_builds_all_keys_and_types(root):
    from gesturectl.keyboard_layouts import EN, TH
    from gesturectl.virtual_keyboard import VirtualKeyboard
    rec = RecordingBackend()
    kb = VirtualKeyboard(root, rec)
    assert not kb.visible()
    assert len(kb.buttons) == sum(map(len, EN)) + 5    # default English in every mode
    kb.buttons["ไทย/EN"].invoke()                        # switch to Thai for the rest
    assert len(kb.buttons) == sum(map(len, TH)) + 5
    assert kb.buttons["ั"].cget("text") == "◌ั"
    kb.buttons["ก"].invoke()
    kb.buttons["Shift"].invoke()
    kb.buttons["๓"].invoke()            # after Shift the ภ key shows ๓
    kb.buttons["ก"].invoke()            # shift was one-shot
    kb.buttons["ไทย/EN"].invoke()
    kb.buttons["a"].invoke()
    for k in ("space", "backspace", "enter"):
        kb.buttons[k].invoke()
    assert rec.calls == [("type", "ก"), ("type", "๓"), ("type", "ก"), ("type", "a"),
                         ("tap", "space"), ("tap", "backspace"), ("tap", "enter")]
    kb.toggle()
    pump(root, 0.2)
    assert kb.visible()
    kb.toggle()
    assert not kb.visible()


def test_pad_view_shows_live_state_and_calibration_hint(root):
    from gesturectl.gamepad import PadState
    from gesturectl.pad_view import _PAD_W, ACCENT, PadView

    v = PadView(root, players=2)
    v.set_state(0, PadState(lx=1.0, ly=-1.0, lt=0.5, buttons=frozenset({"a", "lb", "up"})))
    it = v._items[0]
    x1, y1, x2, y2 = v._cv.coords(it["ls"])
    assert (x1 + x2) / 2 == 118 + 11 and (y1 + y2) / 2 == 160 - 11  # stick fully right+up
    assert v._cv.itemcget(it["buttons"]["a"], "fill") == ACCENT
    assert v._cv.itemcget(it["lb"], "fill") == ACCENT
    assert v._cv.itemcget(it["dpad"]["up"], "fill") == ACCENT
    lt = v._cv.coords(it["lt_fill"])
    assert lt[3] - lt[1] == 9 and lt[3] == 34     # tab filled half its height at lt=0.5
    assert v._cv.itemcget(it["hint"], "state") == "hidden"
    v.set_state(1, PadState(lx=1.0), calibrating=True)
    it1 = v._items[1]
    assert v._cv.itemcget(it1["hint"], "state") == "normal"
    x1, _, x2, _ = v._cv.coords(it1["ls"])
    assert (x1 + x2) / 2 == 118 + _PAD_W         # calibrating: neutral, state ignored


# --- real X11 input through pynput -------------------------------------------
@pytest.fixture
def pynput_backend():
    from gesturectl.output import PynputBackend
    return PynputBackend()


def test_pynput_moves_real_cursor(root, pynput_backend):
    from pynput.mouse import Controller
    pynput_backend.move(123, 77)
    assert Controller().position == (123, 77)


def test_windows_letter_keys_press_by_vk_not_character(monkeypatch):
    """Regression (Windows 11 live): status said HELD, game got nothing. pynput's
    char path uses VkKeyScan('w') - no key produces Latin 'w' on a Thai layout, so
    it falls back to a UNICODE event (WM_CHAR only, no WM_KEYDOWN for GLFW).
    On win32, single letters/digits must press by virtual-key code instead."""
    import sys

    from pynput.keyboard import KeyCode   # pre-import: pynput picks its backend by
                                          # sys.platform AT IMPORT, so patching the
                                          # platform first would break the import itself
    from gesturectl import output as gout
    backend = gout.PynputBackend.__new__(gout.PynputBackend)   # no Controllers needed
    backend._keys, backend._vks = {}, {}
    monkeypatch.setattr(sys, "platform", "win32")
    w = backend._key("w")
    assert isinstance(w, KeyCode)
    assert w.vk == ord("W") and w.char is None        # VK code, no char resolution
    assert backend._key("W") is w                     # cached, case-insensitive
    assert backend._key("5").vk == ord("5")
    monkeypatch.setattr(sys, "platform", "linux")
    assert backend._key("w") == "w"                   # non-Windows keeps the char path


THAI_CASES = ["สวัสดี", "วั", "ำ", "กั", "ภาษาไทย", "ก่ำ", "๑๒๓ฎฑ", "hello World!", "เกษมณี ฿100"]


@pytest.mark.parametrize("text", THAI_CASES)
def test_backend_types_text_one_key_at_a_time(root, pynput_backend, text):
    """One key per press, as the virtual keyboard sends it. Linux uses x11_typer for non-ASCII."""
    import tkinter as tk
    entry = tk.Entry(root)
    entry.pack()
    pump(root, 0.3)
    entry.focus_force()
    pump(root, 0.3)
    for ch in text:
        pynput_backend.type_text(ch)
        pump(root, 0.05)
    pynput_backend.tap("backspace")
    pump(root, 0.3)
    assert entry.get() == text[:-1]


def click_key(root, backend, kb, key, entry):
    import tkinter as tk  # noqa: F401
    entry.focus_force()
    pump(root, 0.3)
    b = kb.buttons[key]
    x, y = b.winfo_rootx() + b.winfo_width() // 2, b.winfo_rooty() + b.winfo_height() // 2
    backend.move(x, y)
    pump(root, 0.1)
    backend.click("left")
    pump(root, 0.8)


def make_kb_and_entry(root, backend, non_activating):
    import tkinter as tk
    from gesturectl.virtual_keyboard import VirtualKeyboard
    entry = tk.Entry(root)
    entry.pack()
    kb = VirtualKeyboard(root, backend, non_activating=non_activating)
    kb.geometry("+0+200")
    kb.toggle()
    pump(root, 0.6)
    assert kb.winfo_ismapped()
    return kb, entry


def test_virtual_keyboard_click_does_not_steal_focus(root, pynput_backend):
    """Real mouse click on a key while a text box has focus: the character must land
    in the text box, which keeps focus (report 2.7 / 3.7 item 5)."""
    kb, entry = make_kb_and_entry(root, pynput_backend, non_activating=True)
    click_key(root, pynput_backend, kb, "ก", entry)
    click_key(root, pynput_backend, kb, "ข", entry)
    assert entry.get() == "กข"
    assert root.focus_get() == entry


def test_control_ordinary_window_does_steal_focus(root, pynput_backend):
    """Control experiment: the same keyboard WITHOUT the non-activating setup.
    Under a click-to-focus window manager the click moves focus to the keyboard,
    so the character does not reach the text box. Shows the setup is needed."""
    import os
    if os.environ.get("GESTURECTL_WM") != "openbox":
        pytest.skip("needs a known click-to-focus WM (tools/run_tests.sh starts openbox)")
    kb, entry = make_kb_and_entry(root, pynput_backend, non_activating=False)
    click_key(root, pynput_backend, kb, "ก", entry)
    assert entry.get() == ""


# --- App main loop with fake camera / detector ---------------------------------
class FakeCamera:
    def __init__(self, n, fps=None):
        self.n, self.released, self.fps = n, False, fps

    @property
    def stalled(self):                    # exhausted fake device: no frame will ever come
        return self.n <= 0

    def read(self):
        if self.n <= 0:
            return None
        self.n -= 1
        if self.fps:                              # real-time pace: poses must be held 0.3 s
            time.sleep(1 / self.fps)
        return np.zeros((480, 640, 3), np.uint8)

    def release(self):
        self.released = True


class FakeDetector:
    def __init__(self):
        self.closed = False

    def detect(self, frame, t):
        return synth.point()

    def close(self):
        self.closed = True


def test_app_runs_and_shuts_down_cleanly_when_camera_stops():
    from gesturectl.app import App
    rec, cam, det, logs = RecordingBackend(), FakeCamera(15), FakeDetector(), []
    app = App("hand", Config(camera_retries=3), rec, cam, det, log=logs.append)
    assert app.run() == 0
    assert app.frames == 15
    assert cam.released and det.closed
    assert sum(c[0] == "move" for c in rec.calls) >= 13          # 2 debounce frames
    assert any("stopping" in m for m in logs)


# --- non-blocking camera reader (Windows freeze fix) ----------------------------
class FakeCap:
    """cv2.VideoCapture stand-in: read() pops queued (ok, frame) pairs."""

    def __init__(self, frames=()):
        self.frames, self.released = list(frames), False
        self._lock = threading.Lock()

    def read(self):
        with self._lock:
            return (True, self.frames.pop(0)) if self.frames else (False, None)

    def release(self):
        self.released = True


def _fake_camera(cap, **kw):
    from gesturectl.camera import Camera
    cam = object.__new__(Camera)
    cam.cap = cap
    cam._start_reader(**kw)
    return cam


def _next_frame(cam, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        frame = cam.read()
        if frame is not None:
            return frame
        time.sleep(0.005)
    raise AssertionError("reader thread delivered no frame")


def test_camera_read_hands_out_each_new_frame_once():
    cap = FakeCap(["a"])
    cam = _fake_camera(cap)
    try:
        assert _next_frame(cam) == "a"
        assert cam.read() is None              # nothing new since the last read()
        cap.frames.append("b")
        assert _next_frame(cam) == "b"
        assert cam.read() is None
    finally:
        cam.release()
    assert cap.released


def test_camera_stalled_only_after_a_quiet_period():
    cap = FakeCap()
    cam = _fake_camera(cap, stall_after=0.05)
    try:
        assert not cam.stalled
        time.sleep(0.09)
        assert cam.stalled
        cap.frames.append("x")
        assert _next_frame(cam) == "x"
        assert not cam.stalled
    finally:
        cam.release()


class StuckCap:
    """A wedged device: read() blocks until the test lets it go."""

    def __init__(self):
        self.released, self.entered, self.unblock = False, threading.Event(), threading.Event()

    def read(self):
        self.entered.set()
        self.unblock.wait(10)                  # bounded so a failed test cannot hang forever
        return (False, None)

    def release(self):
        self.released = True


def test_camera_release_skips_release_when_reader_is_stuck(capsys):
    cap = StuckCap()
    cam = _fake_camera(cap)
    assert cap.entered.wait(2)                 # reader thread is inside cap.read()
    t0 = time.monotonic()
    cam.release()
    assert time.monotonic() - t0 < 2           # did not wait for the wedged read
    assert not cap.released                    # cross-thread release skipped (Windows crash)
    assert "stuck in cap.read()" in capsys.readouterr().err
    cap.unblock.set()
    cam._thread.join(timeout=2)
    assert not cam._thread.is_alive()


# --- App.step: stall counting, exception-proof loop, watchdog -------------------
class StubCamera:
    """App-level camera stub: queued frames out of read(), stalled set by the test."""

    def __init__(self, frames=(), stalled=False):
        self.frames, self.stalled, self.released = list(frames), stalled, False

    def read(self):
        return self.frames.pop(0) if self.frames else None

    def release(self):
        self.released = True


def _step_app(cam, logs=None):
    from gesturectl.app import App
    app = App("hand", Config(camera_retries=3), RecordingBackend(), cam, FakeDetector(),
              log=(logs.append if logs is not None else (lambda *_: None)))
    scheduled = []
    app.root.after = lambda ms, fn: scheduled.append(ms)
    app._running = True
    return app, scheduled


def _destroy(app):
    try:
        app.root.destroy()
    except Exception:
        pass


def test_step_with_no_new_frame_is_not_a_camera_failure():
    app, scheduled = _step_app(StubCamera(stalled=False))
    try:
        for _ in range(5):
            app.step()
        assert app._failures == 0 and app._running
        assert scheduled == [5] * 5            # poll again soon, no failure counted
    finally:
        _destroy(app)


def test_step_counts_stalled_reads_toward_the_camera_fail_safe():
    logs = []
    app, scheduled = _step_app(StubCamera(stalled=True), logs=logs)
    try:
        app.step()
        app.step()
        assert app._failures == 2 and scheduled == [30, 30]
        app.step()                             # 3rd stall: retries exhausted -> clean quit
        assert not app._running
        assert scheduled == [30, 30]           # quitting schedules nothing
        assert any("stopping" in m for m in logs)
    finally:
        _destroy(app)


def test_step_survives_a_raising_pipeline_and_keeps_scheduling(capsys):
    frame = np.zeros((480, 640, 3), np.uint8)
    app, scheduled = _step_app(StubCamera([frame] * 3))

    def boom(_frame, _t):
        raise RuntimeError("detector exploded")

    app.pipeline.process = boom
    try:
        for _ in range(3):
            app.step()                         # must not raise out of the Tk callback
        assert scheduled == [100, 100, 100]    # exactly one reschedule per step
        assert app.frames == 0
        err = capsys.readouterr().err
        assert "app step failed" in err and "detector exploded" in err
    finally:
        _destroy(app)


def test_execute_all_drops_a_failing_command_and_continues(capsys):
    from gesturectl.commands import Click
    from gesturectl.output import Executor

    class FlakyBackend(RecordingBackend):
        def click(self, button):
            if button == "left":
                raise RuntimeError("backend boom")
            super().click(button)

    b = FlakyBackend()
    Executor(b, (100, 100), Config()).execute_all([Click("left"), Click("right")], 0)
    assert b.calls == [("click", "right")]     # second command still ran
    assert "dropping command" in capsys.readouterr().err


def test_pipeline_stage_hook_marks_detect_control_execute():
    from gesturectl.output import Executor
    from gesturectl.pipeline import Pipeline
    stages = []
    pipe = Pipeline("hand", FakeDetector(), Executor(RecordingBackend(), (100, 100), Config()),
                    Config(), stage_hook=stages.append)
    pipe.process(np.zeros((480, 640, 3), np.uint8), 0.0)
    assert stages == ["detect", "control", "execute"]
    pipe.shutdown()


def test_watchdog_reports_a_stuck_stage_once_per_episode(capsys):
    app, _ = _step_app(StubCamera())
    try:
        app._stage = "detect"
        app._last_step_at = time.monotonic() - 1         # under the 3 s threshold
        assert app._watchdog_check() is None
        app._last_step_at = time.monotonic() - 10
        assert app._watchdog_check() >= 10
        assert "app stuck for 10" in capsys.readouterr().err
        assert app._watchdog_check() is None             # same episode: no repeat
        assert capsys.readouterr().err == ""
        app._note_step_done()                            # recovered: a new episode reports again
        app._stage = "execute"
        app._last_step_at = time.monotonic() - 10
        assert app._watchdog_check() >= 10
        assert "stage: execute" in capsys.readouterr().err
    finally:
        _destroy(app)


def test_watchdog_thread_prints_and_stops_cleanly(capsys):
    app, _ = _step_app(StubCamera())
    try:
        app._start_watchdog()
        app._stage = "camera"
        app._last_step_at = time.monotonic() - 10
        deadline = time.monotonic() + 2
        err = ""
        while time.monotonic() < deadline and "app stuck" not in err:
            time.sleep(0.05)
            err += capsys.readouterr().err
        assert "app stuck for 10" in err and "stage: camera" in err
    finally:
        app._stop_watchdog()
        _destroy(app)
    assert app._watchdog_thread is None


# --- air mode ------------------------------------------------------------------
def test_pynput_holds_shift_across_other_keys(root, pynput_backend):
    """Air mode holds keys (KeyDown/KeyUp): Shift held while 'a' is tapped gives 'A'."""
    import tkinter as tk
    entry = tk.Entry(root)
    entry.pack()
    pump(root, 0.3)
    entry.focus_force()
    pump(root, 0.3)
    pynput_backend.key_down("shift")
    pynput_backend.tap("a")
    pump(root, 0.1)
    pynput_backend.key_up("shift")
    pynput_backend.tap("a")
    pump(root, 0.3)
    assert entry.get() == "Aa"


def test_pynput_knows_the_common_key_names(pynput_backend):
    from gesturectl.keys import KEY_NAMES
    common = KEY_NAMES - {"menu", "insert"}          # not on every OS
    assert all(pynput_backend._key(k) is not None for k in common)
    assert pynput_backend._key("x") == "x"


class FakeAirDetector(FakeDetector):
    def detect(self, frame, t):
        from gesturectl.detector import AirObservation
        return AirObservation(face=synth.face(), hands={"left": synth.pose("fist"),
                                                        "right": synth.pose("index")})


def test_air_app_runs_shows_info_and_releases_keys_on_exit():
    from gesturectl.air_control import AirControl
    from gesturectl.app import App
    from gesturectl.recognizer import Recognizer
    cfg = Config(camera_retries=3)
    rec, cam, det = RecordingBackend(), FakeCamera(30, fps=30), FakeAirDetector()
    control = AirControl(cfg, Recognizer(), teach="a")
    # startup_countdown=0: these tests drive the app for ~1 s of session time, while the
    # real app waits out the "look at your game" prompt first (Pipeline startup gate)
    app = App("air", cfg, rec, cam, det, log=lambda *_: None, control=control,
              startup_countdown=0.0)
    assert app.info is not None
    assert app.run() == 0
    assert app.frames == 30 and cam.released and det.closed
    assert ("key_down", "shift") in rec.calls
    assert rec.calls[-1] == ("key_up", "shift")                 # released at shutdown
    assert any(c[0] == "move" for c in rec.calls)               # face moved the mouse


# --- game mode: real browser with pointer lock (EaglercraftX-style) ---------------
def _playwright_js():
    import shutil
    import subprocess
    node = shutil.which("node")
    if not node:
        return None, None
    try:
        path = subprocess.run([node, "-e", "console.log(require.resolve('playwright'))"],
                              capture_output=True, text=True, timeout=30,
                              env={**os.environ, "NODE_PATH": os.environ.get(
                                  "NODE_PATH", "/opt/node-tools/node_modules")}).stdout.strip()
    except Exception:
        return None, None
    return (node, path) if path else (None, None)


def test_pointer_locked_browser_receives_relative_look_keys_and_buttons():
    """Browser Minecraft reads the camera from movementX/Y under pointer lock. Relative
    moves (MoveBy -> move_rel) must arrive 1:1; held keys/buttons and the wheel too."""
    import json
    import subprocess
    import sys
    from pathlib import Path
    node, pw = _playwright_js()
    if not node:
        pytest.skip("needs node + playwright (JavaScript) with Chromium")
    script = Path(__file__).parent / "browser" / "pointer_lock.js"
    r = subprocess.run([node, str(script), sys.executable, pw], capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert res["locked"] is True
    assert res["movement"] == [200, -100]                     # 20 x (10, -5) px
    assert res["keys"][:2] == ["down:KeyW", "up:KeyW"]
    assert res["keys"][-2:] == ["down:KeyE", "up:KeyE"]
    assert res["buttons"] == ["down:0", "up:0", "down:2", "up:2"]
    assert res["wheel"] == [1]                                # scroll(-1) = wheel down = next hotbar slot


class FakeGameDetector(FakeDetector):
    def detect(self, frame, t):
        from gesturectl.detector import AirObservation
        return AirObservation(face=synth.face(), hands={"right": synth.pose("fist")})


@pytest.mark.parametrize("hotkey_pause", [False, True])
def test_game_app_holds_attack_and_f8_pauses(hotkey_pause):
    from gesturectl.app import App
    cfg = Config(camera_retries=3)
    rec, cam, det = RecordingBackend(), FakeCamera(30, fps=30), FakeGameDetector()
    app = App("game", cfg, rec, cam, det, log=lambda *_: None, global_hotkeys=True,
              startup_countdown=0.0)               # see the air test: no prompt wait here
    assert app.hotkeys is not None                     # pynput listener started on this display
    if hotkey_pause:
        app.hotkeys.events.put("pause")                # what pressing F8 in the game queues
    assert app.run() == 0
    if hotkey_pause:
        assert app.pipeline.paused and ("mouse_down", "left") not in rec.calls
    else:
        assert ("mouse_down", "left") in rec.calls
        assert rec.calls[-1] == ("mouse_up", "left")    # released at shutdown


def test_global_hotkey_process_sees_real_f8_and_f9(pynput_backend):
    """F8/F9 pressed system-wide (here: injected through XTest) reach the app's queue."""
    from gesturectl.hotkeys import GlobalHotkeys
    hk = GlobalHotkeys()
    assert hk.start()
    try:
        got = []
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and "pause" not in got:   # child needs time to start
            pynput_backend.tap("f8")
            time.sleep(0.5)
            got += hk.drain()
        pynput_backend.tap("f9")
        time.sleep(0.5)
        got += hk.drain()
        assert "pause" in got and got[-1] == "recalibrate"
    finally:
        hk.stop()


def test_xvfb_is_not_xwayland():
    from gesturectl import platform_support as plat
    assert plat.x_server_is_xwayland() is False
