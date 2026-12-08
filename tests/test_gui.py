"""GUI + real OS input tests. Need tkinter and a display.

Linux: tools/run_tests.sh starts Xvfb + the Openbox window manager (click-to-focus)
so the focus test means something. On Windows/macOS run pytest on a desktop session.
"""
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
    from gesturectl.keyboard_layouts import TH
    from gesturectl.virtual_keyboard import VirtualKeyboard
    rec = RecordingBackend()
    kb = VirtualKeyboard(root, rec)
    assert not kb.visible()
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


# --- real X11 input through pynput -------------------------------------------
@pytest.fixture
def pynput_backend():
    from gesturectl.output import PynputBackend
    return PynputBackend()


def test_pynput_moves_real_cursor(root, pynput_backend):
    from pynput.mouse import Controller
    pynput_backend.move(123, 77)
    assert Controller().position == (123, 77)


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
    def __init__(self, n):
        self.n, self.released = n, False

    def read(self):
        if self.n <= 0:
            return None
        self.n -= 1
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
    rec, cam, det = RecordingBackend(), FakeCamera(20), FakeAirDetector()
    control = AirControl(cfg, Recognizer(), teach="a")
    app = App("air", cfg, rec, cam, det, log=lambda *_: None, control=control)
    assert app.info is not None
    assert app.run() == 0
    assert app.frames == 20 and cam.released and det.closed
    assert ("key_down", "shift") in rec.calls
    assert rec.calls[-1] == ("key_up", "shift")                 # released at shutdown
    assert any(c[0] == "move" for c in rec.calls)               # face moved the mouse
