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
    kb.buttons["ภ"].invoke()            # shifted key in that position is ๓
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


def test_pynput_types_thai_and_english_into_focused_entry(root, pynput_backend):
    import tkinter as tk
    entry = tk.Entry(root, font=("TkDefaultFont", 14))
    entry.pack()
    pump(root, 0.3)
    entry.focus_force()
    pump(root, 0.3)
    pynput_backend.type_text("hi สวัสดี")
    pynput_backend.tap("backspace")
    pump(root, 0.8)
    assert entry.get() == "hi สวัสด"


def test_virtual_keyboard_click_does_not_steal_focus(root, pynput_backend):
    """Real click (pynput) on a virtual-keyboard key while a text box has focus:
    the character must land in the text box (report 2.7 / 3.7 item 5)."""
    import tkinter as tk
    from gesturectl.virtual_keyboard import VirtualKeyboard
    entry = tk.Entry(root)
    entry.pack()
    kb = VirtualKeyboard(root, pynput_backend)
    kb.toggle()
    kb.geometry("+0+200")
    pump(root, 0.5)
    entry.focus_force()
    pump(root, 0.3)
    b = kb.buttons["ก"]
    x, y = b.winfo_rootx() + b.winfo_width() // 2, b.winfo_rooty() + b.winfo_height() // 2
    pynput_backend.move(x, y)
    pump(root, 0.1)
    pynput_backend.click("left")
    pump(root, 0.8)
    assert entry.get() == "ก"
    assert root.focus_get() == entry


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
