"""Global hotkeys (work while the game window has focus): F8 pause/resume, F9 recentre.

In game modes the keyboard focus is in the game, so the preview window's Esc/P/C
keys cannot be reached. pynput's listener sees keys system-wide (Windows hook,
macOS event tap - needs the Input Monitoring permission -, X11 record extension;
not on Wayland).

The listener runs in a separate *process*. In a thread it shares the garbage
collector with Tk, and when a collection there frees a Tk object the process
aborts ("Fatal Python error: Aborted", found by test_gui.py). Events come back
through a pipe and are handled on the Tk thread (drain()).
"""
from __future__ import annotations

import multiprocessing as mp

ACTIONS = {"f8": "pause", "f9": "recalibrate"}


def event_for(key) -> str | None:
    return ACTIONS.get(getattr(key, "name", None))


def _listen(events) -> None:                      # runs in the child process
    from pynput import keyboard

    def on_press(key):
        event = event_for(key)
        if event:
            events.put(event)

    with keyboard.Listener(on_press=on_press) as listener:
        listener.join()


class GlobalHotkeys:
    def __init__(self) -> None:
        self._ctx = mp.get_context("spawn")       # same behaviour on Windows, macOS, Linux
        self.events = self._ctx.SimpleQueue()
        self._proc = None

    def on_press(self, key) -> None:
        """Same mapping as the child process (kept here for tests)."""
        event = event_for(key)
        if event:
            self.events.put(event)

    def start(self) -> bool:
        try:
            self._proc = self._ctx.Process(target=_listen, args=(self.events,), daemon=True,
                                           name="gesturectl-hotkeys")
            self._proc.start()
            return True
        except Exception:                         # keys in the preview window still work
            self._proc = None
            return False

    def drain(self) -> list[str]:
        out = []
        while not self.events.empty():
            out.append(self.events.get())
        return out

    def stop(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            self._proc.join(timeout=2)
            self._proc = None
