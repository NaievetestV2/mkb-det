"""Turns Commands into real mouse/keyboard actions.

Backends share one small interface so the controllers can be tested, or the
program run with --dry-run, without touching the real cursor.
"""
from __future__ import annotations

import sys
from typing import Callable, Protocol

from .commands import (Click, Command, KeyDown, KeyUp, MouseDown, MouseUp, Move, MoveBy,
                       PadUpdate, Press, Release, Scroll, Tap, ToggleKeyboard, TypeText)
from .config import Config
from .filters import OneEuro
from .keys import KEY_NAMES, MODIFIERS, is_valid_key  # noqa: F401  (re-exported)

SPECIAL_KEYS = ("space", "backspace", "enter")


class Backend(Protocol):
    def move(self, x: int, y: int) -> None: ...
    def click(self, button: str) -> None: ...
    def press(self) -> None: ...
    def release(self) -> None: ...
    def scroll(self, dy: int) -> None: ...
    def type_text(self, text: str) -> None: ...
    def tap(self, key: str) -> None: ...
    def key_down(self, key: str) -> None: ...
    def key_up(self, key: str) -> None: ...
    def move_rel(self, dx: int, dy: int) -> None: ...
    def mouse_down(self, button: str) -> None: ...
    def mouse_up(self, button: str) -> None: ...


class PynputBackend:
    """Real input via pynput: SendInput (Windows), Quartz (macOS), Xlib/XTest (Linux)."""

    def __init__(self) -> None:
        from pynput import keyboard, mouse   # lazy: importing pynput needs a display on Linux
        self._mouse = mouse.Controller()
        self._kb = keyboard.Controller()
        self._buttons = {"left": mouse.Button.left, "right": mouse.Button.right,
                         "middle": mouse.Button.middle}
        self._keys = {name: getattr(keyboard.Key, name) for name in KEY_NAMES
                      if hasattr(keyboard.Key, name)}
        self._x11 = None
        if sys.platform.startswith("linux"):
            try:   # pynput garbles Thai on X11 (see x11_typer.py); use our XTest typer for non-ASCII
                from .x11_typer import X11UnicodeTyper
                self._x11 = X11UnicodeTyper()
            except Exception as exc:     # no XTEST / no spare keycode: fall back to pynput
                print(f"warning: X11 Unicode typer unavailable ({exc}); Thai may type wrongly")

    def move(self, x: int, y: int) -> None:
        self._mouse.position = (x, y)

    def click(self, button: str) -> None:
        self._mouse.click(self._buttons[button])

    def press(self) -> None:
        self._mouse.press(self._buttons["left"])

    def release(self) -> None:
        self._mouse.release(self._buttons["left"])

    def scroll(self, dy: int) -> None:
        self._mouse.scroll(0, dy)

    def move_rel(self, dx: int, dy: int) -> None:
        self._mouse.move(dx, dy)         # relative: SendInput MOUSEEVENTF_MOVE / CGEvent / XTest

    def mouse_down(self, button: str) -> None:
        self._mouse.press(self._buttons[button])

    def mouse_up(self, button: str) -> None:
        self._mouse.release(self._buttons[button])

    def type_text(self, text: str) -> None:
        for ch in text:
            if self._x11 is not None and not (" " <= ch <= "~"):
                self._x11.type_char(ch)
            else:
                self._kb.type(ch)

    def _key(self, key: str):
        if key in self._keys:
            return self._keys[key]
        if len(key) == 1:
            return key                   # pynput presses the key that produces this character
        raise ValueError(f"key not available on this system: {key!r}")

    def tap(self, key: str) -> None:
        self._kb.tap(self._key(key))

    def key_down(self, key: str) -> None:
        self._kb.press(self._key(key))

    def key_up(self, key: str) -> None:
        self._kb.release(self._key(key))


class RecordingBackend:
    """Records every call as a tuple. Used by tests and by --dry-run."""

    def __init__(self, echo: Callable[[str], None] | None = None) -> None:
        self.calls: list[tuple] = []
        self._echo = echo

    def _log(self, *call) -> None:
        self.calls.append(call)
        if self._echo and call[0] not in ("move", "move_rel"):        # moves happen every frame: too noisy to print
            self._echo(" ".join(str(c) for c in call))

    def move(self, x, y): self._log("move", x, y)
    def click(self, button): self._log("click", button)
    def press(self): self._log("press")
    def release(self): self._log("release")
    def scroll(self, dy): self._log("scroll", dy)
    def type_text(self, text): self._log("type", text)
    def tap(self, key): self._log("tap", key)
    def key_down(self, key): self._log("key_down", key)
    def key_up(self, key): self._log("key_up", key)
    def move_rel(self, dx, dy): self._log("move_rel", dx, dy)
    def mouse_down(self, button): self._log("mouse_down", button)
    def mouse_up(self, button): self._log("mouse_up", button)


class Executor:
    """Maps Move(0..1) to screen pixels with clamping and One Euro smoothing; forwards the rest."""

    def __init__(self, backend: Backend, screen: tuple[int, int], cfg: Config,
                 on_toggle_keyboard: Callable[[], None] | None = None, gamepad=None):
        if screen[0] < 1 or screen[1] < 1:
            raise ValueError(f"invalid screen size {screen}")
        self.backend, self.screen = backend, screen
        self.fx = OneEuro(cfg.min_cutoff, cfg.beta, cfg.d_cutoff)
        self.fy = OneEuro(cfg.min_cutoff, cfg.beta, cfg.d_cutoff)
        self.on_toggle_keyboard = on_toggle_keyboard
        self.button_down = False
        self.held_keys: list[str] = []          # in press order, released in reverse
        self.held_buttons: list[str] = []       # mouse buttons held by game mode
        self.gamepad = gamepad                  # gamepad mode output (VGamepadBackend / RecordingGamepad)
        self.pad_active = False

    def to_pixels(self, x: float, y: float) -> tuple[float, float]:
        cx, cy = (min(max(v, 0.0), 1.0) for v in (x, y))
        return cx * (self.screen[0] - 1), cy * (self.screen[1] - 1)

    def execute(self, cmd: Command, t: float) -> None:
        if isinstance(cmd, Move):
            px, py = self.to_pixels(cmd.x, cmd.y)
            self.backend.move(round(self.fx(px, t)), round(self.fy(py, t)))
        elif isinstance(cmd, Click):
            self.backend.click(cmd.button)
        elif isinstance(cmd, Press):
            self.backend.press()
            self.button_down = True
        elif isinstance(cmd, Release):
            self.backend.release()
            self.button_down = False
        elif isinstance(cmd, Scroll):
            self.backend.scroll(cmd.dy)
        elif isinstance(cmd, ToggleKeyboard):
            if self.on_toggle_keyboard:
                self.on_toggle_keyboard()
        elif isinstance(cmd, KeyDown):
            if cmd.key not in self.held_keys:    # never press twice: the OS would need two releases
                self.backend.key_down(cmd.key)
                self.held_keys.append(cmd.key)
        elif isinstance(cmd, KeyUp):
            if cmd.key in self.held_keys:
                self.backend.key_up(cmd.key)
                self.held_keys.remove(cmd.key)
        elif isinstance(cmd, Tap):
            self.backend.tap(cmd.key)
        elif isinstance(cmd, TypeText):
            if cmd.text:
                self.backend.type_text(cmd.text)
        elif isinstance(cmd, MoveBy):
            if cmd.dx or cmd.dy:
                self.backend.move_rel(cmd.dx, cmd.dy)
        elif isinstance(cmd, MouseDown):
            if cmd.button not in self.held_buttons:
                self.backend.mouse_down(cmd.button)
                self.held_buttons.append(cmd.button)
        elif isinstance(cmd, MouseUp):
            if cmd.button in self.held_buttons:
                self.backend.mouse_up(cmd.button)
                self.held_buttons.remove(cmd.button)
        elif isinstance(cmd, PadUpdate):
            if self.gamepad is None:
                raise RuntimeError("PadUpdate without a gamepad backend")
            self.gamepad.update(cmd.state)
            self.pad_active = True
        else:
            raise TypeError(f"unknown command {cmd!r}")

    def execute_all(self, cmds: list[Command], t: float) -> None:
        for cmd in cmds:
            self.execute(cmd, t)

    def safe_stop(self) -> None:
        """Never leave a mouse button, key or gamepad input held (exit, pause, crash)."""
        if self.button_down:
            self.backend.release()
            self.button_down = False
        for key in reversed(self.held_keys):
            try:
                self.backend.key_up(key)
            except Exception:                    # keep releasing the others
                pass
        self.held_keys.clear()
        for button in reversed(self.held_buttons):
            try:
                self.backend.mouse_up(button)
            except Exception:
                pass
        self.held_buttons.clear()
        if self.gamepad is not None and self.pad_active:
            try:
                self.gamepad.reset()             # sticks centred, nothing pressed
            except Exception:
                pass
            self.pad_active = False
        self.fx.reset()
        self.fy.reset()
