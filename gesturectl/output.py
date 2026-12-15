"""Turns Commands into real mouse/keyboard actions.

Backends share one small interface so the controllers can be tested, or the
program run with --dry-run, without touching the real cursor.
"""
from __future__ import annotations

import ctypes
import math
import sys
import threading
import time
from typing import Callable, Protocol

from .commands import (Click, Command, KeyDown, KeyUp, LookVelocity, MouseDown, MouseUp, Move,
                       MoveBy,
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
    """Real input via pynput: SendInput (Windows, buttons), Quartz (macOS),
    Xlib/XTest (Linux).

    NOTE for mouse motion: pynput's ``move()`` is an absolute warp on every
    platform, not a relative event - see Win32RelativeMover/UInputRelativeMover.
    """

    def __init__(self) -> None:
        from pynput import keyboard, mouse   # lazy: importing pynput needs a display on Linux
        self._mouse = mouse.Controller()
        self._kb = keyboard.Controller()
        self._buttons = {"left": mouse.Button.left, "right": mouse.Button.right,
                         "middle": mouse.Button.middle}
        self._keys = {name: getattr(keyboard.Key, name) for name in KEY_NAMES
                      if hasattr(keyboard.Key, name)}
        self._vks: dict[int, object] = {}   # win32 VK-code cache (see _key)
        self._x11 = None
        if sys.platform.startswith("linux"):
            try:   # pynput garbles Thai on X11 (see x11_typer.py); use our XTest typer for non-ASCII
                from .x11_typer import X11UnicodeTyper
                self._x11 = X11UnicodeTyper()
            except Exception as exc:     # no XTEST / no spare keycode: fall back to pynput
                print(f"warning: X11 Unicode typer unavailable ({exc}); Thai may type wrongly")

    def move(self, x: int, y: int) -> None:
        self._mouse.position = (x, y)

    def relative_mover(self) -> Callable[[int, int], None]:
        """move_rel for the MotionPump thread (its own mover: on X11 a pynput
        controller must not be shared between threads).

        pynput's move() is an absolute warp on EVERY platform (position +
        delta, then SetCursorPos/CGEvent/warp), which pointer-locked games do
        not see, so the game look path uses a real relative-motion device
        instead: uinput on Linux (UInputRelativeMover), SendInput
        MOUSEEVENTF_MOVE on Windows (Win32RelativeMover). Falls back to pynput
        elsewhere or when the platform device is unavailable, with a warning
        because the view will not turn under pointer lock.
        """
        if sys.platform.startswith("linux"):
            try:
                return UInputRelativeMover()
            except Exception as exc:
                print(f"warning: uinput look delivery unavailable ({exc}); "
                      "falling back to pynput (turn gain differs under pointer lock)")
        if sys.platform.startswith("win"):
            try:
                return Win32RelativeMover()
            except Exception as exc:
                print(f"warning: SendInput look delivery unavailable ({exc}); "
                      "falling back to pynput (the view will NOT turn under pointer lock)")
        from pynput import mouse
        m = mouse.Controller()
        return m.move

    def click(self, button: str) -> None:
        self._mouse.click(self._buttons[button])

    def press(self) -> None:
        self._mouse.press(self._buttons["left"])

    def release(self) -> None:
        self._mouse.release(self._buttons["left"])

    def scroll(self, dy: int) -> None:
        self._mouse.scroll(0, dy)

    def move_rel(self, dx: int, dy: int) -> None:
        # pynput move(): an ABSOLUTE warp (position + delta, then SetCursorPos
        # / CGEvent / X11 warp). Fine for the unlocked cursor, invisible to
        # pointer-locked games - the game look path goes through
        # relative_mover() (uinput / SendInput) instead; MoveBy only reaches
        # here from tests/tools.
        self._mouse.move(dx, dy)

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
            if sys.platform.startswith("win") and key.isascii() and key.isalnum():
                # Windows: press by VIRTUAL-KEY code, not by character. pynput's
                # char path resolves via VkKeyScan(char); on a Thai layout there
                # is no key producing Latin 'w', so it falls back to a UNICODE
                # SendInput event - WM_CHAR only, never WM_KEYDOWN - and GLFW
                # games see nothing ("status says HELD but nothing inputs",
                # Windows 11 live). VK_W etc. are layout-independent.
                from pynput.keyboard import KeyCode
                vk = ord(key.upper())
                if vk not in self._vks:
                    self._vks[vk] = KeyCode.from_vk(vk)
                return self._vks[vk]
            return key                   # pynput presses the key that produces this character
        raise ValueError(f"key not available on this system: {key!r}")

    def tap(self, key: str) -> None:
        self._kb.tap(self._key(key))

    def key_down(self, key: str) -> None:
        self._kb.press(self._key(key))

    def key_up(self, key: str) -> None:
        self._kb.release(self._key(key))


class UInputRelativeMover:
    """Relative mouse moves through a kernel uinput device (Linux): REL_X/REL_Y
    events reach the X server like a physical mouse, so pointer-locked games
    (Minecraft/GLFW reads raw XI2 motion) see honest 1:1 deltas.

    Measured live (play14, 2026-12-12): pynput's X11 `move()` is an absolute
    MotionNotify warp (query the pointer position, then set it +delta - see
    pynput/mouse/_xorg.py `_position_set`), and under GLFW pointer-lock
    warp-back that multiplies deltas ~3-5x: 120 px commanded turned the view
    ~70-90 deg via one pynput move, ~40-60 deg via 1px steps, but ~15 deg
    (the true 0.15 deg/px at MC sensitivity 0.5) via this device. That
    amplification was the user-visible "turns too far and too fast", for yaw
    and pitch alike (both ride the MotionPump). Only the pump's look path uses
    this mover; other platforms / missing evdev fall back to pynput.
    """

    def __init__(self) -> None:
        from evdev import UInput, ecodes
        caps = {ecodes.EV_REL: [ecodes.REL_X, ecodes.REL_Y],
                ecodes.EV_KEY: [ecodes.BTN_LEFT, ecodes.BTN_RIGHT, ecodes.BTN_MIDDLE]}
        self._ui = UInput(caps, name="mkb-det virtual mouse")
        self._ev_rel, self._rel_x, self._rel_y = ecodes.EV_REL, ecodes.REL_X, ecodes.REL_Y
        time.sleep(0.3)     # let X/libinput enumerate the new device before first moves

    def __call__(self, dx: int, dy: int) -> None:
        if dx:
            self._ui.write(self._ev_rel, self._rel_x, int(dx))
        if dy:
            self._ui.write(self._ev_rel, self._rel_y, int(dy))
        if dx or dy:
            self._ui.syn()

    def close(self) -> None:
        self._ui.close()


# Windows SendInput layout for a relative mouse move. pynput's Controller.move()
# is an absolute warp on EVERY platform (pynput/mouse/_base.py: position =
# position + delta, then _position_set - on Windows GetCursorPos + SetCursorPos):
# under GLFW pointer lock the game reads WM_INPUT raw motion only and
# SetCursorPos raises none, so the view never turns ("game mode doesnt rotate
# on windows 11", live 2026-12-15). This is the Windows half of the same bug
# uinput fixes on X11 (UInputRelativeMover). Explicit 32-bit fields keep the
# struct layout correct on any host (tests build it on Linux); only `windll`
# is Windows-only.
INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001


class _MouseInput(ctypes.Structure):
    _fields_ = (("dx", ctypes.c_int32), ("dy", ctypes.c_int32),
                ("mouseData", ctypes.c_uint32), ("dwFlags", ctypes.c_uint32),
                ("time", ctypes.c_uint32), ("dwExtraInfo", ctypes.c_size_t))


class _InputUnion(ctypes.Union):
    _fields_ = (("mi", _MouseInput),)


class _Input(ctypes.Structure):
    _fields_ = (("type", ctypes.c_uint32), ("u", _InputUnion))


class Win32RelativeMover:
    """Relative mouse moves through SendInput(MOUSEEVENTF_MOVE) (Windows).

    Injected relative motion goes through the input pipeline like a physical
    mouse move, so raw-input consumers (GLFW pointer lock, Minecraft) see honest
    1:1 deltas - unlike pynput's SetCursorPos warp, which they never see. GUI
    cursor mode keeps working too: relative moves move the unlocked cursor
    normally. If SendInput is blocked (the target window runs elevated -
    UIPI), the first failure prints a warning instead of failing silently.
    """

    def __init__(self) -> None:
        self._send = ctypes.windll.user32.SendInput
        self._send.argtypes = (ctypes.c_uint32, ctypes.POINTER(_Input), ctypes.c_int32)
        self._send.restype = ctypes.c_uint32
        self._warned = False

    def __call__(self, dx: int, dy: int) -> None:
        if not (dx or dy):
            return
        inp = _Input(type=INPUT_MOUSE)
        inp.u.mi.dx, inp.u.mi.dy = int(dx), int(dy)
        inp.u.mi.dwFlags = MOUSEEVENTF_MOVE
        if self._send(1, ctypes.byref(inp), ctypes.sizeof(_Input)) != 1 and not self._warned:
            self._warned = True
            print("warning: SendInput mouse move was blocked - is the game running as "
                  "administrator? (UIPI blocks input injection into elevated windows)")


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


class MotionPump:
    """Turns game-mode look commands into small relative mouse moves at a steady
    `rate` per second, between camera frames.

    Two parts: a speed (pixels per second, kept until the next command) and a
    distance, spread evenly over one camera frame interval (measured), so the view
    follows the head smoothly instead of jumping once per frame. Sub-pixel
    remainders are kept. tick(now) does the arithmetic; start() runs it on a
    background thread. If no command arrives for `stale` seconds (camera or
    program stalled) the speed drops to zero by itself.
    """

    def __init__(self, move_rel: Callable[[int, int], None], rate: float = 120.0,
                 stale: float = 0.3, clock: Callable[[], float] = time.monotonic):
        self.move_rel, self.rate, self.stale, self.clock = move_rel, rate, stale, clock
        self._lock = threading.Lock()
        self.vx = self.vy = 0.0
        self.set_at: float | None = None
        self.period = 1 / 30                    # time between camera frames (smoothed)
        self.last: float | None = None
        self.acc = [0.0, 0.0]
        self.pending = [0.0, 0.0]               # distance still to cover
        self.spread = [0.0, 0.0]                # ... at this many pixels per second
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def set(self, vx: float, vy: float, dx: float = 0.0, dy: float = 0.0) -> None:
        with self._lock:
            now = self.clock()
            if self.set_at is not None:
                gap = min(max(now - self.set_at, 1 / 120), 0.1)
                self.period = 0.7 * self.period + 0.3 * gap
            self.vx, self.vy, self.set_at = vx, vy, now
            self.pending[0] += dx
            self.pending[1] += dy
            self.spread = [abs(self.pending[0]) / self.period, abs(self.pending[1]) / self.period]

    def halt(self) -> None:
        """Stop at once: no speed, nothing pending."""
        with self._lock:
            self.vx = self.vy = 0.0
            self.acc, self.pending, self.spread = [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]

    def tick(self, now: float | None = None) -> tuple[int, int]:
        now = self.clock() if now is None else now
        with self._lock:
            dt = 0.0 if self.last is None else min(max(now - self.last, 0.0), 0.05)
            self.last = now
            if self.set_at is not None and now - self.set_at > self.stale:
                self.vx = self.vy = 0.0
            for i, v in enumerate((self.vx, self.vy)):
                step = math.copysign(min(abs(self.pending[i]), self.spread[i] * dt),
                                     self.pending[i])
                self.pending[i] -= step
                self.acc[i] += v * dt + step
            dx, dy = int(self.acc[0]), int(self.acc[1])     # toward zero, keep the rest
            self.acc[0] -= dx
            self.acc[1] -= dy
        if dx or dy:
            self.move_rel(dx, dy)
        return dx, dy

    def _run(self) -> None:
        period = 1.0 / self.rate
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:                     # never let the thread die silently mid-game
                pass
            self._stop.wait(period)

    def start(self) -> None:
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="gesturectl-look",
                                            daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self.halt()
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=1)
            self._thread = None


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
        self.pump: MotionPump | None = None     # game mode look; created on first LookVelocity
        self.pump_thread = True                 # False in tests: call self.pump.tick() by hand

    def _pump(self) -> MotionPump:
        if self.pump is None:
            mover = getattr(self.backend, "relative_mover", None)
            self.pump = MotionPump(mover() if mover and self.pump_thread else self.backend.move_rel)
            if self.pump_thread:
                self.pump.start()
        return self.pump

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
        elif isinstance(cmd, LookVelocity):
            self._pump().set(cmd.vx, cmd.vy, cmd.dx, cmd.dy)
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
            self.gamepad.update(cmd.state, player=cmd.player)
            self.pad_active = True
        else:
            raise TypeError(f"unknown command {cmd!r}")

    def execute_all(self, cmds: list[Command], t: float) -> None:
        for cmd in cmds:
            try:
                self.execute(cmd, t)
            except Exception as exc:    # one bad command must not kill the rest of the frame
                print(f"warning: dropping command {cmd!r} after error: {exc}", file=sys.stderr)

    def safe_stop(self) -> None:
        """Never leave a mouse button, key or gamepad input held (exit, pause, crash)."""
        if self.pump is not None:
            self.pump.halt()                      # stop turning at once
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
