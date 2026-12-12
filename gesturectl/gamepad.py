"""Virtual gamepad output for gamepad mode.

VGamepadBackend drives a virtual Xbox 360 controller through the optional
`vgamepad` package (Windows: ViGEmBus driver, installed by `pip install vgamepad`;
Linux: uinput, experimental upstream, needs write access to /dev/uinput).
macOS has no supported virtual-gamepad driver here.

Sticks are -1..1 with y DOWN positive (image convention); the backend flips y
because XInput/vgamepad use y up.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field, replace
from typing import Callable

from .game_keymap import PAD_BUTTONS

_VG_BUTTON = {
    "a": "XUSB_GAMEPAD_A", "b": "XUSB_GAMEPAD_B", "x": "XUSB_GAMEPAD_X", "y": "XUSB_GAMEPAD_Y",
    "lb": "XUSB_GAMEPAD_LEFT_SHOULDER", "rb": "XUSB_GAMEPAD_RIGHT_SHOULDER",
    "ls": "XUSB_GAMEPAD_LEFT_THUMB", "rs": "XUSB_GAMEPAD_RIGHT_THUMB",
    "back": "XUSB_GAMEPAD_BACK", "start": "XUSB_GAMEPAD_START", "guide": "XUSB_GAMEPAD_GUIDE",
    "up": "XUSB_GAMEPAD_DPAD_UP", "down": "XUSB_GAMEPAD_DPAD_DOWN",
    "left": "XUSB_GAMEPAD_DPAD_LEFT", "right": "XUSB_GAMEPAD_DPAD_RIGHT",
}
TRIGGERS = ("lt", "rt")
assert set(_VG_BUTTON) | set(TRIGGERS) == set(PAD_BUTTONS)


def _clamp(v: float) -> float:
    return max(-1.0, min(1.0, v))


@dataclass(frozen=True)
class PadState:
    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    buttons: frozenset = field(default_factory=frozenset)   # names from PAD_BUTTONS (lt/rt = triggers)
    lt: float = 0.0          # analogue triggers 0..1 ("lt"/"rt" in buttons = fully pressed)
    rt: float = 0.0

    def clamped(self) -> "PadState":
        return replace(self, lx=_clamp(self.lx), ly=_clamp(self.ly),
                       rx=_clamp(self.rx), ry=_clamp(self.ry),
                       lt=1.0 if "lt" in self.buttons else max(0.0, min(1.0, self.lt)),
                       rt=1.0 if "rt" in self.buttons else max(0.0, min(1.0, self.rt)))


NEUTRAL = PadState()


class GamepadUnavailable(RuntimeError):
    pass


def _pad_writes(s: "PadState") -> list[tuple[int, int, int]]:
    """PadState -> evdev (type, code, value) writes for _Evdev360Pad: axes
    scaled to ±32767 (Y down-positive, like PadState.ly), triggers 0..255,
    D-pad as hat axes, buttons as key codes. Pure function (unit-tested)."""
    from evdev import ecodes
    s = s.clamped()
    buttons = {"a": ecodes.BTN_A, "b": ecodes.BTN_B, "x": ecodes.BTN_X, "y": ecodes.BTN_Y,
               "lb": ecodes.BTN_TL, "rb": ecodes.BTN_TR, "back": ecodes.BTN_SELECT,
               "start": ecodes.BTN_START, "guide": ecodes.BTN_MODE,
               "ls": ecodes.BTN_THUMBL, "rs": ecodes.BTN_THUMBR}
    writes = [
        (ecodes.EV_ABS, ecodes.ABS_X, round(s.lx * 32767)),
        (ecodes.EV_ABS, ecodes.ABS_Y, round(s.ly * 32767)),
        (ecodes.EV_ABS, ecodes.ABS_RX, round(s.rx * 32767)),
        (ecodes.EV_ABS, ecodes.ABS_RY, round(s.ry * 32767)),
        (ecodes.EV_ABS, ecodes.ABS_Z, round(s.lt * 255)),
        (ecodes.EV_ABS, ecodes.ABS_RZ, round(s.rt * 255)),
        (ecodes.EV_ABS, ecodes.ABS_HAT0X, ("right" in s.buttons) - ("left" in s.buttons)),
        (ecodes.EV_ABS, ecodes.ABS_HAT0Y, ("down" in s.buttons) - ("up" in s.buttons)),
    ]
    writes += [(ecodes.EV_KEY, code, 1 if name in s.buttons else 0)
               for name, code in buttons.items()]
    return writes


class _Evdev360Pad:
    """Xbox-360-style pad on a kernel uinput device via evdev (Linux).

    vgamepad 0.2.0's Linux backend, measured on this box, builds its uinput
    objects but no kernel device ever appears (evdev enumeration before/
    after is identical), while this class's device appears at once - so
    Linux does not depend on it. Windows keeps real vgamepad/ViGEm.
    VID/PID 045e:028e (Xbox 360) so SDL/xpad recognise the layout.
    """

    def __init__(self) -> None:
        try:
            from evdev import AbsInfo, UInput, ecodes
        except ImportError:      # evdev 1.x: AbsInfo lived in ecodes
            from evdev import UInput, ecodes
            AbsInfo = ecodes.AbsInfo
        axes = AbsInfo(value=0, min=-32768, max=32767, fuzz=16, flat=128, resolution=0)
        trig = AbsInfo(value=0, min=0, max=255, fuzz=0, flat=0, resolution=0)
        hat = AbsInfo(value=0, min=-1, max=1, fuzz=0, flat=0, resolution=0)
        events = {
            ecodes.EV_ABS: [
                (ecodes.ABS_X, axes), (ecodes.ABS_Y, axes),
                (ecodes.ABS_RX, axes), (ecodes.ABS_RY, axes),
                (ecodes.ABS_Z, trig), (ecodes.ABS_RZ, trig),
                (ecodes.ABS_HAT0X, hat), (ecodes.ABS_HAT0Y, hat),
            ],
            ecodes.EV_KEY: [
                ecodes.BTN_A, ecodes.BTN_B, ecodes.BTN_X, ecodes.BTN_Y,
                ecodes.BTN_TL, ecodes.BTN_TR, ecodes.BTN_TL2, ecodes.BTN_TR2,
                ecodes.BTN_SELECT, ecodes.BTN_START, ecodes.BTN_MODE,
                ecodes.BTN_THUMBL, ecodes.BTN_THUMBR,
            ],
        }
        self._ui = UInput(events, name="mkb-det Gamepad", vendor=0x045E, product=0x028E,
                          version=0x0114, bustype=ecodes.BUS_USB)
        time.sleep(0.3)     # let the desktop enumerate the new device

    def set_state(self, s: PadState) -> None:
        for kind, code, value in _pad_writes(s):
            self._ui.write(kind, code, value)
        self._ui.syn()

    def reset(self) -> None:
        self.set_state(NEUTRAL)

    def close(self) -> None:
        self._ui.close()


class VGamepadBackend:
    """One virtual pad per player (created lazily; player 0 eagerly, for `_pad`).

    Windows: vgamepad/ViGEm. Linux: _Evdev360Pad (evdev uinput - see its
    docstring for why). macOS: unsupported (no backend).
    """

    def __init__(self) -> None:
        self._pads: dict[int, object] = {}
        self._pressed: dict[int, set[str]] = {}
        if sys.platform.startswith("linux"):
            self._vg = None
            try:
                import evdev  # noqa: F401
            except Exception as exc:
                raise GamepadUnavailable(
                    "virtual gamepad not available: install evdev (pip install evdev)\n"
                    f"details: {exc}") from exc
        else:
            try:
                import vgamepad as vg
            except Exception as exc:       # ImportError, or the ViGEm driver is missing
                raise GamepadUnavailable(
                    "virtual gamepad not available: install it with  pip install vgamepad\n"
                    "(Windows installs the ViGEmBus driver; Linux uses the built-in "
                    "evdev uinput pad; macOS is not supported)\n"
                    f"details: {exc}") from exc
            self._vg = vg
        self._pad = self._pad_for(0)

    def _pad_for(self, player: int):
        pad = self._pads.get(player)
        if pad is None:
            try:
                pad = _Evdev360Pad() if self._vg is None else self._vg.VX360Gamepad()
            except Exception as exc:
                raise GamepadUnavailable(f"could not create the virtual gamepad: {exc}") from exc
            self._pads[player] = pad
            self._pressed[player] = set()
        return pad

    def update(self, s: PadState, player: int = 0) -> None:
        s = s.clamped()
        p = self._pad_for(player)
        if isinstance(p, _Evdev360Pad):
            p.set_state(s)
            return
        pressed = self._pressed[player]
        p.left_joystick_float(x_value_float=s.lx, y_value_float=-s.ly)
        p.right_joystick_float(x_value_float=s.rx, y_value_float=-s.ry)
        p.left_trigger_float(value_float=s.lt)
        p.right_trigger_float(value_float=s.rt)
        want = {b for b in s.buttons if b in _VG_BUTTON}
        for b in want - pressed:
            p.press_button(button=getattr(self._vg.XUSB_BUTTON, _VG_BUTTON[b]))
        for b in pressed - want:
            p.release_button(button=getattr(self._vg.XUSB_BUTTON, _VG_BUTTON[b]))
        self._pressed[player] = want
        p.update()

    def reset(self) -> None:
        for player, pad in self._pads.items():
            pad.reset()
            if not isinstance(pad, _Evdev360Pad):
                pad.update()
            self._pressed[player] = set()


class RecordingGamepad:
    """Keeps every state (tests, --dry-run). Echoes only when buttons change.

    `states` holds player 0's stream (back-compat); `states_by_player` holds everyone's."""

    def __init__(self, echo: Callable[[str], None] | None = None) -> None:
        self.states: list[PadState] = []
        self.states_by_player: dict[int, list[PadState]] = {}
        self._echo = echo

    def update(self, s: PadState, player: int = 0) -> None:
        s = s.clamped()
        self.states_by_player.setdefault(player, []).append(s)
        if player == 0:
            if self._echo and (not self.states or self.states[-1].buttons != s.buttons):
                self._echo("pad buttons: " + (" ".join(sorted(s.buttons)) or "-"))
            self.states.append(s)

    def reset(self) -> None:
        self.states.append(NEUTRAL)
        for lst in self.states_by_player.values():
            lst.append(NEUTRAL)
        if self._echo:
            self._echo("pad reset")
