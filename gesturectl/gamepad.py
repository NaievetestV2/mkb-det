"""Virtual gamepad output for gamepad mode.

VGamepadBackend drives a virtual Xbox 360 controller through the optional
`vgamepad` package (Windows: ViGEmBus driver, installed by `pip install vgamepad`;
Linux: uinput, experimental upstream, needs write access to /dev/uinput).
macOS has no supported virtual-gamepad driver here.

Sticks are -1..1 with y DOWN positive (image convention); the backend flips y
because XInput/vgamepad use y up.
"""
from __future__ import annotations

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


class VGamepadBackend:
    """One VX360Gamepad per player (created lazily; player 0 eagerly, for `_pad`)."""

    def __init__(self) -> None:
        try:
            import vgamepad as vg
        except Exception as exc:       # ImportError, or the driver/uinput is missing
            raise GamepadUnavailable(
                "virtual gamepad not available: install it with  pip install vgamepad\n"
                "(Windows installs the ViGEmBus driver; Linux needs write access to /dev/uinput;"
                " macOS is not supported)\n"
                f"details: {exc}") from exc
        self._vg = vg
        self._pads: dict[int, object] = {}
        self._pressed: dict[int, set[str]] = {}
        self._pad = self._pad_for(0)

    def _pad_for(self, player: int):
        pad = self._pads.get(player)
        if pad is None:
            try:
                pad = self._vg.VX360Gamepad()
            except Exception as exc:
                raise GamepadUnavailable(f"could not create the virtual gamepad: {exc}") from exc
            self._pads[player] = pad
            self._pressed[player] = set()
        return pad

    def update(self, s: PadState, player: int = 0) -> None:
        s = s.clamped()
        p = self._pad_for(player)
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
