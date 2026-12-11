"""Commands produced by the gesture controllers and consumed by output.Executor."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Union


@dataclass(frozen=True)
class Move:
    """Cursor target as a fraction of the screen; values outside 0..1 are clamped later."""
    x: float
    y: float


@dataclass(frozen=True)
class Click:
    button: Literal["left", "right"]


@dataclass(frozen=True)
class Press:
    """Hold the left button down (start of drag)."""


@dataclass(frozen=True)
class Release:
    """Release the left button (end of drag)."""


@dataclass(frozen=True)
class Scroll:
    dy: int  # +1 = up, -1 = down


@dataclass(frozen=True)
class ToggleKeyboard:
    pass


# --- air mode: keys that can be held, and typed text ---------------------------
@dataclass(frozen=True)
class KeyDown:
    """Hold a key (name from output.KEY_NAMES, or one printable character)."""
    key: str


@dataclass(frozen=True)
class KeyUp:
    key: str


@dataclass(frozen=True)
class Tap:
    """Press and release a key (used for shortcuts such as Ctrl + a written 'c')."""
    key: str


@dataclass(frozen=True)
class TypeText:
    """Type characters (any language) regardless of the keyboard layout."""
    text: str


# --- game modes ----------------------------------------------------------------
@dataclass(frozen=True)
class MoveBy:
    """Relative mouse motion in pixels (what games with pointer lock read as "look")."""
    dx: int
    dy: int


@dataclass(frozen=True)
class LookVelocity:
    """Continuous relative mouse motion (game mode "look"): a speed in pixels per
    second, plus a distance (dx, dy) to cover by the next camera frame.

    Games read mouse motion every rendered frame (60+ per second); the camera gives
    15-30 frames per second. Sending one jump per camera frame makes the view move
    in steps, so the Executor turns this speed into small moves at a high, steady
    rate (output.MotionPump) until the next camera frame changes it.
    """
    vx: float
    vy: float
    dx: float = 0.0     # plus this many pixels, spread evenly until the next camera frame
    dy: float = 0.0


@dataclass(frozen=True)
class MouseDown:
    button: Literal["left", "right", "middle"]


@dataclass(frozen=True)
class MouseUp:
    button: Literal["left", "right", "middle"]


@dataclass(frozen=True)
class PadUpdate:
    """Full virtual-gamepad state for this frame (see gamepad.PadState)."""
    state: object
    player: int = 0            # which person's pad (multi-person gamepad mode)


Command = Union[Move, Click, Press, Release, Scroll, ToggleKeyboard, KeyDown, KeyUp, Tap,
                TypeText, MoveBy, LookVelocity, MouseDown, MouseUp, PadUpdate]
