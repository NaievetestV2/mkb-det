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


Command = Union[Move, Click, Press, Release, Scroll, ToggleKeyboard, KeyDown, KeyUp, Tap, TypeText]
