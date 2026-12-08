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


Command = Union[Move, Click, Press, Release, Scroll, ToggleKeyboard]
