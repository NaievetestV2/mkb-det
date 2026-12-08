"""Time-based helpers that guard against unintended commands (Midas Touch, Jacob 1991)."""
from __future__ import annotations

from typing import Generic, TypeVar

T = TypeVar("T")


class Hold:
    """Fires exactly once when a condition has stayed true for `seconds`.

    Must become false again before it can fire a second time.
    """

    def __init__(self, seconds: float):
        self.seconds = seconds
        self.start: float | None = None
        self.fired = False

    def reset(self) -> None:
        self.start, self.fired = None, False

    def progress(self, t: float) -> float:
        """0..1 share of the hold time elapsed (for on-screen feedback)."""
        if self.start is None or self.seconds <= 0:
            return 0.0
        return min(1.0, (t - self.start) / self.seconds)

    def update(self, active: bool, t: float) -> bool:
        if not active:
            self.reset()
            return False
        if self.start is None:
            self.start = t
        if not self.fired and t - self.start >= self.seconds:
            self.fired = True
            return True
        return False


class Debouncer(Generic[T]):
    """Accepts a new value only after it is observed `frames` times in a row.

    Stops a single misclassified frame (e.g. a pinch flickering open) from
    being read as a gesture change. frames=1 passes every value straight through.
    """

    def __init__(self, initial: T, frames: int = 2):
        if frames < 1:
            raise ValueError("frames must be >= 1")
        self.frames = frames
        self.value = initial
        self._candidate = initial
        self._count = 0

    def update(self, observed: T) -> T:
        if observed == self.value:
            self._candidate, self._count = observed, 0
            return self.value
        if observed == self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = observed, 1
        if self._count >= self.frames:
            self.value, self._count = observed, 0
        return self.value

    def force(self, value: T) -> None:
        self.value = self._candidate = value
        self._count = 0
