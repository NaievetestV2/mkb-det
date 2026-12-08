"""One Euro filter (Casiez, Roussel & Vogel, CHI 2012).

Low-pass filter whose cutoff rises with speed: heavy smoothing when the
cursor moves slowly (less jitter), light smoothing when it moves fast (less lag).
"""
from __future__ import annotations

import math


class OneEuro:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.01, d_cutoff: float = 1.0):
        if min_cutoff <= 0 or d_cutoff <= 0 or beta < 0:
            raise ValueError("min_cutoff and d_cutoff must be > 0, beta >= 0")
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self.x: float | None = None
        self.t: float | None = None
        self.dx = 0.0

    @staticmethod
    def alpha(cutoff: float, dt: float) -> float:
        r = 2 * math.pi * cutoff * dt
        return r / (r + 1)

    def __call__(self, x: float, t: float) -> float:
        if self.x is None or self.t is None:
            self.x, self.t = x, t
            return x
        dt = t - self.t
        if dt <= 0:                     # repeated / out-of-order timestamp: keep last output
            return self.x
        a_d = self.alpha(self.d_cutoff, dt)
        self.dx = a_d * (x - self.x) / dt + (1 - a_d) * self.dx
        a = self.alpha(self.min_cutoff + self.beta * abs(self.dx), dt)
        self.x, self.t = a * x + (1 - a) * self.x, t
        return self.x
