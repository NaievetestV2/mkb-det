"""Hand mode: 21 MediaPipe hand landmarks -> mouse commands (report table 6).

| gesture                          | command                     |
|----------------------------------|-----------------------------|
| index finger up                  | move cursor (index MCP, #5) |
| thumb-index pinch, release <0.6s | left click                  |
| thumb-index pinch held >=0.6s    | drag (press ... release)    |
| thumb-middle pinch               | right click                 |
| index + middle up, move up/down  | scroll                      |
| fist held 1.0s                   | toggle virtual keyboard     |
| anything else (open hand)        | rest                        |

Differences from the report's prototype (see PROJECT_ANALYSIS.md section 7):
* the hand leaving the frame during a pinch cancels the click (C3);
* a gesture must be stable for `stable_frames` frames (C5);
* pinch_style "natural" (default, after user testing, C17): a pinch counts with
  ring/pinky curled, as long as the pinching finger is not curled into the palm
  (which is what separates it from a fist); "strict" keeps the report's rule;
* hysteresis: a held pinch ends only when the ratio rises above `pinch_release`.
"""
from __future__ import annotations

from typing import Sequence

from .commands import Click, Command, Move, Press, Release, Scroll, ToggleKeyboard
from .config import Config
from .geometry import (HAND_POINTS, INDEX_MCP, INDEX_TIP, MIDDLE_TIP, PINKY_MCP, THUMB_TIP,
                       WRIST, Point, dist, ratio)

MIDDLE_MCP = 9
from .timing import Debouncer, Hold

POINT, TWO, FIST = "POINT", "TWO", "FIST"
PINCH_INDEX, PINCH_MIDDLE, REST = "PINCH_INDEX", "PINCH_MIDDLE", "REST"
GESTURES = (POINT, TWO, FIST, PINCH_INDEX, PINCH_MIDDLE, REST)

# (tip, pip) for index, middle, ring, pinky
_FINGERS = ((8, 6), (12, 10), (16, 14), (20, 18))


def fingers_up(p: Sequence[Point]) -> tuple[bool, bool, bool, bool]:
    """A finger is extended when its tip is farther from the wrist than its PIP joint."""
    return tuple(dist(p[tip], p[WRIST]) > dist(p[pip], p[WRIST]) for tip, pip in _FINGERS)  # type: ignore[return-value]


def pinch_ratios(p: Sequence[Point]) -> tuple[float, float]:
    """(thumb-index, thumb-middle) distance divided by palm width d(P5, P17)."""
    palm = dist(p[INDEX_MCP], p[PINKY_MCP])
    return (ratio(dist(p[THUMB_TIP], p[INDEX_TIP]), palm),
            ratio(dist(p[THUMB_TIP], p[MIDDLE_TIP]), palm))


def finger_openness(p: Sequence[Point]) -> tuple[float, float]:
    """(index, middle) tip-to-own-knuckle distance / palm width.

    Curled into the palm (fist) ~0.2-0.4; bent forward to meet the thumb or straight ~0.6-1.2.
    """
    palm = dist(p[INDEX_MCP], p[PINKY_MCP])
    return (ratio(dist(p[INDEX_TIP], p[INDEX_MCP]), palm),
            ratio(dist(p[MIDDLE_TIP], p[MIDDLE_MCP]), palm))


def classify_hand(p: Sequence[Point], cfg: Config, held: str | None = None) -> str:
    """Name the hand shape. `held` is the gesture currently held: a pinch that is
    already held uses the looser `pinch_release` threshold (hysteresis)."""
    if len(p) < HAND_POINTS:
        raise ValueError(f"expected {HAND_POINTS} hand landmarks, got {len(p)}")
    up = fingers_up(p)
    r_index, r_middle = pinch_ratios(p)
    t_index = cfg.pinch_release if held == PINCH_INDEX else cfg.pinch
    t_middle = cfg.pinch_release if held == PINCH_MIDDLE else cfg.pinch
    if cfg.pinch_style == "strict":
        if up[2] and up[3]:                   # report table 6: ring + pinky extended
            if r_index < t_index:
                return PINCH_INDEX
            if r_middle < t_middle:
                return PINCH_MIDDLE
    else:
        o_index, o_middle = finger_openness(p)
        if r_index < t_index and o_index > cfg.pinch_open:
            return PINCH_INDEX
        if r_middle < t_middle and o_middle > cfg.pinch_open and r_index >= cfg.pinch:
            return PINCH_MIDDLE
    return {(True, False, False, False): POINT,
            (True, True, False, False): TWO,
            (False, False, False, False): FIST}.get(up, REST)


class HandControl:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.toggle = Hold(cfg.hold_toggle)
        self.debounce: Debouncer[str] = Debouncer(REST, cfg.stable_frames)
        self.prev = REST
        self.since = 0.0
        self.drag = False
        self.scroll_y: float | None = None
        self.raw: str | None = None   # last per-frame classification (None = no hand)

    @property
    def gesture(self) -> str:
        return self.prev

    def _cursor(self, p: Sequence[Point], size: tuple[int, int]) -> Move:
        m = self.cfg.active_margin
        x = 1 - p[INDEX_MCP][0] / size[0]          # mirror x, like looking in a mirror
        y = p[INDEX_MCP][1] / size[1]
        return Move((x - m) / (1 - 2 * m), (y - m) / (1 - 2 * m))

    def _hand_lost(self) -> list[Command]:
        out: list[Command] = [Release()] if self.drag else []
        self.drag = False
        self.prev, self.scroll_y = REST, None
        self.debounce.force(REST)
        self.toggle.reset()
        return out

    def update(self, p: Sequence[Point] | None, size: tuple[int, int], t: float) -> list[Command]:
        if not p:
            self.raw = None
            return self._hand_lost()
        self.raw = classify_hand(p, self.cfg, held=self.prev)
        g = self.debounce.update(self.raw)
        out: list[Command] = []
        if g != self.prev:
            if self.prev == PINCH_INDEX:            # fingers opened
                out.append(Release() if self.drag else Click("left"))
                self.drag = False
            if g == PINCH_MIDDLE:
                out.append(Click("right"))
            self.prev, self.since, self.scroll_y = g, t, None
        if g == PINCH_INDEX and not self.drag and t - self.since >= self.cfg.hold_drag:
            self.drag = True
            out.append(Press())
        if g == POINT or self.drag:
            out.append(self._cursor(p, size))
        if g == TWO:
            y = p[INDEX_TIP][1] / size[1]
            if self.scroll_y is None:
                self.scroll_y = y
            elif abs(y - self.scroll_y) > self.cfg.scroll_step:
                out.append(Scroll(1 if y < self.scroll_y else -1))
                self.scroll_y = y
        if self.toggle.update(g == FIST, t):
            out.append(ToggleKeyboard())
        return out

    def finish(self) -> list[Command]:
        """Commands needed to leave the OS in a clean state (called on exit/pause)."""
        return self._hand_lost()
