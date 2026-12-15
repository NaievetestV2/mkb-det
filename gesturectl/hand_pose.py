"""Five-finger hand pose for air mode: which fingers are extended.

Index..pinky use the same rule as hand mode (tip farther from the wrist than
the PIP joint). The thumb is "out" when its tip is far from the middle finger's
knuckle (P9) relative to palm width: on the MediaPipe sample photos a tucked
thumb measured 0.16-0.24 (fist, pointing, victory) and a raised thumb 1.46,
so the default threshold 0.6 sits well between them.
"""
from __future__ import annotations

from typing import Sequence

from .air_keymap import pose_name
from .geometry import HAND_POINTS, INDEX_MCP, PINKY_MCP, THUMB_TIP, Point, dist, ratio
from .hand_control import fingers_up

MIDDLE_MCP = 9

_RELAXED_REACH = 0.88        # ring/pinky in 2D count as extended at 88% of their PIP
                             # reach (vs 100% for index/middle): isolated ring/pinky
                             # extension rarely reaches full straightness (shared
                             # extensors - play15 live request to detect them easier)


def thumb_ratio(p: Sequence[Point]) -> float:
    return ratio(dist(p[THUMB_TIP], p[MIDDLE_MCP]), dist(p[INDEX_MCP], p[PINKY_MCP]))


def extended(p: Sequence[Point], thumb_out: float) -> tuple[bool, bool, bool, bool, bool]:
    if len(p) < HAND_POINTS:
        raise ValueError(f"expected {HAND_POINTS} hand landmarks, got {len(p)}")
    up = list(fingers_up(p))
    for i, (tip, pip) in enumerate(((8, 6), (12, 10), (16, 14), (20, 18))):
        if i >= 2 and not up[i]:      # ring/pinky: relaxed reach (see _RELAXED_REACH)
            up[i] = dist(p[tip], p[0]) > _RELAXED_REACH * dist(p[pip], p[0])
    return (thumb_ratio(p) > thumb_out, *up)  # type: ignore[return-value]


def classify_pose(p: Sequence[Point], thumb_out: float) -> str:
    return pose_name(extended(p, thumb_out))


# --- 3D pose tracking (air / game / gamepad modes) ------------------------------------------
# The 2D rule above breaks when the hand is turned, seen from below (camera under the screen)
# or far away. MediaPipe also gives "world" landmarks: metric 3D points of the hand. Bending
# angles between finger bones in 3D do not depend on where the camera is. Measured on the
# MediaPipe sample photos: straight fingers bend 41-52 degrees in total (wrist->MCP->PIP->DIP
# ->tip), curled ones 178-259; thumb tip to middle knuckle / palm width: tucked 0.57-0.77,
# raised 1.2.
import math as _math
from collections import Counter as _Counter, deque as _deque

FINGER_CHAINS = {"index": (0, 5, 6, 7, 8), "middle": (0, 9, 10, 11, 12),
                 "ring": (0, 13, 14, 15, 16), "pinky": (0, 17, 18, 19, 20)}
CURL_STRAIGHT, CURL_BENT = 90.0, 122.0      # hysteresis: extended below 90, curled above 122
CURL_RELAXED = {"ring": (120.0, 145.0), "pinky": (120.0, 145.0)}
# Ring/pinky often cannot straighten further in isolation (shared extensors):
# their enter/exit bands are relaxed so "pull the ring out alone" registers
# (play15 live). A real fist curls them 180+ degrees - still folded here.
# The index/middle bands were loosened from 95/130 (user: "clicking is too
# hard"): replaying live_play14-19 through PoseTracker, a natural ~105-140
# degree curl (18% of index frames on those takes) now counts curled sooner
# and stays curled through wobble, without the fist stealing "open" frames.
THUMB_IN, THUMB_OUT = 0.85, 1.0             # hysteresis on the 3D thumb ratio
PINCH_ON, PINCH_OFF = 0.42, 0.57            # thumb tip - index tip / palm width: "pinch" pose
# Was 0.35/0.50: a natural pinch holds the tips ~0.4 palm widths apart, so the
# old band needed a fingertip-touching pinch to latch at all. On
# live_play14-19 this takes pinched frames 4.7% -> 6.8% and pinch episodes
# 43 -> 74, at a small fist-frame cost (see the fist note above).
PINCH_MAX_INDEX_CURL = 175.0


def _sub(a, b):
    return [a[i] - b[i] for i in range(len(a))]


def _angle(u, v) -> float:
    nu = _math.sqrt(sum(x * x for x in u))
    nv = _math.sqrt(sum(x * x for x in v))
    if nu == 0 or nv == 0:
        return 0.0
    c = sum(a * b for a, b in zip(u, v)) / (nu * nv)
    return _math.degrees(_math.acos(max(-1.0, min(1.0, c))))


def finger_curl(w, chain) -> float:
    """Sum of bending angles along a finger (degrees): ~45 straight, ~180-260 curled."""
    pts = [w[i] for i in chain]
    return sum(_angle(_sub(pts[i], pts[i - 1]), _sub(pts[i + 1], pts[i]))
               for i in range(1, len(pts) - 1))


def thumb_ratio_3d(w) -> float:
    palm = _math.dist(w[5], w[17])
    return _math.dist(w[4], w[9]) / palm if palm > 0 else 0.0


class PoseTracker:
    """One hand: landmarks -> a steady pose name.

    * 3D finger angles when world landmarks are given, the 2D rule otherwise;
    * per-finger hysteresis, so a finger near the threshold does not flicker;
    * majority vote over the last `window` frames: a pose must win `need` of them.
    """

    def __init__(self, thumb_out_2d: float = 0.6, window: int = 5, need: int = 3):
        self.thumb_out_2d = thumb_out_2d
        self.state = [False] * 5                    # thumb, index, middle, ring, pinky
        self.votes: _deque = _deque(maxlen=window)
        self.need = need
        self.pose: str | None = None
        self.curls: dict[str, float] = {}
        self.pinched = False

    def reset(self) -> None:
        self.votes.clear()
        self.pose = None
        self.curls = {}
        self.pinched = False

    def raw(self, p, w=None) -> str:
        if w is not None and len(w) >= 21:
            self.curls = {f: finger_curl(w, c) for f, c in FINGER_CHAINS.items()}
            for i, f in enumerate(("index", "middle", "ring", "pinky"), start=1):
                c = self.curls[f]
                straight, bent = CURL_RELAXED.get(f, (CURL_STRAIGHT, CURL_BENT))
                self.state[i] = c < straight if not self.state[i] else c < bent
            t = thumb_ratio_3d(w)
            self.curls["thumb_ratio"] = t
            self.state[0] = t > THUMB_OUT if not self.state[0] else t > THUMB_IN
        else:
            self.curls = {}
            self.state = list(extended(p, self.thumb_out_2d))
        q = w if w is not None and len(w) >= 21 else p
        palm = _math.dist(q[5], q[17])
        pr = _math.dist(q[4], q[8]) / palm if palm > 0 else 9.0
        self.curls["pinch_ratio"] = pr
        # in a fist the thumb also lies near the index tip (0.33 on the sample photo):
        # a pinch needs the index finger only partly bent (fist: 220 degrees)
        open_index = (self.curls["index"] < PINCH_MAX_INDEX_CURL if "index" in self.curls
                      else _math.dist(p[8], p[0]) > _math.dist(p[5], p[0]))
        self.pinched = open_index and pr < (PINCH_OFF if self.pinched else PINCH_ON)
        if self.pinched:
            return "pinch"
        return pose_name(tuple(self.state))         # type: ignore[arg-type]

    def update(self, p, w=None) -> str | None:
        if p is None:
            self.reset()
            return None
        self.votes.append(self.raw(p, w))
        best, n = _Counter(self.votes).most_common(1)[0]
        if n >= self.need or self.pose is None:    # the first frame answers at once
            self.pose = best
        return self.pose
