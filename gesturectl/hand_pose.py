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


def thumb_ratio(p: Sequence[Point]) -> float:
    return ratio(dist(p[THUMB_TIP], p[MIDDLE_MCP]), dist(p[INDEX_MCP], p[PINKY_MCP]))


def extended(p: Sequence[Point], thumb_out: float) -> tuple[bool, bool, bool, bool, bool]:
    if len(p) < HAND_POINTS:
        raise ValueError(f"expected {HAND_POINTS} hand landmarks, got {len(p)}")
    return (thumb_ratio(p) > thumb_out, *fingers_up(p))  # type: ignore[return-value]


def classify_pose(p: Sequence[Point], thumb_out: float) -> str:
    return pose_name(extended(p, thumb_out))
