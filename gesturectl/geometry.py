"""Landmark geometry: distances, eye aspect ratio (EAR), mouth aspect ratio (MAR).

Points are (x, y) in pixels. Using pixels (not MediaPipe's normalised 0..1
coordinates) keeps ratios correct when the image is not square.
"""
from __future__ import annotations

import math
from typing import Sequence

Point = tuple[float, float]

# MediaPipe Face Mesh indices, ordered p1..p6 as in Soukupova & Cech (2016).
# R_EYE is the subject's right eye (image left before mirroring).
R_EYE = (33, 160, 158, 133, 153, 144)
L_EYE = (362, 385, 387, 263, 373, 380)
NOSE_TIP = 1
MOUTH_INNER_TOP, MOUTH_INNER_BOTTOM = 13, 14
MOUTH_LEFT, MOUTH_RIGHT = 78, 308

# MediaPipe Hands indices
WRIST, THUMB_TIP = 0, 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_PIP, MIDDLE_TIP = 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

HAND_POINTS = 21
FACE_POINTS = 468  # Face Landmarker returns 478 (468 mesh + 10 iris); we need the first 468


def dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def ratio(num: float, den: float) -> float:
    """num/den, or +inf when den is zero (degenerate landmarks never pass a '<' threshold)."""
    return num / den if den > 0 else math.inf


def ear(pts: Sequence[Point], idx: Sequence[int]) -> float:
    """Eye aspect ratio. Returns +inf for a degenerate eye so it never counts as closed."""
    p1, p2, p3, p4, p5, p6 = (pts[i] for i in idx)
    return ratio(dist(p2, p6) + dist(p3, p5), 2 * dist(p1, p4))


def mar(pts: Sequence[Point]) -> float:
    """Mouth aspect ratio. Returns 0 for a degenerate mouth so it never counts as open."""
    width = dist(pts[MOUTH_LEFT], pts[MOUTH_RIGHT])
    if width <= 0:
        return 0.0
    return dist(pts[MOUTH_INNER_TOP], pts[MOUTH_INNER_BOTTOM]) / width
