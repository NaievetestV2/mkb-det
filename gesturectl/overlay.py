"""Draws landmarks and status onto the preview frame (ASCII text: cv2 cannot draw Thai)."""
from __future__ import annotations

import math

import cv2

DOT = (238, 211, 34)   # BGR of #22D3EE, the colour used in the report's prototype
TEXT = (255, 255, 255)
WARN = (0, 165, 255)


INK = (60, 60, 255)    # red pen trail (air mode)

WHEEL_IDLE = (70, 70, 70)        # face-wheel segment, not selected (BGR)
WHEEL_SELECTED = (0, 190, 0)     # face-wheel segment under the head yaw
WHEEL_EDGE = (230, 230, 230)     # face-wheel outlines / labels


PREVIEW_WIDTH = 800    # larger camera images (1280x720 in two-hand modes) are shown smaller


def _draw_wheel(view, wheel) -> None:
    """Face-wheel shortcut picker (air split mode): pie segments around the
    centre, the yaw-selected one lit, its key named in the middle. Cheap:
    one filled sector + outline + label per key. Accepts a WheelState or any
    object/dict with `keys` and `selected`; draws nothing when absent/inactive."""
    if wheel is None:
        return
    if isinstance(wheel, dict):
        keys, selected = wheel.get("keys") or (), wheel.get("selected", 0)
        if not wheel.get("active", True):
            return
    else:
        keys = getattr(wheel, "keys", ()) or ()
        selected = getattr(wheel, "selected", 0)
        if not getattr(wheel, "active", True):
            return
    if not keys:
        return
    selected = max(0, min(len(keys) - 1, int(selected)))
    h, w = view.shape[:2]
    cx, cy = w // 2, h // 2
    radius = max(12, int(min(w, h) * 0.30))
    step = 360.0 / len(keys)
    for i, key in enumerate(keys):
        start = -90.0 + i * step
        colour = WHEEL_SELECTED if i == selected else WHEEL_IDLE
        cv2.ellipse(view, (cx, cy), (radius, radius), 0, start, start + step, colour, -1)
        cv2.ellipse(view, (cx, cy), (radius, radius), 0, start, start + step, WHEEL_EDGE, 1)
        mid = math.radians(start + step / 2)
        lx = int(cx + radius * 0.68 * math.cos(mid))
        ly = int(cy + radius * 0.68 * math.sin(mid))
        cv2.putText(view, str(key), (lx - 14, ly + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    WHEEL_EDGE, 1, cv2.LINE_AA)
    label = str(keys[selected])
    cv2.putText(view, label, (cx - 6 * len(label), cy + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                WHEEL_EDGE, 2, cv2.LINE_AA)


def draw(frame, points, status_lines: list[str], paused: bool = False, ink=(), wheel=None):
    """Draw on `frame` in place, then return a mirrored copy for display (at most
    PREVIEW_WIDTH wide: a smaller window and less work per frame).

    `wheel` (air split mode): a face_wheel.WheelState; the shortcut wheel is
    drawn around the centre only when one is given and active."""
    for x, y in points or ():
        cv2.circle(frame, (int(x), int(y)), 2, DOT, -1)
    for stroke in ink:
        pts = [(int(x), int(y)) for x, y in stroke]
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(frame, a, b, INK, 4, cv2.LINE_AA)
        if len(pts) == 1:
            cv2.circle(frame, pts[0], 4, INK, -1)
    view = cv2.flip(frame, 1)
    if view.shape[1] > PREVIEW_WIDTH:
        h = round(view.shape[0] * PREVIEW_WIDTH / view.shape[1])
        view = cv2.resize(view, (PREVIEW_WIDTH, h), interpolation=cv2.INTER_AREA)
    _draw_wheel(view, wheel)
    y = 24
    for line in status_lines:
        cv2.putText(view, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(view, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT, 1, cv2.LINE_AA)
        y += 24
    if paused:
        cv2.putText(view, "PAUSED - press P", (10, view.shape[0] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, WARN, 2, cv2.LINE_AA)
    return view
