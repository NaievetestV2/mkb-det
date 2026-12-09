"""Draws landmarks and status onto the preview frame (ASCII text: cv2 cannot draw Thai)."""
from __future__ import annotations

import cv2

DOT = (238, 211, 34)   # BGR of #22D3EE, the colour used in the report's prototype
TEXT = (255, 255, 255)
WARN = (0, 165, 255)


INK = (60, 60, 255)    # red pen trail (air mode)


PREVIEW_WIDTH = 800    # larger camera images (1280x720 in two-hand modes) are shown smaller


def draw(frame, points, status_lines: list[str], paused: bool = False, ink=()):
    """Draw on `frame` in place, then return a mirrored copy for display (at most
    PREVIEW_WIDTH wide: a smaller window and less work per frame)."""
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
    y = 24
    for line in status_lines:
        cv2.putText(view, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(view, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT, 1, cv2.LINE_AA)
        y += 24
    if paused:
        cv2.putText(view, "PAUSED - press P", (10, view.shape[0] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, WARN, 2, cv2.LINE_AA)
    return view
