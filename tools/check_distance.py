"""Distance check: is the user still found when they sit far from the camera?

The MediaPipe sample portrait (face + crossed-arm hands) is shrunk and pasted
into a 1280x720 frame, imitating sitting further away, and each engine runs
30 frames with the zoomed face/hand search off and on. Frames 15-29 are counted.
Real-photo pixels, synthetic distance: NOT a camera test.

    python tools/check_distance.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gesturectl.detector import AirDetector, CvAirDetector, face_width  # noqa: E402

src = cv2.imread(str(ROOT / "tests" / "assets" / "portrait.jpg"))
for scale in (0.7, 0.5, 0.35, 0.25):
    small = cv2.resize(src, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    canvas = np.full((720, 1280, 3), 90, np.uint8)
    h, w = small.shape[:2]
    y0, x0 = max(0, 700 - h), 500
    canvas[y0:y0 + h, x0:x0 + w] = small[:720 - y0]
    row, fw = [], None
    for name, cls in (("mediapipe", AirDetector), ("opencv", CvAirDetector)):
        for zoom in (False, True):
            d = cls(ROOT / "models", zoom=zoom)
            hands = faces = 0
            for i in range(30):
                obs = d.detect(canvas, i / 30)
                if i >= 15:
                    hands += len(obs.hands)
                    faces += obs.face is not None
                    fw = face_width(obs.face) if obs.face else fw
            row.append(f"{name} zoom {'on ' if zoom else 'off'}: face {faces}/15 hands {hands / 15:.1f}")
            if hasattr(d, "close"):
                d.close()
    print(f"portrait x{scale} (face {fw:.0f} px wide in 1280x720) | " + " | ".join(row))
