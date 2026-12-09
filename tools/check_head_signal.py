"""Head-direction signal check: how much does each measure jitter, in degrees of head turn?

Compares the game mode measure (nose against the face outline, head.head_angles)
with face mode's (nose tip position in the image), the latter divided by the face
width so it does not depend on distance.

* jitter: the MediaPipe sample portrait is placed in a 1280x720 frame (about 1 m
  and 2 m away) and each of 60 frames gets camera-like noise (pixel noise, a
  sub-pixel shift, brightness change). Standard deviation over frames 10-59.
* sensitivity: the face's own 3D landmarks (MediaPipe z) are rotated by +-10 deg
  yaw / pitch and projected; change of each measure per degree. The rotation
  point is the middle of the mesh (the real neck pivot is further back, which
  makes the image-nose measure move even more).
jitter / sensitivity = noise in degrees.
* still-head shake: the same noisy frames through game mode's HeadLook (default
  config, and with the slack look_deadzone off): view motion in mouse pixels
  per second while the head does not move, after calibration.
Real-photo pixels, synthetic motion and noise: NOT a camera test.

    python tools/check_head_signal.py
"""
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gesturectl.detector import AirDetector, CvAirDetector, face_width  # noqa: E402
from gesturectl.geometry import NOSE_TIP  # noqa: E402
from gesturectl.config import Config  # noqa: E402
from gesturectl.game_control import HeadLook  # noqa: E402
from gesturectl.head import head_angles  # noqa: E402


def nose_in_widths(face, ref=None):
    fw = face_width(face)
    return face[NOSE_TIP][0] / fw, face[NOSE_TIP][1] / fw


def canvas_for(scale):
    src = cv2.imread(str(ROOT / "tests" / "assets" / "portrait.jpg"))
    small = cv2.resize(src, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    canvas = np.full((720, 1280, 3), 90, np.uint8)
    h, w = small.shape[:2]
    y0, x0 = max(0, 700 - h), 500
    canvas[y0:y0 + h, x0:x0 + w] = small[:720 - y0]
    return canvas


def noisy(canvas, rng):
    m = np.float32([[1, 0, rng.uniform(-0.5, 0.5)], [0, 1, rng.uniform(-0.5, 0.5)]])
    f = cv2.warpAffine(canvas, m, (1280, 720), borderMode=cv2.BORDER_REPLICATE)
    f = f.astype(np.float32) * rng.uniform(0.97, 1.03) + rng.normal(0, 4, f.shape)
    return np.clip(f, 0, 255).astype(np.uint8)


def shake(cls, canvas, rng, frames=90, fps=15):
    d = cls(ROOT / "models")
    looks = {"default": HeadLook(Config()), "no slack": HeadLook(Config(look_deadzone=0.0))}
    moved = dict.fromkeys(looks, 0.0)
    for i in range(frames):
        obs = d.detect(noisy(canvas, rng), i / fps)
        for k, look in looks.items():
            dx, dy, vx, vy = look.update(obs.face, i / fps)
            if i >= 30:
                moved[k] += math.hypot(dx, dy) + math.hypot(vx, vy) / fps
    if hasattr(d, "close"):
        d.close()
    secs = (frames - 30) / fps
    return {k: v / secs for k, v in moved.items()}


def jitter(cls, canvas, rng):
    d = cls(ROOT / "models")
    a, b = [], []
    for i in range(60):
        obs = d.detect(noisy(canvas, rng), i / 15)
        if i >= 10 and obs.face:
            a.append(head_angles(obs.face))
            fw = face_width(obs.face)
            b.append((-obs.face[NOSE_TIP][0] / fw, obs.face[NOSE_TIP][1] / fw))
    if hasattr(d, "close"):
        d.close()
    return np.std(np.array(a), axis=0), np.std(np.array(b), axis=0), len(a)


def mesh3d():
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    img = cv2.imread(str(ROOT / "tests" / "assets" / "portrait.jpg"))
    h, w = img.shape[:2]
    task = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ROOT / "models" / "face_landmarker.task"))))
    res = task.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                               data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    task.close()
    return np.array([(lm.x * w, lm.y * h, lm.z * w) for lm in res.face_landmarks[0]])


def project(pts, yaw=0.0, pitch=0.0):
    c = pts.mean(axis=0)
    p = pts - c
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    q = p @ ry.T @ rx.T + c
    return [(float(x), float(y)) for x, y, _ in q]


def sensitivity(pts):
    out = {}
    for axis, kw in ((0, "yaw"), (1, "pitch")):
        lo, hi = project(pts, **{kw: -10}), project(pts, **{kw: 10})
        fw = face_width(project(pts))
        a = (np.array(head_angles(hi)) - np.array(head_angles(lo)))[axis] / 20
        b = (np.array(hi[NOSE_TIP]) - np.array(lo[NOSE_TIP]))[axis] / fw / 20
        out[kw] = (abs(a), abs(b))
    return out


rng = np.random.default_rng(1)
sens = sensitivity(mesh3d())
print("change per degree (face widths): "
      + ", ".join(f"{k}: outline {v[0]:.4f} / image nose {v[1]:.4f}" for k, v in sens.items()))
for scale, label in ((0.5, "~1 m"), (0.3, "~2 m")):
    canvas = canvas_for(scale)
    for name, cls in (("mediapipe", AirDetector), ("opencv", CvAirDetector)):
        sa, sb, n = jitter(cls, canvas, rng)
        print(f"{label} {name:9s} ({n} frames) noise in degrees: "
              f"outline yaw {sa[0] / sens['yaw'][0]:.2f} pitch {sa[1] / sens['pitch'][0]:.2f} | "
              f"image nose yaw {sb[0] / sens['yaw'][1]:.2f} pitch {sb[1] / sens['pitch'][1]:.2f}")
        m = shake(cls, canvas, rng)
        print(f"   still-head view shake (mouse px/s, 15 fps): "
              + ", ".join(f"{k} {v:.0f}" for k, v in m.items()))
