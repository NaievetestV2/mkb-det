"""MediaPipe Tasks wrapper: BGR frame -> landmark pixel coordinates."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

Point = tuple[float, float]

MODEL_FILES = {"hand": "hand_landmarker.task", "face": "face_landmarker.task"}
MODEL_URLS = {
    "hand": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/latest/hand_landmarker.task",
    "face": "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/latest/face_landmarker.task",
}


class ModelMissingError(FileNotFoundError):
    pass


def model_path(mode: str, models_dir: str | Path) -> Path:
    if mode not in MODEL_FILES:
        raise ValueError(f"mode must be 'hand' or 'face', got {mode!r}")
    path = Path(models_dir) / MODEL_FILES[mode]
    if not path.is_file():
        raise ModelMissingError(
            f"model file not found: {path}\n"
            f"download it with:  python tools/download_models.py")
    return path


# Hand detection/presence/tracking confidence. MediaPipe's defaults are 0.5/0.5/0.5,
# and at 0.5 a hand in an extreme gamepad pose (thumb dragged across the palm into a
# corner) scores below the bar: once the tracker gives up, re-detection must
# also clear 0.5, so the hand stays lost until the pose relaxes - live gamepad
# play loses one hand for 5-19 frame stretches while the other keeps tracking
# (gay.jsonl: 43 frames with only the right hand, 17 with only the left).
# 0.3 recovers borderline frames; the jitter that comes with it is absorbed
# downstream by the offset EMA and the stick deadzone.
HAND_DETECTION_CONFIDENCE = 0.3
HAND_TRACKING_CONFIDENCE = 0.3


class LandmarkDetector:
    """One hand (21 points) or one face (478 points), VIDEO running mode.

    Use as a context manager (or call close()) so MediaPipe's native resources
    are released before interpreter shutdown.
    """

    def __init__(self, mode: str, models_dir: str | Path = "models"):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mode = mode
        self._mp = mp
        base = BaseOptions(model_asset_path=str(model_path(mode, models_dir)))
        if mode == "hand":
            self._task = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=base, running_mode=vision.RunningMode.VIDEO, num_hands=1,
                min_hand_detection_confidence=HAND_DETECTION_CONFIDENCE,
                min_hand_presence_confidence=HAND_DETECTION_CONFIDENCE,
                min_tracking_confidence=HAND_TRACKING_CONFIDENCE))
        else:
            # num_faces > 1: with a single face MediaPipe returns whichever face it
            # likes most THIS frame, which flickers when a second person is in the
            # room; pick_face() below then always keeps the user's (the biggest one).
            self._task = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=base, running_mode=vision.RunningMode.VIDEO, num_faces=3))
        self._last_ms = -1

    def _timestamp_ms(self, t: float) -> int:
        """MediaPipe VIDEO mode rejects timestamps that do not strictly increase."""
        ms = max(int(t * 1000), self._last_ms + 1)
        self._last_ms = ms
        return ms

    def detect(self, frame_bgr, t: float) -> list[tuple[float, float]] | None:
        import cv2
        h, w = frame_bgr.shape[:2]
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        result = self._task.detect_for_video(image, self._timestamp_ms(t))
        if self.mode == "hand":
            if not result.hand_landmarks:
                return None
            return [(lm.x * w, lm.y * h) for lm in result.hand_landmarks[0]]
        return pick_face([[(lm.x * w, lm.y * h) for lm in f] for f in result.face_landmarks])

    def close(self) -> None:
        if self._task is not None:
            self._task.close()
            self._task = None

    def __enter__(self) -> "LandmarkDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# --- air mode: both hands + face -------------------------------------------------
Point3 = tuple[float, float, float]
FACE_LEFT_EDGE, FACE_RIGHT_EDGE = 234, 454      # face outline at the cheeks (image left/right)


@dataclass
class AirObservation:
    face: list[Point] | None = None
    hands: dict[str, list[Point]] = field(default_factory=dict)   # "left"/"right": the user's own hands
    world: dict[str, list[Point3]] = field(default_factory=dict)  # same hands, metric 3D (may be empty)
    faces: list[list[Point]] = field(default_factory=list)        # ALL faces, biggest (closest) first
    hands_all: list[list[Point]] = field(default_factory=list)    # ALL hands, detector order
    world_all: list[list[Point3] | None] = field(default_factory=list)  # parallel to hands_all

    def all_points(self) -> list[Point]:
        pts: list[Point] = list(self.face or [])
        for hand in self.hands.values():
            pts.extend(hand)
        return pts


def _centre(pts: Sequence[Point]) -> Point:
    idx = (0, 5, 9, 13, 17)
    return (sum(pts[i][0] for i in idx) / 5, sum(pts[i][1] for i in idx) / 5)


def face_width(face: Sequence[Point]) -> float:
    a, b = face[FACE_LEFT_EDGE], face[FACE_RIGHT_EDGE]
    return math.hypot(a[0] - b[0], a[1] - b[1])


def pick_face(faces: Sequence[Sequence[Point]]) -> list[Point] | None:
    """The face to track when several are in frame: the biggest, because the user
    sits closest to the camera. MediaPipe's own choice with num_faces=1 switched
    between people frame by frame, and the view jumped between their head angles."""
    return max(faces, key=face_width) if faces else None


def assign_hands(found: Sequence[tuple[str, Sequence[Point]]], swap: bool = False
                 ) -> dict[str, list[Point]]:
    """Map MediaPipe detections [(label, points), ...] to the user's left/right hand
    from the handedness labels alone (used when nothing better is known).

    MediaPipe labels handedness as if the image were mirrored (selfie view). Our
    frames are not mirrored, so its "Left" is the user's right hand; swap=True is
    for cameras/drivers that already mirror the image. If both detections get the
    same side, fall back to position: in an unmirrored image the user's right hand
    is the one further left.
    """
    flip = {"Left": "right", "Right": "left"} if not swap else {"Left": "left", "Right": "right"}
    sides = [flip.get(label, "right") for label, _ in found]
    if len(found) == 2 and sides[0] == sides[1]:
        sides = _by_position([pts for _, pts in found], swap)
    return {side: list(pts) for side, (_, pts) in zip(sides, found)}


def _by_position(hands: Sequence[Sequence[Point]], swap: bool) -> list[str]:
    """Two hands: in an unmirrored image the user's right hand is the one further left."""
    right_first = _centre(hands[0])[0] < _centre(hands[1])[0]
    if swap:
        right_first = not right_first
    return ["right", "left"] if right_first else ["left", "right"]


class HandSides:
    """Decides which detected hand is the user's left and which the right.

    The model's handedness label alone was wrong about half the time in use (backs
    of hands, hands seen from below, distance). Position is far more reliable:
    * two hands: follow last frame's sides when both were seen, so hands held close
      together (the gamepad pose) cannot swap by jittering past each other; without
      history the one further to the user's right side is the right hand;
    * one hand: the side whose hand was here last frame (the nearest of the two when
      both are close by), else which side of the face it is on, and only with no
      history at all, the label.
    """

    def __init__(self, swap: bool = False):
        self.swap = swap
        self.last: dict[str, Point] = {}

    def assign(self, found: Sequence[tuple[str, Sequence[Point]]],
               face: Sequence[Point] | None = None) -> list[str]:
        if not found:
            self.last = {}
            return []
        if len(found) >= 2:
            sides = self._many([pts for _, pts in found])
        else:
            sides = [self._one(found[0], face)]
        self.last = {s: _centre(pts) for s, (_, pts) in zip(sides, found)}
        return sides

    def _many(self, hands: Sequence[Sequence[Point]]) -> list[str]:
        if len(hands) == 2 and set(self.last) == {"left", "right"}:
            c0, c1 = _centre(hands[0]), _centre(hands[1])
            direct = math.dist(self.last["left"], c0) + math.dist(self.last["right"], c1)
            swapped = math.dist(self.last["right"], c0) + math.dist(self.last["left"], c1)
            if direct != swapped:                   # a tie falls back to position below
                return ["left", "right"] if direct < swapped else ["right", "left"]
        return _by_position(hands[:2], self.swap) + ["right"] * (len(hands) - 2)

    def _one(self, found: tuple[str, Sequence[Point]], face: Sequence[Point] | None) -> str:
        label, pts = found
        c = _centre(pts)
        palm = math.dist(pts[5], pts[17]) or 1.0
        near = [(s, math.dist(q, c)) for s, q in self.last.items() if math.dist(q, c) < 2.0 * palm]
        if near:
            return min(near, key=lambda sd: sd[1])[0]
        if face is not None and abs(c[0] - face[1][0]) > 0.5 * face_width(face):
            user_right = c[0] < face[1][0]          # unmirrored: user's right = image left
            if self.swap:
                user_right = not user_right
            return "right" if user_right else "left"
        return list(assign_hands([found], self.swap))[0]


class SearchRegion:
    """Where to look for hands: the area around the user's body when the face is small.

    Hand detection works on a 192x192 copy of the whole image, so at 1-2 m a hand is
    only a few pixels there and is missed. Looking in a box around the body (about
    11 face widths wide, from above the head down) makes the hand 2-4 times bigger.
    The box only moves when the face moves noticeably, so tracking is not disturbed.
    """

    def __init__(self, min_zoom: float = 0.75):
        self.min_zoom = min_zoom
        self.box: tuple[int, int, int, int] | None = None
        self.lost = 0

    def update(self, face: Sequence[Point] | None, size: tuple[int, int]
               ) -> tuple[int, int, int, int] | None:
        w, h = size
        if face is None:
            self.lost += 1
            if self.lost > 15:                          # about half a second without a face
                self.box = None
            return self.box
        self.lost = 0
        fw = face_width(face)
        nx, ny = face[1]
        new = (int(max(0, nx - 5.5 * fw)), int(max(0, ny - 3.5 * fw)),
               int(min(w, nx + 5.5 * fw)), h)
        if new[2] - new[0] > self.min_zoom * w:         # the body fills the image: no zoom
            self.box = None
            return None
        if self.box is None or max(abs(a - b) for a, b in zip(new, self.box)) > fw:
            self.box = new
        return self.box


class FaceRegion:
    """Where to look for the face.

    The face detector shrinks the whole image to 128x128, so a face 1-2 m from the
    camera becomes ~10 pixels and is not found at all (measured: the sample
    portrait shrunk to half size in a 1280x720 frame was lost by both engines).
    Once found, the face is tracked at full resolution, so the detector is only
    needed to (re)find it. While no face is found this cycles through zoomed-in
    tiles of the image (full image, 3 tiles of the image height, 6 of half the
    height), one per frame. The tile where the face is found is kept until the
    face nears its edge; then a square around the face (at least `margin` face
    widths) takes its place.
    """

    def __init__(self, margin: float = 5.0):
        self.margin = margin
        self.box: tuple[int, int, int, int] | None = None
        self.tile = 0
        self.lost = 0
        self.size: tuple[int, int] | None = None
        self.tiles: list[tuple[int, int, int, int] | None] = [None]

    def _make_tiles(self, w: int, h: int) -> None:
        self.size = (w, h)
        tiles: list[tuple[int, int, int, int] | None] = [None]
        for side, rows in ((h, 1), (h // 2, 2)):
            if side >= w:
                continue
            cols = 3
            for r in range(rows):
                for c in range(cols):
                    x0 = round(c * (w - side) / (cols - 1))
                    y0 = round(r * (h - side) / max(1, rows - 1))
                    tiles.append((x0, y0, x0 + side, y0 + side))
        self.tiles = tiles

    def current(self, size: tuple[int, int]) -> tuple[int, int, int, int] | None:
        if self.size != size:
            self._make_tiles(*size)
            self.box, self.tile = None, 0
        return self.box

    def update(self, face: Sequence[Point] | None, size: tuple[int, int]) -> None:
        """Call after each frame with the face found (full-image pixels) or None."""
        w, h = size
        if face is None:
            self.lost += 1
            if self.box is not None and self.box not in self.tiles and self.lost <= 2:
                return          # just moved: MediaPipe needs a frame to detect again here
            self.tile = (self.tile + 1) % len(self.tiles)
            self.box = self.tiles[self.tile]
            return
        self.lost = 0
        fw = face_width(face) or 1.0
        cx, cy = face[1]
        side = int(self.margin * fw)
        if side >= 0.8 * min(w, h):              # face big enough: whole image
            self.box, self.tile = None, 0
            return
        if self.box is not None:
            # keep the box while the face is well inside it: changing the picture
            # MediaPipe receives breaks its frame-to-frame tracking
            x0, y0, x1, y1 = self.box
            bw, bh = x1 - x0, y1 - y0
            inside = (x0 + 0.2 * bw < cx < x1 - 0.2 * bw and y0 + 0.2 * bh < cy < y1 - 0.2 * bh)
            if inside and side < 1.5 * min(bw, bh):
                return
            side = max(side, min(bw, bh))
        x0 = int(min(max(0, cx - side / 2), w - side))
        y0 = int(min(max(0, cy - side / 2), h - side))
        self.box = (x0, y0, x0 + side, y0 + side)


class AirDetector:
    """Two hands (with handedness) and one face per frame, for air mode.

    With num_people > 1 (gamepad mode), the landmarker is asked for that many
    faces and 2x hands, and the observation also carries faces/hands_all for
    per-person assignment in GamepadControl; face/hands still name the closest
    person's, so every other mode is unchanged."""

    mode = "air"

    def __init__(self, models_dir: str | Path = "models", swap_hands: bool = False,
                 zoom: bool = True, num_people: int = 1):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self.swap_hands = swap_hands
        self.num_people = max(1, num_people)
        self.sides = HandSides(swap_hands)
        # ROI zoom tracks the primary face only - with several people it would
        # crop everyone else out (play18 live: player 2 never detected), so
        # multi-person searches the full frame for faces and hands alike.
        multi = self.num_people > 1
        self.region = SearchRegion() if (zoom and not multi) else None
        self.face_region = FaceRegion() if (zoom and not multi) else None
        self._hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path("hand", models_dir))),
            running_mode=vision.RunningMode.VIDEO, num_hands=2 * self.num_people,
            min_hand_detection_confidence=HAND_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=HAND_DETECTION_CONFIDENCE,
            min_tracking_confidence=HAND_TRACKING_CONFIDENCE))
        try:
            self._face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path("face", models_dir))),
                running_mode=vision.RunningMode.VIDEO, num_faces=max(3, self.num_people)))   # pick_face() keeps the user's
        except Exception:
            self._hands.close()
            raise
        self._last_ms = -1

    _timestamp_ms = LandmarkDetector._timestamp_ms

    def detect(self, frame_bgr, t: float) -> AirObservation:
        import cv2
        import numpy as np
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        ms = self._timestamp_ms(t)
        fbox = self.face_region.current((w, h)) if self.face_region else None
        fx0, fy0, fx1, fy1 = fbox or (0, 0, w, h)
        fsub = rgb if fbox is None else np.ascontiguousarray(rgb[fy0:fy1, fx0:fx1])
        face_res = self._face.detect_for_video(
            self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=fsub), ms)
        faces = sorted(([(fx0 + lm.x * (fx1 - fx0), fy0 + lm.y * (fy1 - fy0))
                         for lm in f] for f in face_res.face_landmarks),
                       key=face_width, reverse=True)   # closest first (pick_face keeps [0])
        face = faces[0] if faces else None
        if self.face_region:
            self.face_region.update(face, (w, h))
        box = self.region.update(face, (w, h)) if self.region else None
        x0, y0, x1, y1 = box or (0, 0, w, h)
        sub = rgb if box is None else np.ascontiguousarray(rgb[y0:y1, x0:x1])
        res = self._hands.detect_for_video(
            self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=sub), ms)
        cw, ch = x1 - x0, y1 - y0
        found = [(handed[0].category_name, [(x0 + lm.x * cw, y0 + lm.y * ch) for lm in marks])
                 for marks, handed in zip(res.hand_landmarks, res.handedness)]
        worlds = [[(lm.x, lm.y, lm.z) for lm in wl] for wl in res.hand_world_landmarks]
        obs = _observation(face, found, worlds, self.sides)
        obs.faces = faces
        obs.hands_all = [pts for _, pts in found]
        obs.world_all = list(worlds) + [None] * (len(found) - len(worlds))
        return obs

    def close(self) -> None:
        for name in ("_hands", "_face"):
            task = getattr(self, name, None)
            if task is not None:
                task.close()
                setattr(self, name, None)

    def __enter__(self) -> "AirDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _observation(face, found, worlds, sides: HandSides) -> AirObservation:
    names = sides.assign(found, face)
    obs = AirObservation(face=face)
    for side, (_, pts), world in zip(names, found, worlds or [None] * len(found)):
        if side in obs.hands:                       # never two hands on one side
            continue
        obs.hands[side] = list(pts)
        if world is not None:
            obs.world[side] = list(world)
    return obs


# --- OpenCV backend (CPUs without AVX) ---------------------------------------------------
BACKENDS = ("auto", "mediapipe", "opencv")


def choose_backend(requested: str = "auto", has_avx: bool | None = "detect") -> str:
    """'mediapipe' unless the CPU certainly lacks AVX (then 'opencv'). Override with
    --backend or the GESTURECTL_BACKEND environment variable."""
    import os
    requested = os.environ.get("GESTURECTL_BACKEND", requested) if requested == "auto" else requested
    if requested not in BACKENDS:
        raise ValueError(f"backend must be one of {', '.join(BACKENDS)}, got {requested!r}")
    if requested != "auto":
        return requested
    if has_avx == "detect":
        from .platform_support import cpu_has_avx
        has_avx = cpu_has_avx()
    return "opencv" if has_avx is False else "mediapipe"


class CvLandmarkDetector:
    """Same interface as LandmarkDetector, using cv_landmarks (no mediapipe import)."""

    def __init__(self, mode: str, models_dir: str | Path = "models"):
        from .cv_landmarks import FaceTracker, HandTracker
        self.mode = mode
        path = model_path(mode, models_dir)
        self._tracker = HandTracker(path, max_hands=1) if mode == "hand" else FaceTracker(path)

    def detect(self, frame_bgr, t: float) -> list[tuple[float, float]] | None:
        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self.mode == "hand":
            hands = self._tracker.process(rgb)
            return [tuple(map(float, p)) for p in hands[0].points] if hands else None
        pts = self._tracker.process(rgb)
        return [tuple(map(float, p)) for p in pts] if pts is not None else None

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class CvAirDetector:
    """Same interface as AirDetector (two hands + face), using cv_landmarks."""

    mode = "air"

    def __init__(self, models_dir: str | Path = "models", swap_hands: bool = False,
                 zoom: bool = True, num_people: int = 1):
        from .cv_landmarks import FaceTracker, HandTracker
        self.swap_hands = swap_hands
        self.num_people = max(1, num_people)   # OpenCV backend tracks one face; multi is MediaPipe-only
        self.sides = HandSides(swap_hands)
        self.region = SearchRegion() if zoom else None
        self.face_region = FaceRegion() if zoom else None
        self._hands = HandTracker(model_path("hand", models_dir), max_hands=2)
        self._face = FaceTracker(model_path("face", models_dir))

    def detect(self, frame_bgr, t: float) -> AirObservation:
        import cv2
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        fbox = self.face_region.current((w, h)) if self.face_region else None
        pts = self._face.process(rgb, fbox)
        face = [tuple(map(float, p)) for p in pts] if pts is not None else None
        if self.face_region:
            self.face_region.update(face, (w, h))
        box = self.region.update(face, (w, h)) if self.region else None
        hands = self._hands.process(rgb, box)
        found = [(hd.label, [tuple(map(float, p)) for p in hd.points]) for hd in hands]
        worlds = [[tuple(map(float, p)) for p in hd.world] if hd.world is not None else None
                  for hd in hands]
        obs = _observation(face, found, worlds, self.sides)
        obs.faces = [face] if face else []
        obs.hands_all = [pts for _, pts in found]
        obs.world_all = list(worlds) + [None] * (len(found) - len(worlds))
        return obs

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def make_detector(mode: str, models_dir: str | Path = "models", backend: str = "auto",
                  swap_hands: bool = False, num_people: int = 1):
    """The right detector for the mode ('hand', 'face' or a two-hand mode) and CPU."""
    two_hands = mode in ("air", "game", "gamepad")
    if choose_backend(backend) == "opencv":
        return CvAirDetector(models_dir, swap_hands, num_people=num_people) if two_hands else CvLandmarkDetector(mode, models_dir)
    return AirDetector(models_dir, swap_hands, num_people=num_people) if two_hands else LandmarkDetector(mode, models_dir)
