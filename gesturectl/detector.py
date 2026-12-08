"""MediaPipe Tasks wrapper: BGR frame -> landmark pixel coordinates."""
from __future__ import annotations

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
                base_options=base, running_mode=vision.RunningMode.VIDEO, num_hands=1))
        else:
            self._task = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=base, running_mode=vision.RunningMode.VIDEO, num_faces=1))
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
        found = result.hand_landmarks if self.mode == "hand" else result.face_landmarks
        if not found:
            return None
        return [(lm.x * w, lm.y * h) for lm in found[0]]

    def close(self) -> None:
        if self._task is not None:
            self._task.close()
            self._task = None

    def __enter__(self) -> "LandmarkDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# --- air mode: both hands + face -------------------------------------------------
@dataclass
class AirObservation:
    face: list[Point] | None = None
    hands: dict[str, list[Point]] = field(default_factory=dict)   # "left"/"right": the user's own hands

    def all_points(self) -> list[Point]:
        pts: list[Point] = list(self.face or [])
        for hand in self.hands.values():
            pts.extend(hand)
        return pts


def assign_hands(found: Sequence[tuple[str, Sequence[Point]]], swap: bool = False
                 ) -> dict[str, list[Point]]:
    """Map MediaPipe detections [(label, points), ...] to the user's left/right hand.

    MediaPipe labels handedness as if the image were mirrored (selfie view). Our
    frames are not mirrored, so its "Left" is the user's right hand; swap=True is
    for cameras/drivers that already mirror the image. If both detections get the
    same side (it happens with fast motion), fall back to position: in an
    unmirrored image the user's right hand is the one further left.
    """
    flip = {"Left": "right", "Right": "left"} if not swap else {"Left": "left", "Right": "right"}
    sides = [flip.get(label, "right") for label, _ in found]
    if len(found) == 2 and sides[0] == sides[1]:
        xs = [sum(x for x, _ in pts) / len(pts) for _, pts in found]
        right_first = xs[0] < xs[1]
        if swap:
            right_first = not right_first
        sides = ["right", "left"] if right_first else ["left", "right"]
    return {side: list(pts) for side, (_, pts) in zip(sides, found)}


class AirDetector:
    """Two hands (with handedness) and one face per frame, for air mode."""

    mode = "air"

    def __init__(self, models_dir: str | Path = "models", swap_hands: bool = False):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self.swap_hands = swap_hands
        self._hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path("hand", models_dir))),
            running_mode=vision.RunningMode.VIDEO, num_hands=2))
        try:
            self._face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path("face", models_dir))),
                running_mode=vision.RunningMode.VIDEO, num_faces=1))
        except Exception:
            self._hands.close()
            raise
        self._last_ms = -1

    _timestamp_ms = LandmarkDetector._timestamp_ms

    def detect(self, frame_bgr, t: float) -> AirObservation:
        import cv2
        h, w = frame_bgr.shape[:2]
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        ms = self._timestamp_ms(t)
        hands = self._hands.detect_for_video(image, ms)
        face = self._face.detect_for_video(image, ms)
        found = [(handed[0].category_name, [(lm.x * w, lm.y * h) for lm in marks])
                 for marks, handed in zip(hands.hand_landmarks, hands.handedness)]
        return AirObservation(
            face=[(lm.x * w, lm.y * h) for lm in face.face_landmarks[0]] if face.face_landmarks else None,
            hands=assign_hands(found, self.swap_hands))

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

    def __init__(self, models_dir: str | Path = "models", swap_hands: bool = False):
        from .cv_landmarks import FaceTracker, HandTracker
        self.swap_hands = swap_hands
        self._hands = HandTracker(model_path("hand", models_dir), max_hands=2)
        self._face = FaceTracker(model_path("face", models_dir))

    def detect(self, frame_bgr, t: float) -> AirObservation:
        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        found = [(h.label, [tuple(map(float, p)) for p in h.points])
                 for h in self._hands.process(rgb)]
        face = self._face.process(rgb)
        return AirObservation(face=[tuple(map(float, p)) for p in face] if face is not None else None,
                              hands=assign_hands(found, self.swap_hands))

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def make_detector(mode: str, models_dir: str | Path = "models", backend: str = "auto",
                  swap_hands: bool = False):
    """The right detector for the mode ('hand', 'face' or a two-hand mode) and CPU."""
    two_hands = mode in ("air", "game", "gamepad")
    if choose_backend(backend) == "opencv":
        return CvAirDetector(models_dir, swap_hands) if two_hands else CvLandmarkDetector(mode, models_dir)
    return AirDetector(models_dir, swap_hands) if two_hands else LandmarkDetector(mode, models_dir)
