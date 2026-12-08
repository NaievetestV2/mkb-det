"""MediaPipe Tasks wrapper: BGR frame -> landmark pixel coordinates."""
from __future__ import annotations

from pathlib import Path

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
