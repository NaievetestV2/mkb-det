"""Webcam access with per-OS backend fallback."""
from __future__ import annotations

from . import platform_support as plat


class CameraError(RuntimeError):
    pass


class Camera:
    def __init__(self, index: int = 0, width: int = 640, height: int = 480):
        import cv2
        self._cv2 = cv2
        self.cap = None
        tried = []
        for backend in plat.camera_backends():
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                # Ask for 30 fps: some cams negotiate 10 fps at 640x480 over USB2,
                # which shows up as a choppy 100 ms pipeline no matter how fast the
                # inference is. Ignored by cams that cannot do it.
                cap.set(cv2.CAP_PROP_FPS, 30)
                ok, _ = cap.read()
                if ok:
                    self.cap, self.backend = cap, backend
                    return
            cap.release()
            tried.append(str(backend))
        raise CameraError(f"cannot open camera index {index} (backends tried: {', '.join(tried)}). "
                          f"Try --camera 1, close other apps using the webcam"
                          + (", and allow Camera access in System Settings" if plat.IS_MACOS else ""))

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
