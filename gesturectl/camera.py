"""Webcam access with per-OS backend fallback.

Reads run on a daemon reader thread: cv2's cap.read() can block for an
unbounded time on a wedged device/backend (the Windows 11 freeze - the Tk
loop sits inside read() and never comes back), so the GUI thread must never
call it directly. Camera.read() only hands out the newest frame the reader
thread has delivered since the last read().
"""
from __future__ import annotations

import sys
import threading
import time

from . import platform_support as plat

STALL_AFTER_S = 0.5     # no frame for this long -> .stalled (device dead or wedged)


class CameraError(RuntimeError):
    pass


class Camera:
    def __init__(self, index: int = 0, width: int = 640, height: int = 480,
                 stall_after: float = STALL_AFTER_S):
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
                    self._start_reader(stall_after)
                    return
            cap.release()
            tried.append(str(backend))
        raise CameraError(f"cannot open camera index {index} (backends tried: {', '.join(tried)}). "
                          f"Try --camera 1, close other apps using the webcam"
                          + (", and allow Camera access in System Settings" if plat.IS_MACOS else ""))

    def _start_reader(self, stall_after: float = STALL_AFTER_S) -> None:
        """Start the daemon thread that owns cap.read() (split out so tests can
        drive the reader with a fake capture object)."""
        self._stall_after = stall_after
        self._lock = threading.Lock()
        self._latest = None
        self._seq = 0              # frames delivered by the reader thread
        self._returned_seq = 0     # newest seq already handed out by read()
        self._last_at = time.monotonic()
        self._stop = threading.Event()
        self._release_skipped = False
        self._thread = threading.Thread(target=self._reader_loop,
                                        name="gesturectl-camera", daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        while not self._stop.is_set():
            try:
                ok, frame = self.cap.read()
            except Exception:
                ok, frame = False, None
            if ok and frame is not None:
                with self._lock:
                    self._latest = frame
                    self._seq += 1
                    self._last_at = time.monotonic()
            else:
                self._stop.wait(0.01)       # dead/slow device: do not spin

    def read(self):
        """The newest frame, but only if one arrived since the last read().

        Returns None when the reader thread has nothing new yet (normal at
        frame rates above the camera's) - check .stalled to tell "nothing
        new" from "the device is wedged". Never blocks."""
        if getattr(self, "_thread", None) is None:
            return None                     # reader never started
        with self._lock:
            if self._seq == self._returned_seq:
                return None
            self._returned_seq = self._seq
            return self._latest

    @property
    def stalled(self) -> bool:
        """True when no frame has arrived for stall_after seconds."""
        last = getattr(self, "_last_at", None)
        return last is None or time.monotonic() - last > getattr(
            self, "_stall_after", STALL_AFTER_S)

    def release(self) -> None:
        if getattr(self, "_release_skipped", False):
            return
        stop = getattr(self, "_stop", None)
        if stop is not None:
            stop.set()
        thread = getattr(self, "_thread", None)
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.5)
            if thread.is_alive():
                # Stuck inside cap.read(): releasing a cv2 capture from another
                # thread can crash the process (seen on Windows), so abandon
                # it - exit is imminent and the daemon reader dies with it.
                print("warning: camera reader thread is stuck in cap.read(); "
                      "skipping cap.release() to avoid a cross-thread crash on exit",
                      file=sys.stderr)
                self._release_skipped = True
                self.cap = None
                return
        if self.cap is not None:
            self.cap.release()
            self.cap = None
