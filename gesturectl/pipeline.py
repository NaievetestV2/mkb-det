"""Frame -> landmarks -> commands -> OS, without any GUI (testable headless)."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from typing import Protocol

from .commands import Command
from .config import Config
from .face_control import FaceControl
from .hand_control import HandControl, finger_openness, fingers_up, pinch_ratios
from .output import Executor


class Detector(Protocol):
    def detect(self, frame_bgr, t: float): ...


@dataclass
class FrameResult:
    points: list | None
    commands: list[Command] = field(default_factory=list)
    status: list[str] = field(default_factory=list)


def make_controller(mode: str, cfg: Config):
    if mode == "hand":
        return HandControl(cfg)
    if mode == "face":
        return FaceControl(cfg)
    raise ValueError(f"mode must be 'hand' or 'face', got {mode!r}")


class Pipeline:
    def __init__(self, mode: str, detector: Detector, executor: Executor, cfg: Config,
                 feature_log=None):
        self.mode, self.detector, self.executor, self.cfg = mode, detector, executor, cfg
        self.control = make_controller(mode, cfg)
        self.paused = False
        self._log = None
        if feature_log is not None:          # an open text file; numbers only, never images
            self._log = csv.writer(feature_log)
            self._log.writerow(["t", "raw", "gesture", "r_index", "r_middle", "open_index",
                                "open_middle", "up_index", "up_middle", "up_ring", "up_pinky",
                                "commands"] if mode == "hand" else
                               ["t", "gesture", "ear_l", "ear_r", "mar", "commands"])

    def set_paused(self, paused: bool) -> None:
        if paused and not self.paused:
            self.executor.execute_all(self.control.finish(), 0.0)
            self.executor.safe_stop()
        self.paused = paused

    def recalibrate(self) -> None:
        if isinstance(self.control, FaceControl):
            self.control.recalibrate()

    def process(self, frame, t: float) -> FrameResult:
        h, w = frame.shape[:2]
        points = self.detector.detect(frame, t)
        if self.paused:              # keep showing landmarks, but no gesture state builds up
            return FrameResult(points, [], self._status(None))
        cmds = self.control.update(points, (w, h), t)
        self.executor.execute_all(cmds, t)
        if self._log is not None:
            self._write_features(t, points, cmds)
        return FrameResult(points, cmds, self._status(points))

    def _write_features(self, t, points, cmds) -> None:
        names = " ".join(type(c).__name__ for c in cmds)
        c = self.control
        if isinstance(c, HandControl):
            if points:
                row = [*pinch_ratios(points), *finger_openness(points)]
                row = [f"{v:.3f}" for v in row] + [int(u) for u in fingers_up(points)]
            else:
                row = [""] * 8
            self._log.writerow([f"{t:.3f}", c.raw or "NO_HAND", c.gesture, *row, names])
        else:
            m = c.metrics
            vals = [f"{m[k]:.3f}" for k in ("ear_l", "ear_r", "mar")] if m else ["", "", ""]
            self._log.writerow([f"{t:.3f}", c.gesture, *vals, names])

    def _status(self, points) -> list[str]:
        c = self.control
        lines = [f"mode: {self.mode}   gesture: {c.gesture}"]
        if points and isinstance(c, HandControl):
            ri, rm = pinch_ratios(points)
            oi, om = finger_openness(points)
            lines.append(f"pinch R index {ri:.2f} middle {rm:.2f} (< {self.cfg.pinch})")
            lines.append(f"open index {oi:.2f} middle {om:.2f} (> {self.cfg.pinch_open})  "
                         f"raw {c.raw}")
            if c.drag:
                lines.append("DRAG")
        elif points and isinstance(c, FaceControl) and c.metrics:
            m = c.metrics
            lines.append(f"EAR L {m['ear_l']:.2f} R {m['ear_r']:.2f} (< {self.cfg.ear})  "
                         f"MAR {m['mar']:.2f} (> {self.cfg.mar})")
        return lines

    def shutdown(self) -> None:
        self.executor.execute_all(self.control.finish(), 0.0)
        self.executor.safe_stop()
