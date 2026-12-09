"""Frame -> landmarks -> commands -> OS, without any GUI (testable headless)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from .air_control import AirControl
from .commands import Command
from .config import Config
from .detector import AirObservation
from .face_control import FaceControl
from .game_control import GameControl, GamepadControl
from .hand_control import HandControl, pinch_ratios
from .output import Executor


class Detector(Protocol):
    def detect(self, frame_bgr, t: float): ...


@dataclass
class FrameResult:
    points: list | None
    commands: list[Command] = field(default_factory=list)
    status: list[str] = field(default_factory=list)
    ink: list = field(default_factory=list)       # air mode: strokes in camera pixels
    info: str = ""                                # air mode: last result (may contain Thai)


MODES = ("hand", "face", "air", "game", "gamepad")
TWO_HAND_MODES = ("air", "game", "gamepad")      # use detector.AirDetector (hands + face)


def make_controller(mode: str, cfg: Config, **air_options):
    if mode == "hand":
        return HandControl(cfg)
    if mode == "face":
        return FaceControl(cfg)
    if mode == "game":
        return GameControl(cfg)
    if mode == "gamepad":
        return GamepadControl(cfg)
    if mode == "air":
        from .recognizer import load_recognizer
        recognizer = air_options.pop("recognizer", None) or load_recognizer(
            air_options.pop("user_templates", None))
        return AirControl(cfg, recognizer, **air_options)
    raise ValueError(f"mode must be one of {', '.join(MODES)}, got {mode!r}")


class Pipeline:
    def __init__(self, mode: str, detector: Detector, executor: Executor, cfg: Config,
                 control=None):
        self.mode, self.detector, self.executor, self.cfg = mode, detector, executor, cfg
        self.control = control or make_controller(mode, cfg)
        self.paused = False
        self.recorder = None                        # recording.Recorder (--record)

    def set_paused(self, paused: bool) -> None:
        if paused and not self.paused:
            self.executor.execute_all(self.control.finish(), 0.0)
            self.executor.safe_stop()
        self.paused = paused

    def recalibrate(self) -> None:
        if isinstance(self.control, FaceControl):
            self.control.recalibrate()
        elif isinstance(self.control, AirControl):
            self.control.face.recalibrate()
        elif isinstance(self.control, (GameControl, GamepadControl)):
            self.control.recalibrate()

    def process(self, frame, t: float) -> FrameResult:
        h, w = frame.shape[:2]
        found = self.detector.detect(frame, t)
        if isinstance(self.control, (AirControl, GameControl, GamepadControl)):
            return self._process_air(found, (w, h), t)
        points = found
        if self.paused:              # keep showing landmarks, but no gesture state builds up
            return FrameResult(points, [], self._status(None))
        cmds = self.control.update(points, (w, h), t)
        self.executor.execute_all(cmds, t)
        return FrameResult(points, cmds, self._status(points))

    def _process_air(self, obs: AirObservation | None, size, t: float) -> FrameResult:
        c = self.control
        if self.recorder is not None:
            self.recorder.write(t, size, obs)
        points = obs.all_points() if obs else None
        if self.paused:
            return FrameResult(points, [], [f"mode: {self.mode}"], [], getattr(c, "message", ""))
        cmds = c.update(obs, size, t)
        self.executor.execute_all(cmds, t)
        if isinstance(c, AirControl):
            return FrameResult(points, cmds, c.status(), [list(s) for s in c.strokes], c.message)
        return FrameResult(points, cmds, c.status())

    def _status(self, points) -> list[str]:
        c = self.control
        lines = [f"mode: {self.mode}   gesture: {c.gesture}"]
        if points and isinstance(c, HandControl):
            ri, rm = pinch_ratios(points)
            lines.append(f"pinch R index {ri:.2f} middle {rm:.2f} (< {self.cfg.pinch})")
            if c.drag:
                lines.append("DRAG")
        elif points and isinstance(c, FaceControl) and c.metrics:
            m = c.metrics
            lines.append(f"EAR L {m['ear_l']:.2f} R {m['ear_r']:.2f} (< {self.cfg.ear})  "
                         f"MAR {m['mar']:.2f} (> {self.cfg.mar})")
        return lines

    def shutdown(self) -> None:
        if self.recorder is not None:
            self.recorder.close()
        self.executor.execute_all(self.control.finish(), 0.0)
        self.executor.safe_stop()
