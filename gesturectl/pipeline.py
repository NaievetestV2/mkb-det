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
    wheel: object = None                          # air split mode: face-wheel state, if active


MODES = ("hand", "face", "air", "game", "gamepad")
TWO_HAND_MODES = ("air", "game", "gamepad")      # use detector.AirDetector (hands + face)
NEUTRAL_MODES = ("face", "air", "game", "gamepad")   # learn a neutral from the first frames


def make_controller(mode: str, cfg: Config, **air_options):
    if mode == "hand":
        return HandControl(cfg)
    if mode == "face":
        return FaceControl(cfg)
    if mode == "game":
        return GameControl(cfg)
    if mode == "gamepad":
        return GamepadControl(cfg, players=air_options.get("players", 1))
    if mode == "air":
        from .recognizer import load_recognizer
        recognizer = air_options.pop("recognizer", None) or load_recognizer(
            air_options.pop("user_templates", None))
        return AirControl(cfg, recognizer, **air_options)
    raise ValueError(f"mode must be one of {', '.join(MODES)}, got {mode!r}")


class Pipeline:
    def __init__(self, mode: str, detector: Detector, executor: Executor, cfg: Config,
                 control=None, startup_countdown: float = 0.0, gamepad_players: int = 1,
                 stage_hook=None):
        self.mode, self.detector, self.executor, self.cfg = mode, detector, executor, cfg
        self.stage_hook = stage_hook      # optional callable(stage): the app's stuck-watchdog
        self.control = control or make_controller(mode, cfg, players=gamepad_players)
        self.paused = False
        self.recorder = None                        # recording.Recorder (--record)
        self.startup_countdown = startup_countdown
        self._gated_until: float | None = None      # set on the first frame

    def startup_left(self, t: float) -> float:
        """Seconds of the startup countdown left (0.0 when it does not apply).

        The neutral is learnt from the first still frames, and "still" is not enough -
        measured: a session whose first frames were taken while the user looked away
        learned a neutral 0.41 face widths off their play pose, and the view was then
        dragged at full speed for 82% of the session. The countdown gives the user time
        to read the prompt and put their eyes on the game.
        """
        if self.mode not in NEUTRAL_MODES or self.startup_countdown <= 0.0:
            return 0.0                            # hand mode learns no neutral
        if self._gated_until is None:
            self._gated_until = t + self.startup_countdown
        return max(0.0, self._gated_until - t)

    def _gated(self, t: float) -> bool:
        """True while the startup countdown hides the observation from the controller
        (hands too, so no stray click or key fires while the user reads the prompt)."""
        return self.startup_left(t) > 0.0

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

    def _stage(self, stage: str) -> None:
        if self.stage_hook is not None:
            try:
                self.stage_hook(stage)
            except Exception:           # a watchdog hook must never break processing
                pass

    def process(self, frame, t: float) -> FrameResult:
        h, w = frame.shape[:2]
        self._stage("detect")
        found = self.detector.detect(frame, t)
        if isinstance(self.control, (AirControl, GameControl, GamepadControl)):
            return self._process_air(found, (w, h), t)
        points = found
        if self.paused:              # keep showing landmarks, but no gesture state builds up
            return FrameResult(points, [], self._status(None))
        seen = None if self._gated(t) else points   # countdown: no neutral is learnt yet
        self._stage("control")
        cmds = self.control.update(seen, (w, h), t)
        self._stage("execute")
        self.executor.execute_all(cmds, t)
        return FrameResult(points, cmds, self._status(points))

    def _process_air(self, obs: AirObservation | None, size, t: float) -> FrameResult:
        self._stage("control")          # recorder + controller update
        c = self.control
        if self.recorder is not None:
            self.recorder.write(t, size, obs)
        points = obs.all_points() if obs else None
        if self.paused:
            return FrameResult(points, [], [f"mode: {self.mode}"], [], getattr(c, "message", ""))
        seen = AirObservation() if self._gated(t) else obs   # countdown: no neutral yet
        self._stage("control")
        cmds = c.update(seen, size, t)
        self._stage("execute")
        self.executor.execute_all(cmds, t)
        if isinstance(c, AirControl):
            return FrameResult(points, cmds, c.status(), [list(s) for s in c.strokes], c.message,
                               wheel=getattr(c, "wheel_state", None))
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
