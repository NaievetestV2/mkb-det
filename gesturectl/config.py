"""Tunable thresholds. Defaults follow tables 6-7 of the project report."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class Config:
    # --- gesture thresholds (report tables 6-7) ---
    pinch: float = 0.35          # thumb-to-finger distance / palm width below this = pinch
    ear: float = 0.18            # eye aspect ratio below this = eye closed
    mar: float = 0.50            # mouth height / width above this = mouth open
    hold_blink: float = 0.5      # seconds one eye must stay closed to click
    hold_toggle: float = 1.0     # seconds fist / open mouth must be held to toggle keyboard
    hold_drag: float = 0.6       # seconds a pinch must be held to become a drag
    gain: float = 6.0            # head-movement amplification (face mode)
    scroll_step: float = 0.03    # hand travel (fraction of image height) per scroll step
    active_margin: float = 0.2   # hand mode uses the camera region [margin, 1-margin]
    # --- added after user testing: natural pinch + hysteresis ---
    pinch_style: str = "natural" # "natural": ring/pinky may be curled; "strict": report table 6 (ring+pinky up)
    pinch_release: float = 0.45  # once pinched, fingers must open past this ratio to count as released
    pinch_open: float = 0.45     # natural style: pinching fingertip must be this far (palm widths) from its own
                                 # knuckle, i.e. not curled into the palm (real fist photo: 0.22-0.26)
    # --- added: robustness ---
    stable_frames: int = 2       # a new gesture must be seen this many frames in a row (1 = report behaviour)
    camera_retries: int = 10     # consecutive failed reads before giving up
    # --- One Euro filter (applied to screen pixels, as in the report's prototype) ---
    min_cutoff: float = 1.0
    beta: float = 0.01
    d_cutoff: float = 1.0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        positive = ("pinch", "ear", "mar", "gain", "scroll_step", "min_cutoff", "d_cutoff",
                    "pinch_release", "pinch_open")
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"config '{name}' must be > 0, got {getattr(self, name)}")
        for name in ("hold_blink", "hold_toggle", "hold_drag", "beta"):
            if getattr(self, name) < 0:
                raise ValueError(f"config '{name}' must be >= 0, got {getattr(self, name)}")
        if self.pinch_style not in ("natural", "strict"):
            raise ValueError(f"config 'pinch_style' must be 'natural' or 'strict', got {self.pinch_style!r}")
        if self.pinch_release < self.pinch:
            raise ValueError(f"config 'pinch_release' ({self.pinch_release}) must be >= 'pinch' ({self.pinch})")
        if not 0 <= self.active_margin < 0.5:
            raise ValueError(f"config 'active_margin' must be in [0, 0.5), got {self.active_margin}")
        for name in ("stable_frames", "camera_retries"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"config '{name}' must be an integer >= 1, got {value!r}")

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        known = {f.name: f for f in fields(cls)}
        unknown = sorted(set(data) - set(known))
        if unknown:
            raise ValueError(f"unknown config key(s): {', '.join(unknown)}")
        values = {}
        for key, value in data.items():
            if known[key].type in (str, "str"):
                if not isinstance(value, str):
                    raise ValueError(f"config '{key}' must be a string, got {value!r}")
                values[key] = value
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"config '{key}' must be a number, got {value!r}")
            values[key] = int(value) if known[key].type in (int, "int") else float(value)
            if known[key].type in (int, "int") and value != int(value):
                raise ValueError(f"config '{key}' must be an integer, got {value!r}")
        return cls(**values)

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: invalid JSON ({exc})") from exc
        if not isinstance(data, dict):
            raise ValueError(f"{path}: top level must be a JSON object")
        return cls.from_dict(data)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
