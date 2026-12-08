"""Tunable thresholds. Defaults follow tables 6-7 of the project report."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .air_keymap import OTHER_HAND_DEFAULT, WRITING_HAND_DEFAULT, parse_keymap
from .charsets import CHARSETS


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
    # --- added: robustness ---
    stable_frames: int = 2       # a new gesture must be seen this many frames in a row (1 = report behaviour)
    camera_retries: int = 10     # consecutive failed reads before giving up
    # --- One Euro filter (applied to screen pixels, as in the report's prototype) ---
    min_cutoff: float = 1.0
    beta: float = 0.01
    d_cutoff: float = 1.0
    # --- air mode (user-requested extension, not in the report) ---
    pose_hold: float = 0.25      # seconds a pose must be held before its key goes down
    commit_gap: float = 0.6      # seconds without ink before a written letter is recognised
    thumb_out: float = 0.6       # thumb tip to middle-finger knuckle / palm width above this = thumb out
    min_ink: float = 0.03        # letters smaller than this share of the image height are ignored
    writing_hand: str = "right"  # "right" or "left"
    swap_hands: bool = False     # set true if the camera image is already mirrored
    charset: str = "en"          # language written at start: en, th or num
    writing_poses: dict = field(default_factory=lambda: dict(WRITING_HAND_DEFAULT))
    other_poses: dict = field(default_factory=lambda: dict(OTHER_HAND_DEFAULT))

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        positive = ("pinch", "ear", "mar", "gain", "scroll_step", "min_cutoff", "d_cutoff",
                    "commit_gap", "thumb_out", "min_ink")
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"config '{name}' must be > 0, got {getattr(self, name)}")
        for name in ("hold_blink", "hold_toggle", "hold_drag", "beta", "pose_hold"):
            if getattr(self, name) < 0:
                raise ValueError(f"config '{name}' must be >= 0, got {getattr(self, name)}")
        if not 0 <= self.active_margin < 0.5:
            raise ValueError(f"config 'active_margin' must be in [0, 0.5), got {self.active_margin}")
        for name in ("stable_frames", "camera_retries"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"config '{name}' must be an integer >= 1, got {value!r}")
        if self.writing_hand not in ("right", "left"):
            raise ValueError(f"config 'writing_hand' must be 'right' or 'left', got {self.writing_hand!r}")
        if self.charset not in CHARSETS:
            raise ValueError(f"config 'charset' must be one of {sorted(CHARSETS)}, got {self.charset!r}")
        try:
            self.writing_poses = parse_keymap(self.writing_poses, writing=True)
            self.other_poses = parse_keymap(self.other_poses, writing=False)
        except ValueError as exc:
            raise ValueError(f"config pose map: {exc}") from None

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        known = {f.name: f for f in fields(cls)}
        unknown = sorted(set(data) - set(known))
        if unknown:
            raise ValueError(f"unknown config key(s): {', '.join(unknown)}")
        values = {}
        for key, value in data.items():
            kind = known[key].type
            if kind in (str, "str"):
                if not isinstance(value, str):
                    raise ValueError(f"config '{key}' must be text, got {value!r}")
                values[key] = value
                continue
            if kind in (bool, "bool"):
                if not isinstance(value, bool):
                    raise ValueError(f"config '{key}' must be true or false, got {value!r}")
                values[key] = value
                continue
            if kind in (dict, "dict"):
                if not isinstance(value, dict):
                    raise ValueError(f"config '{key}' must be an object, got {value!r}")
                values[key] = {**known[key].default_factory(), **value}   # override defaults entry by entry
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
