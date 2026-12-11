"""Tunable thresholds. Defaults follow tables 6-7 of the project report."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .air_keymap import OTHER_HAND_DEFAULT, WRITING_HAND_DEFAULT, parse_keymap
from .charsets import CHARSETS
from .game_keymap import (GAME_LEFT_DEFAULT, GAME_RIGHT_DEFAULT, PAD_LEFT_DEFAULT,
                          PAD_RIGHT_DEFAULT, parse_fingers, parse_map, validate_game_action)
from .keys import is_valid_key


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
    pose_hold: float = 0.3       # seconds a pose must be held before its key goes down
    commit_gap: float = 1.2      # seconds without ink before a written letter is recognised
    head_range_x: float = 0.15   # head turn (nose offset in face widths) that reaches the screen's side
    head_range_y: float = 0.10   # head nod that reaches the screen's top / bottom
    wink_ratio: float = 0.6      # eye below this share of its own open level = closed
    wink_open: float = 0.8       # ... while the other eye stays above this share = a wink
    wink_hold: float = 0.35      # seconds a wink must last to click (air mode)
    thumb_out: float = 0.6       # thumb tip to middle-finger knuckle / palm width above this = thumb out
    min_ink: float = 0.03        # letters smaller than this share of the image height are ignored
    writing_hand: str = "right"  # "right" or "left"
    swap_hands: bool = False     # set true if the camera image is already mirrored
    charset: str = "en"          # language written at start: en, th or num
    writing_poses: dict = field(default_factory=lambda: dict(WRITING_HAND_DEFAULT))
    other_poses: dict = field(default_factory=lambda: dict(OTHER_HAND_DEFAULT))
    # --- game / gamepad modes (user-requested extension) ---
    # look: yaw is a gamepad stick (rate control, not follow-then-saturate): inside
    # look_deadzone the view does not move (room to correct aim), past it the view keeps
    # turning at a speed weighted by the deflection (expo curve), like holding a stick
    # tilted, proportionally across the whole usable head range; turning fully around is
    # repeated pushes (lean, return to centre, lean again). Pitch is bounded in
    # Minecraft, so it follows instead (see look_pitch_follow).
    # Head turn is in face widths (head.head_angles); measured on a real face:
    # ~0.013 fw per degree left/right, ~0.0046 up/down.
    look_range: float = 0.85     # head turn (face widths, ~65 deg) where the yaw rate peaks.
                                 # Widened twice (0.28 -> 0.55 -> 0.85): measured leans run
                                 # p50 0.08 / p90 0.34 fw, so the response must stay
                                 # proportional across the whole usable range instead of
                                 # saturating - "small grid" (play10/play11, user verdict)
    look_range_y: float = 0.30   # nod deflection (face widths, eye-based pitch measure)
                                 # where the pitch follow reaches its travel limit;
                                 # measured eye pitch spans ~0.5 fw over a full nod
    look_deadzone: float = 0.12   # yaw safe zone (face widths, ~9 deg): inside it the view
                                  # never turns, leaving room for error and course
                                  # correction; rest jitter is ~0.01 fw
    look_deadzone_y: float = 0.04  # pitch safe zone (eye-based fw, ~7 deg): pitch fw-per-
                                  # degree is ~2.4x smaller than yaw, so a shared deadband
                                  # would leave pitch dead for ordinary small nods
    look_speed: float = 180.0    # mouse pixels per second of yaw turning at full deflection
                                 # (a ~65 deg lean; ~110 deg/s at the user's 100% MC sens).
                                 # Typical leans land at 20-50 px/s - continuous motion,
                                 # not 1px pulses (play12: at 120 with curve 1.2 the p90
                                 # lean produced only ~13 px/s, which feels sequential)
    look_curve: float = 1.0      # yaw deflection weighting: linear - the wide range itself
                                 # spreads the response; expo weighting starved typical
                                 # leans down to pulse territory (play12)
    look_pitch_follow: float = 90.0    # pitch is bounded, so it FOLLOWS instead of rate:
                                 # px of view pitch at full nod deflection (~55 deg at the
                                 # user's sens, kept clear of Minecraft's ±89.89 deg clamp
                                 # where yaw turns into spin-around-your-feet). A held nod
                                 # holds the view there and stops (play8, play9)
    look_recenter: float = 0.95  # past this yaw the centre chases the head - see
                                 # LOOK_RECENTRE_CHASE. Default sits past the valid-range
                                 # freeze (0.85 fw), so by default turning is repeated
                                 # pushes (lean, return, lean) and the chase is inert;
                                 # lower it (with look_range) only for a narrower grid
    look_invert_y: bool = False
    walk_deadzone: float = 0.35  # left hand offset from its rest place (face widths) before walking
    walk_range: float = 1.0      # (game mode) hand offset that counts as a full push
    stick_deadzone: float = 0.05 # gamepad: thumb offset (palm widths) that does nothing
    stick_range: float = 0.22    # gamepad: thumb offset that gives a full stick
    trigger_range: float = 70.0  # gamepad: extra index bend (degrees) beyond rest for a full trigger
    walk_keys: str = "wasd"      # forward, left, back, right (AZERTY: "zqsd")
    sprint_key: str = "ctrl"
    sneak_key: str = "shift"
    game_left_poses: dict = field(default_factory=lambda: dict(GAME_LEFT_DEFAULT))
    game_right_poses: dict = field(default_factory=lambda: dict(GAME_RIGHT_DEFAULT))
    pad_left_fingers: dict = field(default_factory=lambda: dict(PAD_LEFT_DEFAULT))
    pad_right_fingers: dict = field(default_factory=lambda: dict(PAD_RIGHT_DEFAULT))
    gamepad_players: int = 1     # gamepad mode: how many people get their own pad
                                 # (1..4; each extra person needs their face + both hands
                                 # detected, assigned by proximity/side - see detector)
    gamepad_output: str = "virtual"   # "virtual" = vgamepad Xbox 360 pads on this PC;
                                 # "bluetooth" = this PC advertises HID gamepad(s) over
                                 # Bluetooth for phones/tablets to connect to (Linux,
                                 # experimental - see btpad.py)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        positive = ("pinch", "ear", "mar", "gain", "scroll_step", "min_cutoff", "d_cutoff",
                    "commit_gap", "thumb_out", "min_ink", "look_speed", "look_range",
                    "look_range_y", "look_recenter", "look_pitch_follow",
                    "look_curve", "walk_deadzone", "walk_range", "head_range_x", "head_range_y",
                    "wink_ratio", "wink_open", "stick_range", "trigger_range")
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"config '{name}' must be > 0, got {getattr(self, name)}")
        for name in ("hold_blink", "hold_toggle", "hold_drag", "beta", "pose_hold",
                     "look_deadzone", "look_deadzone_y", "wink_hold", "stick_deadzone"):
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
        if isinstance(self.gamepad_players, bool) or not isinstance(self.gamepad_players, int) \
                or not 1 <= self.gamepad_players <= 4:
            raise ValueError("config 'gamepad_players' must be an integer in 1..4")
        if self.gamepad_output not in ("virtual", "bluetooth"):
            raise ValueError("config 'gamepad_output' must be 'virtual' or 'bluetooth'")
        if self.look_deadzone >= self.look_range or self.look_deadzone_y >= self.look_range_y:
            raise ValueError("config 'look_deadzone'/'look_deadzone_y' must be smaller than "
                             "'look_range'/'look_range_y'")
        if self.look_recenter <= self.look_range:
            raise ValueError("config 'look_recenter' must be past 'look_range' (the centre "
                             "only chases once the turn rate is already at full deflection)")
        if self.wink_ratio >= self.wink_open:
            raise ValueError("config 'wink_ratio' must be smaller than 'wink_open'")
        if self.stick_deadzone >= self.stick_range:
            raise ValueError("config 'stick_deadzone' must be smaller than 'stick_range'")
        if self.walk_deadzone >= self.walk_range:
            raise ValueError("config 'walk_deadzone' must be smaller than 'walk_range'")
        if len(self.walk_keys) != 4 or not all(is_valid_key(k) for k in self.walk_keys):
            raise ValueError(f"config 'walk_keys' must be 4 keys (forward, left, back, right), "
                             f"got {self.walk_keys!r}")
        for name in ("sprint_key", "sneak_key"):
            if not is_valid_key(getattr(self, name)):
                raise ValueError(f"config '{name}': unknown key {getattr(self, name)!r}")
        try:
            self.writing_poses = parse_keymap(self.writing_poses, writing=True)
            self.other_poses = parse_keymap(self.other_poses, writing=False)
            self.game_left_poses = parse_map(self.game_left_poses, validate_game_action)
            self.game_right_poses = parse_map(self.game_right_poses, validate_game_action)
            self.pad_left_fingers = parse_fingers(self.pad_left_fingers)
            self.pad_right_fingers = parse_fingers(self.pad_right_fingers)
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
