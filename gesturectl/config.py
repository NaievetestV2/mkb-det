"""Tunable thresholds. Defaults follow tables 6-7 of the project report."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .air_keymap import OTHER_HAND_DEFAULT, WRITING_HAND_DEFAULT, parse_keymap
from .charsets import CHARSETS
from .game_keymap import (GAME_LEFT_DEFAULT, GAME_RIGHT_DEFAULT, PAD_LEFT_DEFAULT,
                          PAD_RIGHT_DEFAULT, parse_fingers, parse_map, validate_game_action)
from .keys import MODIFIERS, is_valid_key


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
    # Split air mode (default): one hand is the mouse hand, the other writes.
    # air_legacy=True restores the old mixed-hand air behaviour exactly (no
    # split, no face wheel). In split mode the mouse hand defaults to the side
    # opposite writing_hand; if both name the same side, writing_hand wins and
    # the mouse hand falls back to the opposite side.
    air_legacy: bool = False
    air_mouse_hand: str = "left"  # split mode: "left" or "right" (mouse hand)
    air_hand_cursor: bool = True  # split mode: the mouse HAND drives the cursor
                                  # (index knuckle, hand-mode mapping) and its
                                  # pinch clicks; the face only runs the wheel.
                                  # False = face (HeadMouse) steers the cursor
                                  # in split mode, as before
    # Face wheel keys (split mode), selected left-to-right by head yaw. Never
    # modifiers: ctrl/alt/shift/cmd are rejected in validate() - the face is
    # too faulty to be trusted holding a modifier down (user's rule).
    face_wheel_keys: list[str] = field(default_factory=lambda: [
        "tab", "esc", "delete", "backspace", "f5", "home", "end"])
    wheel_hold: float = 0.45          # seconds wink + open mouth must be held to arm the wheel
    wheel_confirm_hold: float = 0.35  # seconds the swapped-eye wink must be held to tap a key
    swap_hands: bool = False     # set true if the camera image is already mirrored
    preview_always_on_top: bool = False  # keep the camera preview window above other windows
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
    look_range_y: float = 0.22   # nod deflection (face widths, eye-based pitch measure)
                                 # where the pitch follow reaches its travel limit;
                                 # measured eye pitch spans ~0.5 fw over a full nod, and a
                                 # natural working down-nod is ~+0.18 fw (live_play14), so
                                 # 0.22 puts an ordinary nod near full travel
    look_deadzone: float = 0.12   # yaw safe zone (face widths, ~9 deg): inside it the view
                                  # never turns, leaving room for error and course
                                  # correction; rest jitter is ~0.01 fw
    look_deadzone_y: float = 0.03  # pitch safe zone (eye-based fw, ~6 deg): pitch fw-per-
                                  # degree is ~2.4x smaller than yaw, so a shared deadband
                                  # would leave pitch dead for ordinary small nods
    look_speed: float = 279.0    # mouse pixels per second of yaw turning at full deflection
                                 # (a ~65 deg lean; ~42 deg/s at the user's true MC sens;
                                 # 260 -> 276 -> 279 per play15-live verdicts: "+6% might
                                 # be perfect", then "+1% more" - final micro-trim)
                                 # 0.15 deg/px, options.txt mouseSensitivity 0.5).
                                 # Until play14-live these px were DELIVERED through
                                 # pynput's X11 absolute warp, which pointer-lock
                                 # warp-back multiplied ~3-5x (measured: 120 px commanded
                                 # turned the view ~70-90 deg via pynput vs ~15 deg via a
                                 # uinput relative device) - that amplification was the
                                 # felt "too far and too fast", and it also faked the
                                 # play7 "100% MC sensitivity" reading. Delivery is now
                                 # uinput on Linux (output.UInputRelativeMover), so px
                                 # here are true pixels again; typical leans land at
                                 # 20-60 px/s - continuous, not 1px pulses (play12)
    look_curve: float = 1.4      # yaw deflection weighting: mild expo so corrections just
                                 # past the deadband creep while a deliberate lean still
                                 # reaches full rate (play14; linear 1.0 at speed 180 was
                                 # measured too fast live)
    look_pitch_follow: float = 200.0   # pitch is bounded, so it FOLLOWS instead of rate:
                                 # px of view pitch at full nod deflection (~30 deg at the
                                 # true 0.15 deg/px sens, kept clear of Minecraft's
                                 # ±89.89 deg clamp where yaw turns into
                                 # spin-around-your-feet; the old 90 px budget was
                                 # amplified ~4x by the pynput delivery path, acting
                                 # like ~360 px). A held nod holds the view there and
                                 # stops (play8, play9)
    look_recenter: float = 0.95  # past this yaw the centre chases the head - see
                                 # LOOK_RECENTRE_CHASE. Default sits past the valid-range
                                 # freeze (0.85 fw), so by default turning is repeated
                                 # pushes (lean, return, lean) and the chase is inert;
                                 # lower it (with look_range) only for a narrower grid
    look_invert_y: bool = False
    walk_deadzone: float = 0.35  # left hand offset from its rest place (face widths) before walking
    walk_range: float = 1.0      # (game mode) hand offset that counts as a full push
    stick_deadzone: float = 0.06 # gamepad: thumb offset (hand sizes) that does nothing.
                                 # Real recordings: palm-frame jitter is ~0.06 hand sizes
                                 # per frame raw, ~0.03 after the offset EMA, so 0.06 sits
                                 # above smoothed jitter without eating small pushes
                                 # (was 0.08 with the 0.35 EMA; gay.jsonl live retune)
    stick_range: float = 0.18    # gamepad: thumb offset that gives a full stick. Was 0.30
                                 # (play20 measured travel 0.35-0.45) - but live that made
                                 # corners unreachable: the drag runs the hand out of frame
                                 # before full deflection ("by the time u reach the spot
                                 # the tracking disappears", gay2). 0.18 saturates with a
                                 # short thumb travel; gay replay: down-corner coverage
                                 # x5, rest drift ~0.05. Raise toward 0.22 if too twitchy.
    trigger_range: float = 20.0  # gamepad: extra MIDDLE bend (degrees) beyond grip rest for a
                                 # full trigger (plus PAD_TRIGGER_DEAD). Was 70: a gripped
                                 # middle finger is already near its curl limit and squeezing
                                 # adds only ~15-35 deg, so triggers stuck at ~0.1-0.3 and
                                 # games' trigger deadzones ate them (play18 user report)
    walk_keys: str = "wasd"      # forward, left, back, right (AZERTY: "zqsd")
    sprint_key: str = "ctrl"
    sneak_key: str = "shift"
    game_left_poses: dict = field(default_factory=lambda: dict(GAME_LEFT_DEFAULT))
    game_right_poses: dict = field(default_factory=lambda: dict(GAME_RIGHT_DEFAULT))
    pad_left_fingers: dict = field(default_factory=lambda: dict(PAD_LEFT_DEFAULT))
    pad_right_fingers: dict = field(default_factory=lambda: dict(PAD_RIGHT_DEFAULT))
    pad_pinch_buttons: bool = False  # gamepad face buttons/D-pad: False = reach-press
                                     # (thumb leaves the stick, lands still in a button
                                     # quadrant, held while there); True = legacy pinch
                                     # (thumb-to-extended-fingertip). Pinch measured ~0
                                     # recall on guided takes (lab4) - kept for legacy.
    # NOTE: player count and Bluetooth output are LAUNCH options (--players /
    # --bluetooth in main.py), not config - asked for explicitly (play13+).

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
                     "look_deadzone", "look_deadzone_y", "wink_hold", "stick_deadzone",
                     "wheel_hold", "wheel_confirm_hold"):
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
        if self.air_mouse_hand not in ("right", "left"):
            raise ValueError(f"config 'air_mouse_hand' must be 'right' or 'left', got {self.air_mouse_hand!r}")
        wheel_keys = self.face_wheel_keys
        if (not isinstance(wheel_keys, (list, tuple)) or not wheel_keys
                or not all(isinstance(k, str) for k in wheel_keys)):
            raise ValueError(f"config 'face_wheel_keys' must be a non-empty list of key names, "
                             f"got {wheel_keys!r}")
        modifiers = [k for k in wheel_keys if k in MODIFIERS]
        if modifiers:
            raise ValueError(f"config 'face_wheel_keys': modifier(s) {modifiers} are not allowed on "
                             f"the face wheel (ctrl/alt/shift/cmd stay on the hands - the face is "
                             f"too faulty to hold them)")
        unknown = [k for k in wheel_keys if not is_valid_key(k)]
        if unknown:
            raise ValueError(f"config 'face_wheel_keys': unknown key(s) {unknown}")
        if len(set(wheel_keys)) != len(wheel_keys):
            raise ValueError(f"config 'face_wheel_keys': duplicate key(s) in {list(wheel_keys)!r}")
        self.face_wheel_keys = list(wheel_keys)
        if self.charset not in CHARSETS:
            raise ValueError(f"config 'charset' must be one of {sorted(CHARSETS)}, got {self.charset!r}")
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
            if kind in (list, "list", "list[str]"):
                if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                    raise ValueError(f"config '{key}' must be a list of strings, got {value!r}")
                values[key] = list(value)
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
