"""Hand poses and what they do in air mode.

A pose is the set of extended fingers, written in the fixed order
thumb, index, middle, ring, pinky and joined with '+' ("index+middle").
"fist" means no finger out, "open" means all five.

Actions:
    pen          the finger draws (writing hand only: index fingertip is the pen)
    rest         nothing
    key:<name>   hold a key while the pose is held (shift, ctrl, backspace, f5, a ...);
                 several keys with '+': key:ctrl+shift (for the '+' key itself use text:+)
    text:<chars> type the characters once when the pose starts
    lang         switch the written language English <-> Thai
    num          switch digit writing on / off
    fix          replace the last written character with the next best guess
    mouse:<b>    hold a mouse button (left, right, middle) while the pose is held

Besides finger sets there is the pose "pinch": thumb tip touching the index tip.

The defaults below are a starting point; every entry can be changed in the
config file ("left_poses" / "right_poses"). Mapping for the hand that does not
write is the same whichever hand that is ("other_poses" in the config).
"""
from __future__ import annotations

from .keys import is_valid_key

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
SIMPLE_ACTIONS = ("pen", "rest", "lang", "num", "fix")

# The hand that does NOT write: modifiers and editing keys, held as long as the pose.
OTHER_HAND_DEFAULT: dict[str, str] = {
    "open": "rest",
    "pinch": "mouse:right",
    "fist": "key:shift",
    "thumb": "key:ctrl",
    "thumb+pinky": "key:alt",
    "index": "key:space",
    "index+middle": "key:backspace",
    "index+middle+ring": "key:enter",
    "index+middle+ring+pinky": "key:tab",
    "index+pinky": "key:esc",
    "thumb+index+pinky": "key:delete",
    "pinky": "lang",
    "thumb+index": "num",
    "thumb+index+middle": "fix",
}

# The writing hand: index finger = pen; other poses type punctuation, but only
# when no unfinished letter is waiting (so pen-up poses between strokes are safe).
WRITING_HAND_DEFAULT: dict[str, str] = {
    "pinch": "mouse:left",                  # click (hold = drag) while not writing
    "index": "pen",
    "thumb+index": "pen",
    "open": "rest",
    "fist": "rest",
    "thumb": "rest",
    "index+middle+ring+pinky": "rest",      # too close to "open" to carry a character
    "index+middle": "text:.",
    "index+middle+ring": "text:,",
    "index+pinky": "text:?",
    "pinky": "text:!",
    "thumb+pinky": "text:-",
    "thumb+index+middle": "text:@",
    "thumb+index+pinky": "text:/",
    "middle+ring+pinky": "text:;",
}


def pose_name(extended: tuple[bool, bool, bool, bool, bool]) -> str:
    if not any(extended):
        return "fist"
    if all(extended):
        return "open"
    return "+".join(f for f, up in zip(FINGERS, extended) if up)


def canonical_pose(name: str) -> str:
    """Accept any finger order ("middle+index") and return the canonical spelling."""
    if name in ("fist", "open", "pinch"):
        return name
    parts = name.split("+")
    if not parts or any(p not in FINGERS for p in parts) or len(set(parts)) != len(parts):
        raise ValueError(f"unknown pose {name!r}: use fist, open, or fingers from "
                         f"{', '.join(FINGERS)} joined with '+'")
    return pose_name(tuple(f in parts for f in FINGERS))  # type: ignore[arg-type]


def validate_action(action: str, writing: bool) -> None:
    if action in SIMPLE_ACTIONS:
        if action == "pen" and not writing:
            raise ValueError("'pen' can only be used by the writing hand")
        return
    kind, sep, arg = action.partition(":")
    if sep and kind == "key" and arg and all(is_valid_key(k) for k in action_keys(action)):
        return
    if sep and kind == "text" and arg:
        return
    if sep and kind == "mouse" and arg in ("left", "right", "middle"):
        return
    raise ValueError(f"unknown action {action!r}: use {', '.join(SIMPLE_ACTIONS)}, "
                     f"key:<name>, mouse:<button> or text:<characters>")


def action_keys(action: str) -> list[str]:
    """Keys held by a key:... action, in press order."""
    arg = action[4:]
    return [arg] if len(arg) == 1 else arg.split("+")


def parse_keymap(raw: dict, writing: bool) -> dict[str, str]:
    if not isinstance(raw, dict):
        raise ValueError("a pose map must be a JSON object of pose -> action")
    out: dict[str, str] = {}
    for pose, action in raw.items():
        if not isinstance(action, str):
            raise ValueError(f"action for {pose!r} must be a string")
        validate_action(action, writing)
        out[canonical_pose(pose)] = action
    return out
