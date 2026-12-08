"""Pose maps for game mode (keyboard + mouse) and gamepad mode.

Pose names are the same as in air mode (air_keymap.py): extended fingers in the
order thumb, index, middle, ring, pinky joined with '+', or "fist" / "open".

Game mode actions:
    rest              nothing (stand still / do nothing)
    walk              this hand is a joystick: move it up/down/left/right from where
                      the pose started -> W/S/A/D held
    sprint            walk, with the sprint key (ctrl) held as well
    sneak             walk, with the sneak key (shift) held as well
    key:<k>[+<k>...]  hold keys while the pose is held (jump = key:space)
    tap:<k>           press and release once when the pose starts (inventory = tap:e)
    mouse:<button>    hold a mouse button: left, right or middle
    scroll:up|down    one scroll step when the pose starts (hotbar slot)

Gamepad mode actions:
    rest, stick (this hand is the left stick), sprint (stick + left-stick click),
    pad:<button>[+<button>...] hold buttons; buttons are a b x y lb rb lt rt ls rs
    back start guide up down left right (lt/rt are the analogue triggers, fully pressed).

Minecraft Java key bindings (EaglercraftX, mcraft.fun) are assumed: WASD, space jump,
shift sneak, ctrl sprint, E inventory, Q drop, F5 camera, left/right mouse.
Every entry can be overridden in the config file (game_left_poses, ...).
"""
from __future__ import annotations

from .air_keymap import action_keys, canonical_pose
from .keys import is_valid_key

MOUSE_BUTTONS = ("left", "right", "middle")
PAD_BUTTONS = ("a", "b", "x", "y", "lb", "rb", "lt", "rt", "ls", "rs", "back", "start",
               "guide", "up", "down", "left", "right")

# --- game mode (keyboard + mouse) -------------------------------------------------
GAME_LEFT_DEFAULT: dict[str, str] = {        # movement + menus ("left hand on WASD")
    "open": "walk",
    "index+middle": "sprint",
    "fist": "rest",
    "thumb": "tap:e",                        # inventory
    "pinky": "tap:f5",                       # camera view
    "thumb+pinky": "tap:esc",                # pause menu
    "index": "sneak",                        # walk while sneaking
    "index+pinky": "tap:t",                  # chat
}
GAME_RIGHT_DEFAULT: dict[str, str] = {       # actions ("right hand on the mouse")
    "open": "rest",
    "fist": "mouse:left",                    # attack / break block (held = keep mining)
    "index": "mouse:right",                  # use / place block
    "index+middle": "key:space",             # jump
    "thumb": "key:shift",                    # sneak
    "pinky": "tap:q",                        # drop item
    "index+pinky": "scroll:down",            # next hotbar slot
    "thumb+index": "scroll:up",              # previous hotbar slot
    "thumb+pinky": "mouse:middle",           # pick block
}

# --- gamepad mode ------------------------------------------------------------------
PAD_LEFT_DEFAULT: dict[str, str] = {
    "open": "stick",
    "index+middle": "sprint",
    "fist": "rest",
    "thumb": "pad:y",
    "pinky": "pad:back",
    "thumb+pinky": "pad:start",
    "index": "pad:lb",
    "index+pinky": "pad:up",
}
PAD_RIGHT_DEFAULT: dict[str, str] = {
    "open": "rest",
    "fist": "pad:rt",
    "index": "pad:lt",
    "index+middle": "pad:a",
    "thumb": "pad:rs",
    "pinky": "pad:b",
    "index+pinky": "pad:rb",
    "thumb+index": "pad:x",
    "thumb+pinky": "pad:down",
}

GAME_SIMPLE = ("rest", "walk", "sprint", "sneak")
PAD_SIMPLE = ("rest", "stick", "sprint")


def pad_buttons(action: str) -> list[str]:
    return action[4:].split("+")


def validate_game_action(action: str) -> None:
    if action in GAME_SIMPLE:
        return
    kind, sep, arg = action.partition(":")
    ok = bool(sep and arg) and (
        (kind == "key" and all(is_valid_key(k) for k in action_keys(action)))
        or (kind == "tap" and is_valid_key(arg))
        or (kind == "mouse" and arg in MOUSE_BUTTONS)
        or (kind == "scroll" and arg in ("up", "down")))
    if not ok:
        raise ValueError(f"unknown game action {action!r}: use {', '.join(GAME_SIMPLE)}, "
                         "key:<k>, tap:<k>, mouse:left|right|middle or scroll:up|down")


def validate_pad_action(action: str) -> None:
    if action in PAD_SIMPLE:
        return
    if action.startswith("pad:") and action[4:] and all(b in PAD_BUTTONS for b in pad_buttons(action)):
        return
    raise ValueError(f"unknown gamepad action {action!r}: use {', '.join(PAD_SIMPLE)} or "
                     f"pad:<button> with buttons {' '.join(PAD_BUTTONS)}")


def parse_map(raw: dict, validate) -> dict[str, str]:
    if not isinstance(raw, dict):
        raise ValueError("a pose map must be a JSON object of pose -> action")
    out: dict[str, str] = {}
    for pose, action in raw.items():
        if not isinstance(action, str):
            raise ValueError(f"action for {pose!r} must be a string")
        validate(action)
        out[canonical_pose(pose)] = action
    return out
