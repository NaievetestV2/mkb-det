"""Pose maps for game mode (keyboard + mouse) and gamepad mode.

Pose names are the same as in air mode (air_keymap.py): extended fingers in the
order thumb, index, middle, ring, pinky joined with '+', or "fist" / "open".

Game mode actions:
    rest              nothing (stand still / do nothing)
    walk              this hand is a joystick: move it up/down/left/right from its
                      rest place (learnt when it first appears) -> W/S/A/D held.
                      Left-hand poses not in the map also walk.
    sprint            walk, with the sprint key (ctrl) held as well
    sneak             walk, with the sneak key (shift) held as well
    key:<k>[+<k>...]  hold keys while the pose is held (jump = key:space)
    tap:<k>           press and release once when the pose starts (inventory = tap:e)
    mouse:<button>    hold a mouse button: left, right or middle
    scroll:up|down    one scroll step when the pose starts (hotbar slot)

Gamepad mode ("imaginary controller", game_control.GamepadControl): thumbs are the
sticks, bending the index finger presses the trigger; lifting a finger off the grip
presses a button: pad_left_fingers / pad_right_fingers map index (straightened),
middle, ring, pinky and open (whole hand open) to buttons a b x y lb rb lt rt ls rs
back start guide up down left right.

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
    "fist": "sprint",
    "thumb+middle": "tap:e",                 # inventory (composed pose: bare thumb fired
                                             # whenever a fist formed/opened - play15)
    "pinky": "tap:f5",                       # camera view
    "thumb+pinky": "tap:esc",                # pause menu
    "index+middle": "tap:esc",               # pause menu (easy V-sign alternative, play15)
    "index": "sneak",                        # walk while sneaking
    "index+pinky": "tap:t",                  # chat
    "middle+ring": "gui",                    # toggle GUI cursor mode (head = pointer)
    "thumb+index": "keyboard",               # toggle on-screen keyboard popup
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

# --- gamepad mode: finger lifted off the imaginary grip -> button -------------------
PAD_FINGERS = ("index", "middle", "ring", "pinky", "open")
PAD_LEFT_DEFAULT: dict[str, str] = {"index": "lb", "middle": "x", "pinky": "y", "open": "back"}
PAD_RIGHT_DEFAULT: dict[str, str] = {"index": "rb", "middle": "a", "pinky": "b", "open": "start"}

GAME_SIMPLE = ("rest", "walk", "sprint", "sneak", "gui", "keyboard")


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


def parse_fingers(raw: dict) -> dict[str, str]:
    if not isinstance(raw, dict):
        raise ValueError("a finger map must be a JSON object of finger -> button")
    for finger, button in raw.items():
        if finger not in PAD_FINGERS:
            raise ValueError(f"unknown finger {finger!r}: use {', '.join(PAD_FINGERS)}")
        if button not in PAD_BUTTONS:
            raise ValueError(f"unknown button {button!r}: use {' '.join(PAD_BUTTONS)}")
    return dict(raw)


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
