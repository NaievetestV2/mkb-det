"""Key names understood by every backend (they follow pynput.keyboard.Key)."""
from __future__ import annotations

MODIFIERS = ("shift", "ctrl", "alt", "cmd")      # cmd = Windows key / Command key
KEY_NAMES = frozenset(MODIFIERS + (
    "space", "backspace", "enter", "tab", "esc", "delete", "insert", "home", "end",
    "page_up", "page_down", "up", "down", "left", "right", "caps_lock", "menu",
    *(f"f{i}" for i in range(1, 13))))


def is_valid_key(key: str) -> bool:
    """A named key, or one printable character (pressed as that key)."""
    return key in KEY_NAMES or (len(key) == 1 and key.isprintable() and not key.isspace())
