"""Reliable Unicode (Thai) typing on Linux/X11.

Why: pynput types characters that are missing from the active keymap by
borrowing a keycode, but the receiving app often decodes the key with its
previous mapping. Measured in this project (Xvfb + Openbox + Tk): typing
"สวัสดี" produced "สววสดี", and with a us,th layout pynput produced Latin
letters because it does not switch XKB groups (see TEST_REPORT.md).

How: map the character's keysym onto a spare keycode, flush and wait for
clients to receive the MappingNotify, send press/release through XTest, wait
again, then restore. Two spare keycodes alternate so a slow client still sees
the right mapping for the key it is decoding.

The X keyboard mapping outlives the process, so borrowed keycodes must be given
back: close() does that and is registered with atexit (nothing else calls it).
A keymap this typer wrote to and never got back is recognised by _borrowed()
and taken again, so a killed run cannot slowly drain a long-lived X server of
spare keycodes (which once made the Thai GUI tests fail with "no spare X
keycodes to borrow").

Only used on Linux; Windows (SendInput KEYEVENTF_UNICODE) and macOS (Quartz
unicode string) type Unicode directly and need no keymap tricks.
"""
from __future__ import annotations

import atexit
import time


class X11UnicodeTyper:
    def __init__(self, settle: float = 0.03):
        from Xlib import X, XK, display
        from Xlib.ext import xtest
        self._X, self._XK, self._xtest = X, XK, xtest
        self.d = display.Display()
        if not self.d.has_extension("XTEST"):
            raise RuntimeError("X server has no XTEST extension")
        self.settle = settle
        self._spare = self._find_spare_keycodes(2)
        self._next = 0
        self._closed = False
        atexit.register(self.close)

    @staticmethod
    def _borrowed(syms) -> bool:
        """True for a keycode this typer wrote to earlier and never got back: one
        direct-Unicode keysym in all four slots, which a real keymap never has."""
        return len(syms) >= 4 and len(set(syms[:4])) == 1 and syms[0] >= 0x01000000

    def _find_spare_keycodes(self, n: int) -> list[int]:
        lo, hi = self.d.display.info.min_keycode, self.d.display.info.max_keycode
        mapping = self.d.get_keyboard_mapping(lo, hi - lo + 1)
        spare = [lo + i for i, syms in enumerate(mapping)
                 if not any(syms) or self._borrowed(syms)]
        if len(spare) < n:
            raise RuntimeError("no spare X keycodes to borrow")
        return spare[-n:]

    @staticmethod
    def keysym_for(ch: str) -> int:
        """X keysym for a character: Latin-1 directly, others as 0x01000000 + code point."""
        cp = ord(ch)
        return cp if 0x20 <= cp <= 0x7E or 0xA0 <= cp <= 0xFF else 0x01000000 + cp

    def _set(self, keycode: int, keysym: int) -> None:
        self.d.change_keyboard_mapping(keycode, [(keysym,) * 4])
        self.d.sync()

    def type_char(self, ch: str) -> None:
        keycode = self._spare[self._next]
        self._next = (self._next + 1) % len(self._spare)
        self._set(keycode, self.keysym_for(ch))
        time.sleep(self.settle)                          # let clients process MappingNotify
        self._xtest.fake_input(self.d, self._X.KeyPress, keycode)
        self._xtest.fake_input(self.d, self._X.KeyRelease, keycode)
        self.d.sync()
        time.sleep(self.settle)                          # let the client decode before we remap

    def type_text(self, text: str) -> None:
        for ch in text:
            self.type_char(ch)

    def close(self) -> None:
        """Give the borrowed keycodes back. Idempotent: atexit calls it too."""
        if self._closed:
            return
        self._closed = True
        for kc in self._spare:
            self._set(kc, 0)
        self.d.close()
