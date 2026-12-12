"""Virtual keyboard layouts: Thai Kedmanee and English QWERTY (report 3.7, figure 8).

Rows are taken from the report's virtual_keyboard.py. The Thai rows match the
Kedmanee layout key for key (the rarely used ฃ/ฅ keys are omitted, as in the report).
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass

EN = ("1234567890-=", "qwertyuiop[]", "asdfghjkl;'", "zxcvbnm,./")
EN_SHIFT = ("!@#$%^&*()_+", "QWERTYUIOP{}", 'ASDFGHJKL:"', "ZXCVBNM<>?")
TH = ("ๅ/-ภถุึคตจขช", "ๆไำพะัีรนยบล", "ฟหกดเ้่าสวง", "ผปแอิืทมใฝ")
TH_SHIFT = ("+๑๒๓๔ู฿๕๖๗๘๙", '๐"ฎฑธํ๊ณฯญฐ,', "ฤฆฏโฌ็๋ษศซ.", "()ฉฮฺ์?ฒฬฦ")

DOTTED_CIRCLE = "◌"
SARA_AM = "ำ"  # spacing, but drawn attached to the previous consonant


def is_combining(ch: str) -> bool:
    """Vowel/tone marks that need a base character to display (shown on a dotted circle)."""
    return unicodedata.category(ch) == "Mn" or ch == SARA_AM


def key_label(ch: str) -> str:
    return DOTTED_CIRCLE + ch if is_combining(ch) else ch


@dataclass
class KeyboardState:
    thai: bool = False     # starts English in every mode (play18 user request);
                           # the ไทย/EN button toggles Thai when wanted
    shift: bool = False

    def rows(self) -> tuple[str, ...]:
        if self.thai:
            return TH_SHIFT if self.shift else TH
        return EN_SHIFT if self.shift else EN

    def toggle_shift(self) -> None:
        self.shift = not self.shift

    def toggle_language(self) -> None:
        self.thai = not self.thai

    def after_type(self) -> None:
        """Shift applies to one character only (report: self.switch('shift') after typing)."""
        self.shift = False
