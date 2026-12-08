"""Characters that can be written in the air, per character set.

'en' is lower case only: upper case comes from holding the Shift pose with the
other hand while writing, so o/O, c/C, s/S... are never confused with each other.
Digits have their own set so 0/o, 1/l, 5/s, 2/z do not compete.

'th' holds the 42 consonants in use (obsolete ฃ ฅ and rare ๅ ฦ are left out:
they were mostly misread as ข ค า ฤ), the vowels that are written as separate glyphs,
the above/below vowels, tone marks and other marks. A mark typed after a
consonant combines with it exactly as on a normal Thai keyboard.
"""
from __future__ import annotations

EN = "abcdefghijklmnopqrstuvwxyz"
NUM = "0123456789"
TH_CONSONANTS = "กขคฆงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮ"
TH_VOWELS = "ะาำเแโใไฤ" + "ิีึืุู" + "ั"
TH_MARKS = "่้๊๋็์ฯๆ"
TH = TH_CONSONANTS + TH_VOWELS + TH_MARKS

CHARSETS: dict[str, str] = {"en": EN, "th": TH, "num": NUM}
LANGUAGES = ("en", "th")          # what the language-toggle pose switches between
