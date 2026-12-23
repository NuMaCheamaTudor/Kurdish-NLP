"""Rule-based Sorani (Arabic script) -> Hawar-style Latin approximation.

Used only as a training-time view of Sorani text for cross-dialect transfer.
It is lossy by design: the unwritten short vowel "i" is not restored, and
ر/ڕ and ل/ڵ merge. It converts script, not dialect; output is not Kurmanji.
"""

from __future__ import annotations

import unicodedata

PLAIN = {
    "ا": "a", "ب": "b", "پ": "p", "ت": "t", "ج": "c", "چ": "ç", "ح": "h",
    "خ": "x", "د": "d", "ر": "r", "ڕ": "r", "ز": "z", "ژ": "j", "س": "s",
    "ش": "ş", "ع": "'", "غ": "x", "ف": "f", "ڤ": "v", "ق": "q", "ک": "k",
    "ك": "k", "گ": "g", "ل": "l", "ڵ": "l", "م": "m", "ن": "n", "ۆ": "o",
    "ه": "h", "ھ": "h", "ە": "e", "ێ": "ê", "ئ": "", "ء": "", "أ": "e",
    "إ": "i", "آ": "a", "ة": "e", "ث": "s", "ذ": "z", "ص": "s", "ض": "z",
    "ط": "t", "ظ": "z", "،": ",", "؛": ";", "؟": "?", "ـ": "", "\u200c": "",
    "\u200d": "",
}  # fmt: skip
VOWELS = frozenset("اۆەێ")
YEH, WAW = frozenset("یيى"), frozenset("و")


def _vowel(word: str, i: int) -> bool:
    return 0 <= i < len(word) and word[i] in VOWELS


def romanize(word: str) -> str:
    out, i = [], 0
    while i < len(word):
        char = word[i]
        if char in WAW:
            if word[i + 1 : i + 2] == "و":
                out.append("û")
                i += 2
                continue
            glide = _vowel(word, i + 1) or _vowel(word, i - 1)
            out.append("û" if word == "و" else "w" if glide else "u")
        elif char in YEH:
            out.append("y" if _vowel(word, i + 1) or _vowel(word, i - 1) else "î")
        elif char in PLAIN:
            out.append(PLAIN[char])
        elif char.isdecimal():
            out.append(str(unicodedata.decimal(char)))
        elif not unicodedata.combining(char):
            out.append(char)
        i += 1
    # An all-diacritic token must keep a visible form so labels stay aligned.
    return "".join(out) or word
