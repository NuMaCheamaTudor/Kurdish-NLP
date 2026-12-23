"""Rule-based word segmentation of raw text with code point offsets.

The corpora ship pre-tokenized. These rules approximate their shared convention:
punctuation stands alone, while marks and joiners inside a word stay inside it.
UD multiword tokens are not split, so raw-text Kurmanji POS input can differ
slightly from the gold segmentation used in evaluation.
"""

from __future__ import annotations

import unicodedata

ZERO_WIDTH = "\u200c\u200d"  # Spelling joiners used inside Kurdish words.
INVISIBLE = (
    "\u200b\u200e\u200f\ufeff\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
)
WORD_JOINERS = "'\u2019-"
NUMBER_JOINERS = ".,:/\u066b\u066c"


def _kind(char: str) -> str:
    if char in ZERO_WIDTH:
        return "word"
    if char.isspace() or char in INVISIBLE:
        return "space"
    return "word" if unicodedata.category(char)[0] in "LMN" else "symbol"


def segment(text: str) -> list[tuple[int, int]]:
    """(start, end) of every token; offsets index Unicode code points."""
    kinds = [_kind(c) for c in text]
    spans, i = [], 0
    while i < len(text):
        if kinds[i] == "space":
            i += 1
            continue
        start = i
        i += 1
        if kinds[start] == "symbol":
            # Repeated marks such as "..." or "--" are one token.
            while i < len(text) and text[i] == text[start]:
                i += 1
            spans.append((start, i))
            continue
        while i < len(text):
            if kinds[i] == "word":
                i += 1
                continue
            inside = i + 1 < len(text) and kinds[i + 1] == "word"
            numeric = inside and text[i - 1].isdigit() and text[i + 1].isdigit()
            if (inside and text[i] in WORD_JOINERS) or (
                numeric and text[i] in NUMBER_JOINERS
            ):
                i += 2
                continue
            break
        if any(c not in ZERO_WIDTH for c in text[start:i]):
            spans.append((start, i))
    return spans
