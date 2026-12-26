"""One spelling per Sorani letter, for models trained since the data-centric study.

Sorani text on the web writes the vowel ە in two ways: as its own letter, or as
Arabic heh with a zero-width non-joiner, a habit of older keyboards. XLM-R reads
the non-joiner as a space, so both spellings of one word share no subword.

The rules change spelling, never words, and map a token to exactly one token.
Frozen releases keep the published text; this runs when a model reads it.
"""

from __future__ import annotations

import re
import unicodedata

ZWNJ = "\u200c"
LETTERS = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ھ": "ه"})
# Direction marks, joiners and byte-order marks carry no letter.
INVISIBLE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]")


def normalize_sorani(token: str) -> str:
    """A final ه is read as ە, except after ا, where Sorani has a real h."""
    text = unicodedata.normalize("NFC", token).translate(LETTERS)
    text = text.replace("ه" + ZWNJ, "ە")
    text = INVISIBLE.sub("", text)
    if len(text) > 1:
        text = text.replace("ـ", "")
    text = re.sub(r"(?<=[^\W\d_])(?<!ا)ه$", "ە", text)
    return text or token  # A token of invisible characters must keep its place.
