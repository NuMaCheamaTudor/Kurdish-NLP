"""Deterministic text keys used for deduplication, grouping and benchmark checks.

Two equality keys are used:

``exact``
    SHA-256 of :func:`~kurdish_nlp.langid.normalization.normalize_text`, the same
    conservative normalization enforced by the canonical dataset validator.
``loose``
    NFKC compatibility folding, case folding, deletion of ZWNJ/ZWJ/tatweel, and
    reduction of every run of non-letter/mark/number characters to one space.
    It catches case, punctuation, presentation-form and joiner variants.

Neither key maps Arabic, Persian or Kurdish letters onto one another (for
example Arabic/Persian yeh or kaf), because those code points are language
evidence. Keys are never used to rewrite exported text.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from functools import lru_cache

from kurdish_nlp.langid.normalization import normalize_text

LOOSE_KEY_VERSION = "nfkc_casefold_alnum_v1"
_DROPPED = frozenset({"‌", "‍", "ـ"})
# Same boundary rule as the Wikimedia prose extractor.
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?؟])\s+")


def sha256_bytes(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8")).digest()


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@lru_cache(maxsize=65536)
def _is_word_character(character: str) -> bool:
    return unicodedata.category(character)[0] in "LMN"


def loose_text(text: str) -> str:
    """Return the loose comparison form of ``text`` (may be empty)."""

    folded = unicodedata.normalize(
        "NFKC", unicodedata.normalize("NFKC", text).casefold()
    )
    output: list[str] = []
    pending_space = False
    for character in folded:
        if character in _DROPPED:
            continue
        if _is_word_character(character):
            if pending_space and output:
                output.append(" ")
            pending_space = False
            output.append(character)
        else:
            pending_space = True
    return "".join(output)


def exact_key(text: str) -> bytes:
    return sha256_bytes(normalize_text(text))


def loose_key(text: str) -> bytes | None:
    folded = loose_text(text)
    return sha256_bytes(folded) if folded else None


def shingles(folded: str, size: int) -> frozenset[str]:
    """Character n-grams of an already loose-folded string, space padded."""

    if not folded:
        return frozenset()
    padded = f" {folded} "
    if len(padded) <= size:
        return frozenset({padded})
    return frozenset(
        padded[index : index + size] for index in range(len(padded) - size + 1)
    )


def sentence_loose_forms(text: str) -> tuple[tuple[bytes, int], ...]:
    """``(loose key, token count)`` of each distinct sentence of a multi-sentence text."""

    parts = [part for part in SENTENCE_BOUNDARY.split(text) if part.strip()]
    if len(parts) < 2:
        return ()
    forms: dict[bytes, int] = {}
    for part in parts:
        folded = loose_text(part)
        if folded:
            forms[sha256_bytes(folded)] = folded.count(" ") + 1
    return tuple(sorted(forms.items()))


@lru_cache(maxsize=65536)
def _script_of(character: str) -> str | None:
    if not unicodedata.category(character).startswith("L"):
        return None
    name = unicodedata.name(character, "")
    if name.startswith("ARABIC"):
        return "arabic"
    if name.startswith("LATIN"):
        return "latin"
    return "other"


def script_class(text: str) -> str:
    """Coarse script label for audits: arabic, latin, mixed, other or none."""

    seen = {script for character in text if (script := _script_of(character))}
    if not seen:
        return "none"
    if len(seen) > 1:
        return "mixed"
    return next(iter(seen))


def length_bucket(tokens: int) -> str:
    if tokens <= 2:
        return "01-02"
    if tokens <= 5:
        return "03-05"
    if tokens <= 10:
        return "06-10"
    if tokens <= 20:
        return "11-20"
    if tokens <= 50:
        return "21-50"
    return "51+"
