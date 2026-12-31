"""Which part of a changing transcription has settled.

A word counts as stable when two transcriptions in a row agree on it and on every
word before it (local agreement, Macháček et al. 2023). Stable words stay on screen
until the final text replaces the whole line, so the reader sees little flicker.
"""

from __future__ import annotations

import unicodedata


def key(word: str) -> str:
    """Case and punctuation often change between two readings of the same word."""
    folded = unicodedata.normalize("NFC", word).casefold()
    return "".join(c for c in folded if c.isalnum()) or folded


class LocalAgreement:
    def __init__(self) -> None:
        self.stable: list[str] = []
        self._previous: list[str] = []

    def update(self, text: str) -> tuple[str, str]:
        """The settled words and the rest of the newest transcription."""
        words = text.split()
        agreed = 0
        for old, new in zip(self._previous, words, strict=False):
            if key(old) != key(new):
                break
            agreed += 1
        if agreed > len(self.stable):
            self.stable += words[len(self.stable) : agreed]
        self._previous = words
        return " ".join(self.stable), " ".join(words[len(self.stable) :])
