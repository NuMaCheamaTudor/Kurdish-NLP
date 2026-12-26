"""Multi-CAST Northern Kurdish: three spoken narratives with human glosses.

The linguists annotated morphemes, glosses and referential forms (GRAID), not
parts of speech. ``upos`` reads a UPOS tag off that annotation where it settles
the question and returns None otherwise. The result is *derived*, not UPOS gold.
Conventions follow the 20 official training sentences of UD Kurmanji.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

COLUMNS = ("Analyzed_Word", "Gloss", "graid")
PERSON = re.compile(r"(?:REFL|[123](?:SG|PL))\b")
NUMBERS = frozenset(
    [
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "twenty",
        "thirty",
        "forty",
        "fifty",
        "sixty",
        "seventy",
        "eighty",
        "ninety",
        "hundred",
        "thousand",
    ]
)
ADJECTIVES = frozenset(
    [
        "bad",
        "beautiful",
        "big",
        "black",
        "dead",
        "deaf",
        "dear",
        "empty",
        "full",
        "good",
        "handsome",
        "happy",
        "heavy",
        "hungry",
        "ill",
        "long",
        "naked",
        "new",
        "old",
        "poor",
        "red",
        "rich",
        "small",
        "tired",
        "white",
        "young",
    ]
)
ADVERBS = frozenset(["again", "here", "how", "now", "there", "very", "why"])


def upos(word: str, gloss: str, graid: str) -> str | None:
    """The first rule that applies. Every rule needs an unambiguous gloss."""
    form = graid.split(":")[0].split(".")[0].lstrip("=-")
    head = form.rsplit("_", 1)[-1]
    bare = word.strip("=-").replace("-", "").casefold()
    meaning = gloss.strip("=-")
    if meaning == "and" and bare in {"û", "u"}:
        return "CCONJ"
    if meaning == "that" and bare in {"ku", "kû"}:
        return "SCONJ"
    if meaning in {"also", "too"} and bare == "jî":
        return "PART"
    if head == "cop" and re.match(r"(?:NEG\.)?COP\b", meaning):
        return "AUX"
    if head == "adp" and not meaning[:1].isdigit():
        return "ADP"
    if form.endswith("ln_dem"):
        return "DET"
    if meaning in NUMBERS or meaning.isdigit():
        return "NUM"
    if head in {"pro", "refl"} and PERSON.match(meaning):
        return "PRON"
    if form.endswith("pn_np"):
        return "PROPN"
    if meaning in ADJECTIVES and head in {"other", "ln", "rn", "lv"}:
        return "ADJ"
    if meaning in ADVERBS and head == "other":
        return "ADV"
    if head == "np" and meaning[:1].islower():
        return "NOUN"
    if head == "v" and re.search(r"\b(?:PRS|PST|IMP|INF)\b", meaning):
        return "VERB"
    return None


def _letters(text: str) -> str:
    return "".join(c for c in text.casefold() if c.isalnum())


def _tokens(text: str) -> list[str]:
    """Words of the running text; punctuation at a word's edge stands alone."""
    result = []
    for chunk in text.split():
        left, core, right = re.fullmatch(r"(\W*)(.*?)(\W*)", chunk).groups()
        result += [*left, *([core] if core else []), *right]
    return result


def align(text: str, items: list[tuple[str, str, str]]) -> dict | None:
    """Tags for the running text, or None if text and analysis differ.

    A written word that holds a stem and clitics gets the tag of the stem.
    """
    tokens = _tokens(text)
    if "".join(map(_letters, tokens)) != "".join(_letters(w) for w, *_ in items):
        return None
    owner = [i for i, (word, *_) in enumerate(items) for _ in _letters(word)]
    labels, position = [], 0
    for token in tokens:
        size = len(_letters(token))
        if not size:
            labels.append("PUNCT")
            continue
        parts = [items[i] for i in dict.fromkeys(owner[position : position + size])]
        stems = [p for p in parts if "=" not in p[0]] or parts
        labels.append(upos(*stems[0]) if len(stems) == 1 else None)
        position += size
    return {"tokens": tokens, "labels": labels}


def read_multicast(path: Path) -> tuple[list[dict], dict]:
    records, audit = [], Counter()
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            text, *columns = (
                re.sub("[šŠ]", lambda m: "ş" if m[0] == "š" else "Ş", row[name])
                for name in ("Primary_Text", *COLUMNS)
            )
            cells = [column.split("\t") for column in columns]
            if len({len(c) for c in cells}) != 1:
                raise ValueError(f"{row['ID']}: columns are not aligned")
            # "#" is a clause boundary, "0" an unexpressed argument, "%" a pause.
            items = [i for i in zip(*cells) if _letters(i[0]) and i[0][0] != "0"]
            found = align(text, items) if items else None
            audit["utterances"] += 1
            if found is None:
                audit["utterances_text_and_analysis_differ"] += 1
                continue
            records.append({"id": row["ID"], "document": row["Text_ID"], **found})
    return records, dict(audit)
