"""Karim (2026): Sorani news and sports text with 15 entity types.

The file marks 12,011 of its 26,365 sentences as ``_AUG_SWAP``: copies of another
sentence in which entities were exchanged automatically. Its description does not
mention them. They are kept apart here and never reach a development or test set.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .readers import sheet_rows

SWAP = "_AUG_SWAP"
# Published tag -> name used here. ``comp`` marks leagues and cups in the data
# (خولی کوردستان, جامی ئاسیا); the description calls it "compound entities".
TYPES = {
    "attack": "ATTACK", "blood": "BLOOD_TYPE", "comp": "COMPETITION",
    "dat": "DATE", "geo": "GEO", "loc": "LOC", "mil": "MILITARY",
    "money": "MONEY", "nations": "NATIONALITY", "num": "NUMBER", "org": "ORG",
    "per": "PER", "spas": "THANKS", "tel": "PHONE", "tim": "TIME",
}  # fmt: skip
NAMES = tuple(sorted(TYPES.values()))


def read_karim(path: Path) -> tuple[list[dict], dict]:
    """Sentences in file order. A copy names its original in ``copy_of``."""
    rows = sheet_rows(path)
    if [cell.casefold() for cell in next(rows)] != ["sentence", "word", "tag"]:
        raise ValueError(f"{path.name}: unexpected header")
    records: dict[str, dict] = {}
    audit, last = Counter(), None
    for number, (sentence, word, tag) in enumerate(rows, 2):
        prefix, _, name = tag.partition("-")
        if not sentence or not word or not (tag == "O" or prefix in "BI"):
            raise ValueError(f"{path.name}:{number}: malformed row")
        key = "karim-" + sentence.removeprefix("Sentence ").replace(SWAP, "-swap")
        if key != last:
            if key in records:
                raise ValueError(f"{path.name}:{number}: {sentence} is interrupted")
            records[key] = {"id": key, "tokens": [], "labels": []}
            if sentence.endswith(SWAP):
                records[key]["copy_of"] = key.removesuffix("-swap")
            last = key
        labels = records[key]["labels"]
        label = "O" if tag == "O" else f"{prefix}-{TYPES[name]}"
        if label.startswith("I-") and (not labels or labels[-1][2:] != label[2:]):
            label = "B" + label[1:]
            audit["orphan_inside_tags_read_as_begin"] += 1
        audit["tokens_with_inner_space"] += any(c.isspace() for c in word)
        records[key]["tokens"].append(word)
        labels.append(label)
    result = list(records.values())
    missing = [r["id"] for r in result if r.get("copy_of", r["id"]) not in records]
    if missing:
        raise ValueError(f"Copies without an original: {missing[:3]}")
    audit["automatic_copies_in_file"] = sum("copy_of" in r for r in result)
    return result, dict(audit)
