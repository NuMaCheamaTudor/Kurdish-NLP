"""The Darbest treebank as the parser reads it."""

from __future__ import annotations

import json
from pathlib import Path

from kurdish_nlp.corpora.orthography import normalize_sorani
from kurdish_nlp.corpora.releases import load

RELEASE = "sorani-ud-darbest-v1.0"
INVENTORY = Path("configs/parsing/labels-v1.json")
FIELDS = {"upos": "labels", "features": "features", "relations": "relations"}
IGNORE = -100


def rows(root: Path, split: str, limit: int | None = None) -> list[dict]:
    """The release is shuffled by its authors, so a prefix is a random sample."""
    found = load(root, RELEASE, split)[:limit]
    return [{**r, "tokens": [normalize_sorani(t) for t in r["tokens"]]} for r in found]


def build_inventory(records: list[dict]) -> dict[str, list[str]]:
    """All labels of the training part. A bundle of features is one label."""
    return {
        name: sorted({v for r in records for v in r[field]})
        for name, field in FIELDS.items()
    }


def inventory(root: Path) -> dict[str, list[str]]:
    return json.loads((root / INVENTORY).read_text("utf-8"))


def encode(tokenizer, records, max_subwords: int, labels=None) -> list[dict]:
    """One item per sentence. A tree cannot be cut into windows, so a sentence that
    is too long for the model has the value None."""
    index = {
        name: {v: i for i, v in enumerate(values)}
        for name, values in (labels or {}).items()
    }
    encoded = tokenizer(
        [r["tokens"] for r in records],
        is_split_into_words=True,
        add_special_tokens=False,
        truncation=False,
    )
    items = []
    for number, record in enumerate(records):
        ids, starts = encoded["input_ids"][number], [0] * len(record["tokens"])
        for position, word in reversed(list(enumerate(encoded.word_ids(number), 1))):
            starts[word] = position
        if len(ids) + 2 > max_subwords:
            items.append(None)
            continue
        item = {"ids": ids, "starts": starts, "labels": [IGNORE] * len(starts)}
        for name, field in FIELDS.items() if labels else ():
            item[name] = [index[name].get(v, IGNORE) for v in record[field]]
        if labels:
            item["heads"] = record["heads"]
        items.append(item)
    return items
