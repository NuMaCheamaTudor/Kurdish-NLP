"""Tasks and label sets that the data-centric study adds.

The inventories of the completed study live in a module whose hash belongs to
finished runs, so it is not edited. Importing this module adds entries to them.
"""

from __future__ import annotations

from pathlib import Path

from kurdish_nlp.corpora.karim import NAMES
from kurdish_nlp.corpora.orthography import normalize_sorani
from kurdish_nlp.multitask.tasks import HEADS, TASKS, Task, bio, records

NEW_HEADS = {"ner_ckb_v3": bio(NAMES)}
NEW_TASKS = {
    "ckb-ner-v3": Task("ner", "ner_ckb_v3", "sorani-ner-karim-v1.0"),
    "kmr-pos-glossed": Task("pos", "upos", "kurmanji-pos-glossed-v1.0"),
    "rel-pos": Task("pos", "upos", "ud-relatives-v1.0"),
    # Tags written by an LLM. The tagset is that of the Kurmanji head.
    "ckb-ud-pos": Task("pos", "upos", "sorani-ud-darbest-v1.0"),
    # Text without labels. The head says what a teacher predicts on it.
    "ckb-text-ner": Task("ner", "ner_ckb_v3", "sorani-text-v1.0"),
    "ckb-text-pos": Task("pos", "pos_ckb", "sorani-text-v1.0"),
    "kmr-text-pos": Task("pos", "upos", "kurmanji-text-v1.0"),
}
for inventory, added in ((HEADS, NEW_HEADS), (TASKS, NEW_TASKS)):
    for name, value in added.items():
        if inventory.setdefault(name, value) != value:
            raise RuntimeError(f"{name!r} is already defined differently")

# Language ID is left alone: respelling would erase what it has to recognize.
RESPELLED = frozenset(
    {"ckb-ner", "ckb-ner-v3", "ckb-pos", "ckb-text-ner", "ckb-text-pos", "ckb-ud-pos"}
)


def respell(rows: list[dict]) -> list[dict]:
    return [{**r, "tokens": [normalize_sorani(t) for t in r["tokens"]]} for r in rows]


def rows(
    root: Path,
    task: str,
    split: str,
    *,
    limit: int | None = None,
    copies: bool = False,
    repeat: int = 1,
) -> list[dict]:
    """One frozen partition as the models read it.

    ``copies`` admits Karim's automatic copies; ``repeat`` oversamples a small pool.
    """
    found = records(root, task, split, limit=limit)
    if not copies:
        found = [r for r in found if "copy_of" not in r]
    if task in RESPELLED:
        found = respell(found)
    return found * repeat
