"""Sorani NER and punctuation, which its training corpus does not contain.

Adyan has no punctuation at all, so nothing teaches the ``ckb-ner`` head to leave
it unlabelled. This analysis was added AFTER the AgaCKNER results were known. It
explains them and does not replace them: the registered scores stay as they are.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from kurdish_nlp.corpora.releases import encoded, load
from kurdish_nlp.ner.dataset import spans

UNSEEN = frozenset({"ckb-ner"})  # Tasks trained without any punctuation.
OUTPUT = Path("docs/research/results/punctuation-posthoc.json")


def is_word(token: str) -> bool:
    return any(c.isalnum() for c in token)


def trim(tokens: list[str], first: int, stop: int) -> tuple[int, int]:
    """The span without punctuation at its ends; empty if nothing else is in it."""
    while first < stop and not is_word(tokens[first]):
        first += 1
    while stop > first and not is_word(tokens[stop - 1]):
        stop -= 1
    return first, stop


def clean(tokens: list[str], labels: list[str]) -> list[str]:
    result = ["O"] * len(labels)
    for first, stop, kind in spans(labels):
        first, stop = trim(tokens, first, stop)
        for i in range(first, stop):
            result[i] = f"{'B' if i == first else 'I'}-{kind}"
    return result


def analyse(rows: list[dict], predicted: list[list[str]]) -> dict:
    from .external import score

    pairs = [(r["tokens"], p) for r, p in zip(rows, predicted, strict=True)]
    marks = Counter(
        label[2:]
        for tokens, labels in pairs
        for token, label in zip(tokens, labels, strict=True)
        if label != "O" and not is_word(token)
    )
    before = score(rows, predicted)
    after = score(rows, [clean(tokens, labels) for tokens, labels in pairs])
    return {
        "labelled_punctuation": sum(marks.values()),
        "by_type": dict(marks.most_common()),
        "registered": before["headline"],
        "without_punctuation": after["headline"],
        "without_punctuation_interval_95": after["confidence_interval_95"],
    }


def main() -> None:
    from . import external
    from .tasks import TASKS, records

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    root = parser.parse_args().root
    rows = load(root, external.RELEASE, "test")
    training = {}
    for task in (t for t in TASKS if TASKS[t].kind != "lid"):
        tokens = [t for r in records(root, task, "train") for t in r["tokens"]]
        marks = sum(not is_word(t) for t in tokens)
        training[task] = {"tokens": len(tokens), "punctuation": marks}
    systems = {}
    for path in sorted((root / external.OUTPUT).glob("*.predictions.json")):
        name = path.name.removesuffix(".predictions.json")
        predicted = json.loads(path.read_text("utf-8"))["agackner"]
        systems[name] = row = analyse(rows, predicted)
        recorded = json.loads((path.parent / f"{name}.json").read_text("utf-8"))
        if abs(recorded["agackner"]["headline"] - row["registered"]) > 1e-9:
            raise SystemExit(f"{name}: predictions do not match the recorded score")
        print(
            f"{name:24} {row['labelled_punctuation']:5} marks "
            f"{100 * row['registered']:.2f} -> {100 * row['without_punctuation']:.2f}"
        )
    note = "Post hoc: added after the registered results were known."
    marks = sum(not is_word(t) for r in rows for t in r["tokens"])
    result = {
        "note": note,
        "punctuation_in_agackner": marks,
        "training": training,
        "systems": systems,
    }
    (root / OUTPUT).write_bytes(encoded(result))


if __name__ == "__main__":
    main()
