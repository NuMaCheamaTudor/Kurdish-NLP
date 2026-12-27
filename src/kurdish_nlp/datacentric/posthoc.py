"""Questions that came up AFTER the held-out results of this study were known.

    python -m kurdish_nlp.datacentric.posthoc

Nothing here was registered. It reads saved predictions only, changes no score
and no choice, and its p-values are not corrected for looking twice.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from kurdish_nlp.corpora.releases import encoded
from kurdish_nlp.multitask import external
from kurdish_nlp.multitask.punctuation import clean

from . import experiment, results, selection

OWN = selection.full_name
NER, POS = ("agackner", "karim"), ("kmr-pos@ud", "morad2024")
SPECIALISTS = {
    "agackner": "ner-text",
    "karim": "ner-text",
    "kmr-ner": "multitask/single-kmr-ner",
    "ckb-pos": "multitask/single-ckb-pos",
    "kmr-pos@ud": "pos-text-trust",
    "morad2024": "pos-text-trust",
}
QUESTIONS = {
    # Both arms add training time to ner-original. Is it the time or the data?
    "adyan_or_updates": [("ner-adyan", "ner-original-6", b) for b in NER],
    # What does one encoder for all tasks lose against the best separate models?
    "cost_of_sharing": [("unified-cross", s, b) for b, s in SPECIALISTS.items()],
    "text_in_shared_models": [
        ("unified-all", "unified-cross", b) for b in (*results.SIX,)
    ],
}
SYSTEMS = (results.JOINT, "distillation/kd-noise-aware", OWN("ner-text"),
           OWN("unified-cross"), OWN("unified-all"))  # fmt: skip


def fates(root: Path, arm: str) -> dict:
    """What happens to every human-labelled entity of AgaCKNER, per type."""
    total: dict[str, Counter] = {}
    for seed in selection.SEEDS:
        run = f"{arm}-s{seed}"
        found = results.guesses(root, run, "agackner")
        rows = results.rows_of(root, "agackner")
        for row, p in zip(rows, found, strict=True):
            gold = results.coarse(row["labels"], external.MAPPING)
            guess = results.coarse(
                clean(row["tokens"], p["labels"]), results.types(run)
            )
            for a, b, kind in gold:
                near = [(x, y, k) for x, y, k in guess if x < b and a < y]
                if (a, b, kind) in guess:
                    fate = "correct"
                elif any((x, y) == (a, b) for x, y, _ in near):
                    fate = "other_type"
                elif any(k == kind for *_, k in near):
                    fate = "other_boundary"
                else:
                    fate = "both_wrong" if near else "missed"
                total.setdefault(kind, Counter())[fate] += 1
    return {
        kind: {
            "entities": c.total() // len(selection.SEEDS),
            **{k: n / c.total() for k, n in c.most_common()},
        }
        for kind, c in sorted(total.items())
    }


def updates(root: Path) -> dict[str, int]:
    found = {}
    for path in sorted((root / experiment.RUNS).glob("*-s1729/run.json")):
        run = json.loads(path.read_text("utf-8"))
        found[path.parent.name.removesuffix("-s1729")] = run["training"]["updates"]
    return found


def build(root: Path) -> dict:
    return {
        "status": "exploratory, added after the held-out results were known",
        "comparisons": {
            name: [
                results.compare(root, OWN(left), OWN(right), board)
                for left, right, board in entries
            ]
            for name, entries in QUESTIONS.items()
        },
        "fate_of_human_entities": {arm: fates(root, arm) for arm in SYSTEMS},
        "updates": updates(root),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    root = parser.parse_args().root
    value = build(root)
    (root / results.OUTPUT / "posthoc.json").write_bytes(encoded(value))
    for name, rows in value["comparisons"].items():
        print(name)
        for r in rows:
            wide = r["interval_with_seeds"]
            numbers = [r["difference"], r["low"], r["high"], wide["low"], wide["high"]]
            print("  ", r["left"], "-", r["right"], r["board"], *(f"{100 * x:+.2f}" for x in numbers))  # fmt: skip
    for arm, kinds in value["fate_of_human_entities"].items():
        for kind, v in kinds.items():
            shares = {k: round(100 * x, 1) for k, x in v.items() if k != "entities"}
            print(arm, kind, v["entities"], shares)


if __name__ == "__main__":
    main()
