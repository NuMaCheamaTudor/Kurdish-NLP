"""Is the gain on human Sorani labels only about punctuation?

python -m kurdish_nlp.distillation.posthoc

Added AFTER the held-out results of this study were known. Adyan has no punctuation, so
the Sorani NER layer of a shared model can label punctuation at random. The completed
study found this for the joint model. The Studio removes such labels. Here every
system is scored on AgaCKNER with and without that step. The registered scores stay as they are.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from kurdish_nlp.corpora.releases import encoded
from kurdish_nlp.multitask import experiment as study
from kurdish_nlp.multitask import external
from kurdish_nlp.multitask.evaluation import headline, paired_difference
from kurdish_nlp.multitask.punctuation import clean, is_word
from kurdish_nlp.multitask.results import seed_aware_interval

from . import experiment, results

BOARD = "agackner"
SHARED = "ner-shared"  # Both NER tasks, no teacher (completed study).
ARMS = ("single-ckb-ner", SHARED, results.REFERENCE, *results.STUDENTS)
PAIRS = (
    ("kd", results.REFERENCE),
    ("kd-confidence", "kd"),
    ("kd-noise-aware", results.REFERENCE),
    ("kd-noise-aware", "kd"),
    ("kd-noise-aware", "single-ckb-ner"),
    ("kd-cross-task", results.REFERENCE),
    ("kd-cross-task", "kd"),
    (results.COMBINED, results.REFERENCE),
    (results.COMBINED, "single-ckb-ner"),
    (results.COMBINED, SHARED),
)


def analyse(root: Path) -> dict:
    rows = results.rows_of(root, BOARD, "test")
    seeds = study.load_config(root, experiment.STUDY)["seeds"]
    systems, counts = {}, {}
    for arm in (*ARMS, *results.ABLATIONS):
        found = {
            s: p
            for s in seeds
            if (p := results.guesses(root, f"{arm}-s{s}", BOARD, "test")) is not None
        }
        if not found:
            continue
        registered, trimmed, marks, detail = {}, {}, {}, []
        for seed, predicted in found.items():
            labels = [p["labels"] for p in predicted]
            words = [clean(r["tokens"], x) for r, x in zip(rows, labels, strict=True)]
            registered[seed] = results.coarse_counts(rows, predicted)
            trimmed[seed] = results.coarse_counts(rows, [{"labels": x} for x in words])
            marks[seed] = sum(
                label != "O" and not is_word(token)
                for r, x in zip(rows, labels, strict=True)
                for token, label in zip(r["tokens"], x, strict=True)
            )
            detail.append(external.score(rows, words)["per_label"])
        counts[arm] = trimmed
        systems[arm] = {
            "labelled_punctuation": {str(s): n for s, n in marks.items()},
            "registered": _scores(registered),
            "without_punctuation": _scores(trimmed),
            "by_type_without_punctuation": {
                kind: {
                    # No prediction of a type leaves its precision undefined: 0.
                    k: float(np.mean([d[kind][k] or 0.0 for d in detail]))
                    for k in ("precision", "recall", "f1")
                }
                for kind in external.TYPES
            },
        }
    comparisons = []
    for left, right in (*PAIRS, *results.ABLATIONS.items()):
        if left not in counts or right not in counts:
            continue
        shared = [s for s in counts[left] if s in counts[right]]
        runs = [[counts[x][s] for s in shared] for x in (left, right)]
        by_seed = [
            float(headline("ner", a.sum(0)) - headline("ner", b.sum(0)))
            for a, b in zip(*runs, strict=True)
        ]
        comparisons.append(
            {
                "left": left,
                "right": right,
                "seeds": shared,
                "difference_by_seed": by_seed,
                **paired_difference("ner", *runs),
                "interval_with_seeds": seed_aware_interval("ner", *runs),
            }
        )
    return {
        "note": "Post hoc: added after the held-out results were known.",
        "systems": systems,
        "comparisons_without_punctuation": comparisons,
    }


def _scores(runs: dict[int, np.ndarray]) -> dict:
    values = {str(s): float(headline("ner", c.sum(0))) for s, c in runs.items()}
    return {"seeds": values, "mean": float(np.mean(list(values.values())))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    root = parser.parse_args().root
    result = analyse(root)
    (root / results.OUTPUT / "punctuation-posthoc.json").write_bytes(encoded(result))
    for arm, row in result["systems"].items():
        a, b = (100 * row[k]["mean"] for k in ("registered", "without_punctuation"))
        person = row["by_type_without_punctuation"]["PER"]
        print(
            f"{arm:28} {a:.2f} -> {b:.2f}  marks {list(row['labelled_punctuation'].values())}"
            f"  persons P {100 * person['precision']:.1f} R {100 * person['recall']:.1f}"
        )
    for row in result["comparisons_without_punctuation"]:
        low, high = (100 * row["interval_with_seeds"][k] for k in ("low", "high"))
        print(
            f"{row['left']} - {row['right']}: {100 * row['difference']:+.2f} "
            f"({100 * row['low']:+.2f} to {100 * row['high']:+.2f}; "
            f"with seeds {low:+.2f} to {high:+.2f}) "
            f"{json.dumps([round(100 * d, 2) for d in row['difference_by_seed']])}"
        )


if __name__ == "__main__":
    main()
