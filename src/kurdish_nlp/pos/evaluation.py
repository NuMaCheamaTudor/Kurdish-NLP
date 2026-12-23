"""Development-only UPOS evaluation; official test access is deliberately absent."""

from __future__ import annotations

import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from .conllu import UPOS, words
from .dataset import encoded, load_partition, verify


def metrics(gold: list[str], predicted: list[str]) -> dict:
    if not gold or len(gold) != len(predicted):
        raise ValueError("Scoring requires nonempty, equally aligned token labels")
    if set(gold + predicted) - set(UPOS):
        raise ValueError("UPOS must come from the fixed UD v2 inventory")
    matrix = [[0] * len(UPOS) for _ in UPOS]
    for expected, observed in zip(gold, predicted):
        matrix[UPOS.index(expected)][UPOS.index(observed)] += 1
    per_tag = {}
    for i, label in enumerate(UPOS):
        true_positive = matrix[i][i]
        support = sum(matrix[i])
        emitted = sum(row[i] for row in matrix)
        precision = true_positive / emitted if emitted else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * true_positive / (support + emitted) if support + emitted else 0.0
        per_tag[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "predicted": emitted,
        }
    return {
        "tokens": len(gold),
        "correct": sum(a == b for a, b in zip(gold, predicted)),
        "upos_accuracy": sum(a == b for a, b in zip(gold, predicted)) / len(gold),
        "macro_f1": sum(v["f1"] for v in per_tag.values()) / len(UPOS),
        "macro_f1_label_policy": "all 17 fixed UD tags; absent labels contribute zero",
        "per_tag": per_tag,
        "confusion_matrix": {
            "labels": list(UPOS),
            "rows_gold_columns_predicted": matrix,
        },
        "tokenization": "gold syntactic words; first subword only for transformer models; punctuation included",
    }


def align_predictions(
    records: list[dict], predictions: list[dict]
) -> tuple[list[str], list[str]]:
    if [r["sent_id"] for r in records] != [r["sent_id"] for r in predictions]:
        raise ValueError(
            "Prediction sentence identity/order differs from frozen development data"
        )
    gold, predicted = [], []
    for reference, prediction in zip(records, predictions):
        reference_words = words(reference)
        if prediction["word_ids"] != [r[0] for r in reference_words] or len(
            prediction["upos"]
        ) != len(reference_words):
            raise ValueError(
                "Prediction word alignment differs from frozen gold segmentation"
            )
        gold.extend(row[3] for row in reference_words)
        predicted.extend(prediction["upos"])
    return gold, predicted


def word_key(word: str) -> str:
    return unicodedata.normalize("NFC", word).casefold()


def majority_predictions(train: list[dict], dev: list[dict]) -> list[dict]:
    """Train-only frequency baseline; ties break lexicographically and deterministically."""
    counts, global_counts = defaultdict(Counter), Counter()
    for record in train:
        for row in words(record):
            counts[word_key(row[1])][row[3]] += 1
            global_counts[row[3]] += 1
    if not global_counts:
        raise ValueError("The training pool has no labeled words")

    def best(counter):
        return min(counter, key=lambda label: (-counter[label], label))

    fallback = best(global_counts)
    return [
        {
            "sent_id": r["sent_id"],
            "word_ids": [w[0] for w in words(r)],
            "upos": [
                best(counts[word_key(w[1])]) if word_key(w[1]) in counts else fallback
                for w in words(r)
            ],
        }
        for r in dev
    ]


def development(snapshot: Path, *, predictions: list[dict] | None = None) -> dict:
    manifest = verify(snapshot)
    dev = load_partition(snapshot, "dev")
    if not dev:
        raise ValueError(
            "NO-GO: no document-disjoint development set; no baseline fitting or evaluation was performed"
        )
    if predictions is None:
        predictions = majority_predictions(load_partition(snapshot, "train"), dev)
        model = "train-only most-frequent-tag lexicon with global-tag fallback"
    else:
        model = "externally supplied aligned development predictions"
    gold, predicted = align_predictions(dev, predictions)
    return {
        "dataset_content_sha256": manifest["content_sha256"],
        "partition": "dev",
        "model": model,
        "metrics": metrics(gold, predicted),
        "test_predictions_made": False,
        "warnings": [
            "Small-development-set results are diagnostics, not a generalization guarantee."
        ],
    }


def save_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(encoded(report))
