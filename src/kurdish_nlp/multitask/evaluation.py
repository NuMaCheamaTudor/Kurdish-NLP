"""Prediction, metrics and sentence-level bootstrap uncertainty."""

from __future__ import annotations

from collections import Counter

import numpy as np

from kurdish_nlp.ner.dataset import spans
from kurdish_nlp.ner.evaluation import metrics as entity_metrics
from kurdish_nlp.ner.grouping import normalized_tokens

from .encoding import collate, encode
from .tasks import HEADS, TASKS


def transition_mask(labels: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Allowed starts and transitions of the BIO scheme."""
    start = np.array([not label.startswith("I-") for label in labels])
    allowed = np.ones((len(labels), len(labels)), dtype=bool)
    for j, label in enumerate(labels):
        if label.startswith("I-"):
            allowed[:, j] = [previous[2:] == label[2:] for previous in labels]
    return start, allowed


def decode_bio(log_probs: np.ndarray, labels: tuple[str, ...]) -> list[str]:
    """Best valid BIO sequence; no learned transition scores are involved."""
    start, allowed = transition_mask(labels)
    score = np.where(start, log_probs[0], -np.inf)
    back = []
    for row in log_probs[1:]:
        options = np.where(allowed, score[:, None], -np.inf)
        best = options.argmax(0)
        back.append(best)
        score = options[best, np.arange(len(labels))] + row
    path = [int(score.argmax())]
    for best in reversed(back):
        path.append(int(best[path[-1]]))
    return [labels[i] for i in reversed(path)]


def word_log_probs(
    model, tokenizer, rows, task, *, device, max_subwords, batch_size=32
) -> list[np.ndarray]:
    """Log-probabilities of shape (words, labels) per record, in word order."""
    import torch

    items = encode(tokenizer, rows, task, max_subwords)
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    outputs: list = [None] * len(items)
    was_training = model.training
    model.eval()
    with torch.inference_mode():
        for begin in range(0, len(order), batch_size):
            chosen = order[begin : begin + batch_size]
            batch = collate([items[i] for i in chosen], tokenizer, device)
            logits = model(
                task, batch["input_ids"], batch["attention_mask"], batch["starts"]
            )
            values = logits.float().log_softmax(-1).cpu().numpy()
            for i, value in zip(chosen, values):
                outputs[i] = value[: len(items[i]["starts"])]
    if torch.device(device).type == "mps":
        torch.mps.empty_cache()
    model.train(was_training)
    merged: list[list] = [[] for _ in rows]
    for item, value in zip(items, outputs):
        merged[item["record"]].append(value)
    return [np.concatenate(parts) for parts in merged]


def predict(model, tokenizer, rows, task, *, device, max_subwords, batch_size=32):
    """Labels and probabilities of the chosen labels, in original word order."""
    spec = TASKS[task]
    labels = HEADS[spec.head]
    predictions = []
    for scores in word_log_probs(
        model, tokenizer, rows, task,
        device=device, max_subwords=max_subwords, batch_size=batch_size,
    ):  # fmt: skip
        chosen = (
            decode_bio(scores, labels)
            if spec.kind == "ner"
            else [labels[i] for i in scores.argmax(-1)]
        )
        index = [labels.index(label) for label in chosen]
        confidence = np.exp(scores[np.arange(len(index)), index])
        predictions.append(
            {"labels": chosen, "confidence": [round(float(c), 4) for c in confidence]}
        )
    return predictions


def classification(gold: list[str], predicted: list[str], labels) -> dict:
    """Accuracy and macro-F1 over labels that occur in the gold data."""
    labels = list(labels)
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    index = {label: i for i, label in enumerate(labels)}
    for g, p in zip(gold, predicted, strict=True):
        matrix[index[g], index[p]] += 1
    per_label = {}
    for i, label in enumerate(labels):
        tp, support, emitted = matrix[i, i], matrix[i].sum(), matrix[:, i].sum()
        per_label[label] = {
            "precision": float(tp / emitted) if emitted else 0.0,
            "recall": float(tp / support) if support else None,
            "f1": float(2 * tp / (support + emitted)) if support else None,
            "support": int(support),
            "predicted": int(emitted),
        }
    present = [v["f1"] for v in per_label.values() if v["support"]]
    return {
        "accuracy": float(np.trace(matrix) / max(1, matrix.sum())),
        "macro_f1": float(np.mean(present)) if present else 0.0,
        "macro_f1_policy": "mean over labels with gold support",
        "items": int(matrix.sum()),
        "per_label": per_label,
        "confusion": {"labels": labels, "rows_gold": matrix.tolist()},
    }


def sentence_counts(kind: str, rows, predictions) -> np.ndarray:
    """Per-record sufficient statistics: (tp, fp, fn) or (correct, total, 0)."""
    counts = []
    for row, prediction in zip(rows, predictions, strict=True):
        if kind == "ner":
            gold = set(spans(row["labels"]))
            guess = set(spans(prediction["labels"]))
            counts.append((len(gold & guess), len(guess - gold), len(gold - guess)))
        else:
            gold = row["labels"] if kind == "pos" else [row["labels"]]
            pairs = [
                (g, p) for g, p in zip(gold, prediction["labels"]) if g is not None
            ]
            counts.append((sum(g == p for g, p in pairs), len(pairs), 0))
    return np.array(counts, dtype=float)


def headline(kind: str, totals: np.ndarray) -> np.ndarray:
    """Micro entity F1, or accuracy, for totals of shape (..., 3)."""
    a, b, c = totals[..., 0], totals[..., 1], totals[..., 2]
    if kind == "ner":
        return 2 * a / np.maximum(2 * a + b + c, 1)
    return a / np.maximum(b, 1)


def resample(size: int, samples: int, seed: int) -> np.ndarray:
    """Bootstrap multiplicities, shape (samples, size)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(size, np.full(size, 1 / size), size=samples)


def interval(kind, counts, *, samples=2000, seed=1729) -> dict:
    draws = headline(kind, resample(len(counts), samples, seed) @ counts)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"low": float(low), "high": float(high), "samples": samples}


def paired_difference(kind, left, right, *, samples=5000, seed=1729) -> dict:
    """Seed-averaged paired bootstrap over sentences: score(left) - score(right).

    ``left``/``right`` are lists (one per training seed) of per-sentence counts on
    the same records. Seeds are averaged within each resample, so the interval
    covers test-sentence sampling, not the population of training seeds.
    """
    draws = resample(len(left[0]), samples, seed)

    def score(runs, weights):
        return np.mean([headline(kind, weights @ c) for c in runs], axis=0)

    ones = np.ones((1, len(left[0])))
    observed = float((score(left, ones) - score(right, ones))[0])
    difference = score(left, draws) - score(right, draws)
    low, high = np.percentile(difference, [2.5, 97.5])
    tail = min((difference <= 0).mean(), (difference >= 0).mean())
    return {
        "difference": observed,
        "low": float(low),
        "high": float(high),
        "p_two_sided": float(min(1.0, 2 * max(tail, 1 / samples))),
        "samples": samples,
    }


def vocabulary(rows) -> set[str]:
    return {" ".join(normalized_tokens([t])) for r in rows for t in r["tokens"]}


def entity_vocabulary(rows) -> set[tuple]:
    return {
        normalized_tokens(r["tokens"][a:b])
        for r in rows
        for a, b, _ in spans(r["labels"])
    }


def report(task: str, rows, predictions, *, seen=None) -> dict:
    """Full metrics. ``seen`` is the training vocabulary for the unseen breakdown."""
    spec = TASKS[task]
    labels = HEADS[spec.head]
    counts = sentence_counts(spec.kind, rows, predictions)
    result = {
        "task": task,
        "records": len(rows),
        "headline": float(headline(spec.kind, counts.sum(0))),
        "headline_metric": "micro entity F1" if spec.kind == "ner" else "accuracy",
        "confidence_interval_95": interval(spec.kind, counts),
    }
    if spec.kind == "ner":
        kinds = sorted({label[2:] for label in labels if label != "O"})
        gold = [set(spans(r["labels"])) for r in rows]
        guess = [set(spans(p["labels"])) for p in predictions]
        scores = entity_metrics(gold, guess, kinds)
        scores.pop("error_examples")
        supported = [v["f1"] for v in scores["per_label"].values() if v["support"]]
        result |= {"macro_f1": float(np.mean(supported)), **scores}
        if seen is not None:
            hits, support = Counter(), Counter()
            for row, g, p in zip(rows, gold, guess):
                for a, b, kind in g:
                    known = normalized_tokens(row["tokens"][a:b]) in seen
                    support[known] += 1
                    hits[known] += (a, b, kind) in p
            result["recall_by_training_mention"] = {
                name: {
                    "recall": hits[flag] / support[flag] if support[flag] else None,
                    "support": support[flag],
                }
                for name, flag in (("seen", True), ("unseen", False))
            }
        return result
    pairs = []
    for row, prediction in zip(rows, predictions):
        gold = row["labels"] if spec.kind == "pos" else [row["labels"]]
        words = row["tokens"] if spec.kind == "pos" else [""]
        pairs += [
            (w, g, p)
            for w, g, p in zip(words, gold, prediction["labels"])
            if g is not None
        ]
    result |= classification([g for _, g, _ in pairs], [p for *_, p in pairs], labels)
    if seen is not None and spec.kind == "pos":
        for name, flag in (("seen", True), ("unseen", False)):
            part = [
                g == p
                for w, g, p in pairs
                if (" ".join(normalized_tokens([w])) in seen) == flag
            ]
            result[f"accuracy_{name}_words"] = {
                "accuracy": float(np.mean(part)) if part else None,
                "support": len(part),
            }
    return result
