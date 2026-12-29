"""Word error rate, chrF++ and BLEU, with intervals over sentences."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

CEDILLA = str.maketrans("şţŞŢ", "șțȘȚ")


def normalizer(language: str, root: Path) -> Callable[[str], list[str]]:
    """Whisper's published text normalizers, so scores compare with other work.

    English: spelling variants, contractions and number words. Romanian: case and
    punctuation only, plus one form for ș and ț, which have two encodings.
    """
    from transformers.models.whisper.english_normalizer import (
        BasicTextNormalizer,
        EnglishTextNormalizer,
    )

    if language == "en":
        from .checkpoints import verify

        table = verify("whisper-normalizer", root) / "normalizer.json"
        clean = EnglishTextNormalizer(json.loads(table.read_text("utf-8")))
        return lambda text: clean(text).split()
    basic = BasicTextNormalizer()
    return lambda text: basic(text.translate(CEDILLA)).split()


def edits(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    """Fewest substitutions, deletions and insertions between two word lists."""
    row = list(range(len(hypothesis) + 1))
    for i, word in enumerate(reference, 1):
        corner, row[0] = row[0], i
        for j, other in enumerate(hypothesis, 1):
            corner, row[j] = (
                row[j],
                min(row[j] + 1, row[j - 1] + 1, corner + (word != other)),
            )
    return row[-1]


def interval(
    groups: Sequence,
    statistic: Callable[[np.ndarray], float],
    *,
    samples: int,
    seed: int,
) -> list[float]:
    """95% interval of ``statistic(summed rows)``, resampling whole groups of rows."""
    totals = np.array([np.sum(np.atleast_2d(g), axis=0) for g in groups], float)
    random = np.random.default_rng(seed)
    values = [
        statistic(totals[random.integers(0, len(totals), len(totals))].sum(axis=0))
        for _ in range(samples)
    ]
    return [round(float(v), 2) for v in np.percentile(values, [2.5, 97.5])]


def by_sentence(keys: Sequence, rows: Sequence) -> list[np.ndarray]:
    """Recordings of one sentence belong together: they are not independent."""
    groups: dict = {}
    for key, row in zip(keys, rows, strict=True):
        groups.setdefault(key, []).append(row)
    return [np.array(rows, float) for rows in groups.values()]


def wer(
    keys: Sequence, references: Sequence[str], hypotheses: Sequence[str], clean, *,
    samples: int = 5000, seed: int = 1729,
) -> dict:  # fmt: skip
    rows = []
    for reference, hypothesis in zip(references, hypotheses, strict=True):
        words = clean(reference)
        rows.append((edits(words, clean(hypothesis)), len(words)))
    total = np.sum(rows, axis=0)
    ratio = lambda s: 100 * s[0] / s[1]
    return {
        "wer": round(float(ratio(total)), 2),
        "interval_95": interval(
            by_sentence(keys, rows), ratio, samples=samples, seed=seed
        ),
        "edits": int(total[0]),
        "words": int(total[1]),
        "recordings": len(rows),
    }


def wer_difference(
    keys, references, left, right, clean, *, samples=5000, seed=1729
) -> dict:
    """Left minus right on the same recordings."""
    rows = []
    for reference, a, b in zip(references, left, right, strict=True):
        words = clean(reference)
        rows.append((edits(words, clean(a)) - edits(words, clean(b)), len(words)))
    total = np.sum(rows, axis=0)
    ratio = lambda s: 100 * s[0] / s[1]
    return {
        "difference": round(float(ratio(total)), 2),
        "interval_95": interval(
            by_sentence(keys, rows), ratio, samples=samples, seed=seed
        ),
    }


def translation(
    references: Sequence[str],
    hypotheses: Sequence[str],
    *,
    samples: int = 5000,
    seed: int = 1729,
) -> dict:
    """chrF++ (word bigrams) as published for NLLB, and BLEU with international tokens."""
    from sacrebleu.metrics import BLEU, CHRF

    metric = CHRF(word_order=2)
    statistics = metric._extract_corpus_statistics(hypotheses, [references])
    score = lambda s: metric._compute_score_from_stats(list(s)).score
    return {
        "chrf": round(metric.corpus_score(hypotheses, [references]).score, 2),
        "interval_95": interval(
            statistics, score, samples=min(samples, 1000), seed=seed
        ),
        "bleu": round(
            BLEU(tokenize="intl").corpus_score(hypotheses, [references]).score, 2
        ),
        "sentences": len(references),
    }


def translation_difference(references, left, right, *, samples=1000, seed=1729) -> dict:
    from sacrebleu.metrics import CHRF

    metric = CHRF(word_order=2)
    a = np.array(metric._extract_corpus_statistics(left, [references]), float)
    b = np.array(metric._extract_corpus_statistics(right, [references]), float)
    score = lambda s: metric._compute_score_from_stats(list(s)).score
    width = a.shape[1]
    both = np.concatenate([a, b], axis=1)
    gap = lambda s: score(s[:width]) - score(s[width:])
    return {
        "difference": round(gap(both.sum(axis=0)), 2),
        "interval_95": interval(both, gap, samples=samples, seed=seed),
    }


def spread(values: Sequence[float]) -> dict:
    """Median and tail of a set of times."""
    if not len(values):
        return {"count": 0}
    p50, p95 = np.percentile(values, [50, 95])
    return {
        "count": len(values),
        "median": round(float(p50), 3),
        "p95": round(float(p95), 3),
        "max": round(float(max(values)), 3),
    }
