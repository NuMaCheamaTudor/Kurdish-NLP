"""Scores for given words. LAS follows CoNLL 2018: relation subtypes are ignored."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

COLUMNS = ("upos", "ufeats", "uas", "las", "las_subtypes")


def correct(gold: dict, guess: dict) -> np.ndarray:
    """(words, 5) booleans, one column per metric."""
    head = np.array(gold["heads"]) == np.array(guess["heads"])
    base = [
        a.partition(":")[0] == b.partition(":")[0]
        for a, b in zip(gold["relations"], guess["relations"], strict=True)
    ]
    full = np.array(gold["relations"]) == np.array(guess["relations"])
    return np.stack(
        [
            np.array(gold["labels"]) == np.array(guess["upos"]),
            np.array(gold["features"]) == np.array(guess["features"]),
            head,
            head & np.array(base),
            head & full,
        ],
        axis=1,
    )


def counts(gold: list[dict], guesses: list[dict], *, punctuation=True) -> np.ndarray:
    """(sentences, 6): correct words per metric, then the number of words."""
    table = np.zeros((len(gold), len(COLUMNS) + 1), int)
    for row, g, p in zip(table, gold, guesses, strict=True):
        if g["id"] != p["id"]:
            raise ValueError("Predictions and records are not aligned")
        kept = np.array([punctuation or tag != "PUNCT" for tag in g["labels"]])
        row[:-1] = correct(g, p)[kept].sum(0)
        row[-1] = kept.sum()
    return table


def scores(table: np.ndarray) -> dict[str, float]:
    total = table.sum(0)
    return {n: float(total[i] / total[-1]) for i, n in enumerate(COLUMNS)}


def interval(tables: list[np.ndarray], samples=5000, seed=1729) -> dict:
    """95% intervals of the mean over seeds, resampling sentences."""
    rng, stacked = np.random.default_rng(seed), np.stack(tables)
    draws = rng.integers(0, stacked.shape[1], (samples, stacked.shape[1]))
    values = []
    for draw in draws:
        total = stacked[:, draw].sum(1)
        values.append((total[:, :-1] / total[:, -1:]).mean(0))
    low, high = np.percentile(values, (2.5, 97.5), axis=0)
    return {n: [float(low[i]), float(high[i])] for i, n in enumerate(COLUMNS)}


def difference(left, right, samples=5000, seed=1729) -> dict:
    """Left minus right on the same resampled sentences, averaged over seeds."""
    rng, both = np.random.default_rng(seed), [np.stack(left), np.stack(right)]
    size = both[0].shape[1]

    def gap(rows):
        totals = [side[:, rows].sum(1) for side in both]
        a, b = ((t[:, :-1] / t[:, -1:]).mean(0) for t in totals)
        return a - b

    values = [gap(rng.integers(0, size, size)) for _ in range(samples)]
    low, high = np.percentile(values, (2.5, 97.5), axis=0)
    whole = gap(np.arange(size))
    return {
        n: {
            "difference": float(whole[i]),
            "low": float(low[i]),
            "high": float(high[i]),
        }
        for i, n in enumerate(COLUMNS)
    }


def on_words(gold: list[dict], runs: list[list[dict]], chosen) -> dict[str, float]:
    """Mean scores on the words for which ``chosen(token)`` holds."""
    marks = [
        correct(g, p)[[chosen(t) for t in g["tokens"]]]
        for guesses in runs
        for g, p in zip(gold, guesses, strict=True)
    ]
    return dict(zip(COLUMNS, np.concatenate(marks).mean(0).tolist()))


def by_relation(gold: list[dict], runs: list[list[dict]]) -> dict[str, dict]:
    """Share of words of each gold relation with the right head and relation."""
    hits, seen = Counter(), Counter()
    for guesses in runs:
        for g, p in zip(gold, guesses, strict=True):
            marks = correct(g, p)[:, 3]
            for relation, good in zip(g["relations"], marks):
                name = relation.partition(":")[0]
                hits[name] += int(good)
                seen[name] += 1
    return {
        n: {"words": seen[n] // len(runs), "las": hits[n] / seen[n]}
        for n, _ in seen.most_common()
    }


def distance_group(word: int, head: int) -> str:
    """``word`` and ``head`` count from 1; head 0 is the root."""
    if head == 0:
        return "root"
    apart = abs(word - head)
    limits = ((1, "1"), (4, "2 to 4"), (9, "5 to 9"))
    return next((name for limit, name in limits if apart <= limit), "10 or more")


def errors(gold: list[dict], runs: list[list[dict]]) -> dict:
    """Where the parser fails, over all seeds."""
    hits, seen, confused, whole = Counter(), Counter(), Counter(), 0
    for guesses in runs:
        for g, p in zip(gold, guesses, strict=True):
            whole += g["heads"] == p["heads"]
            for i, (right, given) in enumerate(zip(g["heads"], p["heads"]), 1):
                group = distance_group(i, right)
                hits[group] += right == given
                seen[group] += 1
            for right, given in zip(g["labels"], p["upos"]):
                if right != given:
                    confused[f"{right} read as {given}"] += 1
    wrong = confused.total()
    return {
        "uas_by_distance": {
            n: {"words": seen[n] // len(runs), "uas": hits[n] / seen[n]} for n in seen
        },
        "complete_trees": whole / (len(gold) * len(runs)),
        "share_of_upos_errors": {n: c / wrong for n, c in confused.most_common(8)},
    }


class Baseline:
    """Most frequent analysis of each word, attached to a neighbouring word."""

    def __init__(self, training: list[dict]):
        def table(key, value):
            found = defaultdict(Counter)
            for record in training:
                for k, v in zip(record[key], record[value]):
                    found[k][v] += 1
            return {k: c.most_common(1)[0][0] for k, c in found.items()}

        self.upos = table("tokens", "labels")
        self.features = table("tokens", "features")
        self.relation = table("labels", "relations")
        every = Counter(v for r in training for v in r["labels"])
        self.common = every.most_common(1)[0][0]
        self.unknown = table("labels", "features")[self.common]
        self.step = 0

    def predict(self, record: dict, step: int | None = None) -> dict:
        """``step`` -1 attaches to the previous word, 1 to the next one."""
        tokens, step = record["tokens"], step or self.step
        upos = [self.upos.get(t, self.common) for t in tokens]
        count = len(tokens)
        heads = [i + step for i in range(1, count + 1)]
        heads[0 if step < 0 else -1] = 0
        relations = [self.relation[t] for t in upos]
        relations[0 if step < 0 else -1] = "root"
        return {
            "id": record["id"],
            "upos": upos,
            "features": [self.features.get(t, self.unknown) for t in tokens],
            "heads": heads,
            "relations": relations,
        }

    def fit_direction(self, development: list[dict]) -> int:
        def attached(step):
            guesses = [self.predict(r, step) for r in development]
            return scores(counts(development, guesses))["uas"]

        self.step = max((-1, 1), key=attached)
        return self.step
