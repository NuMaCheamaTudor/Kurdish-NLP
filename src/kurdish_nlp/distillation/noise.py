"""Label noise: injected on purpose, and suspected in the Sorani NER corpus.

``corrupt`` damages clean labels in a known way, so that the damage can be
measured afterwards. ``trust`` estimates how far a given label can be relied on,
using teachers that never saw the suspected labels. A low trust only lowers a
weight during training. No label is replaced.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict

import numpy as np

from kurdish_nlp.multitask.classical import key
from kurdish_nlp.ner.dataset import spans

# Shares measured for Adyan in docs/research/datasets.md.
PROFILE = {
    "false_person": 0.22,  # of all person words after corruption
    "wrong_type": 0.16,  # of all person words after corruption
    "missing": {"LOC": 0.229, "ORG": 0.645, "PER": 0.027},  # of each type's words
}
FREQUENT = 20  # False persons are drawn from words with at least this many uses.
CONSISTENCY = 0.95  # Share of a corrupted word's uses that are corrupted.


def _order(seed: int, name: str) -> bytes:
    return hashlib.sha256(f"{seed}:{name}".encode()).digest()


def _choose(sizes: dict, target: float, seed: int) -> set:
    """Items in seeded order until their sizes reach the target."""
    chosen, total = set(), 0
    for item in sorted(sizes, key=lambda x: _order(seed, str(x))):
        if total >= target:
            break
        if total + sizes[item] <= 1.1 * target:
            chosen.add(item)
            total += sizes[item]
    return chosen


def corrupt(rows: list[dict], kind: str, seed: int = 1729) -> tuple[list[dict], dict]:
    """Copies of the rows with damaged labels, and a report of the damage.

    systematic  the same words are wrong almost every time, as after dictionary
                matching
    random      the same amount and kinds of damage at unrelated positions
    """
    if kind not in {"systematic", "random"}:
        raise ValueError(f"Unknown corruption {kind!r}")
    rng = np.random.default_rng(seed)
    labels = [list(r["labels"]) for r in rows]
    mentions = defaultdict(list)  # type -> (row, first, stop, surface form)
    for i, row in enumerate(rows):
        for a, b, k in spans(row["labels"]):
            form = " ".join(key(t) for t in row["tokens"][a:b])
            mentions[k].append((i, a, b, form))
    size = {k: sum(b - a for _, a, b, _ in v) for k, v in mentions.items()}

    def pick(pool: list[tuple], words: float) -> list[tuple]:
        """Mentions with about this many words: whole forms, or anywhere."""
        if kind == "random":
            order, total, chosen = rng.permutation(len(pool)), 0, []
            for j in order:
                if total >= words:
                    break
                chosen.append(pool[j])
                total += pool[j][2] - pool[j][1]
            return chosen
        forms = defaultdict(int)
        for _, a, b, form in pool:
            forms[form] += b - a
        wanted = _choose(forms, words / CONSISTENCY, seed)
        return [m for m in pool if m[3] in wanted and rng.random() < CONSISTENCY]

    damage: dict[str, list[tuple]] = {"missing": [], "wrong_type": []}
    for k, share in PROFILE["missing"].items():
        damage["missing"] += pick(mentions[k], share * size.get(k, 0))
    gone = {m[:3] for m in damage["missing"]}
    kept_person = sum(b - a for i, a, b, _ in mentions["PER"] if (i, a, b) not in gone)
    final = kept_person / (1 - PROFILE["false_person"] - PROFILE["wrong_type"])
    others = [
        m for k in ("LOC", "MISC", "ORG") for m in mentions[k] if m[:3] not in gone
    ]
    damage["wrong_type"] = pick(others, PROFILE["wrong_type"] * final)

    uses, entity = defaultdict(int), defaultdict(int)
    plain = []
    for i, row in enumerate(rows):
        for j, (token, label) in enumerate(zip(row["tokens"], row["labels"])):
            uses[key(token)] += 1
            entity[key(token)] += label != "O"
            if label == "O" and token.isalpha():
                plain.append((i, j, j + 1, key(token)))
    frequent = [
        m for m in plain if uses[m[3]] >= FREQUENT and entity[m[3]] <= 0.05 * uses[m[3]]
    ]
    damage["false_person"] = pick(frequent, PROFILE["false_person"] * final)

    for i, a, b, _ in damage["missing"]:
        labels[i][a:b] = ["O"] * (b - a)
    for name in ("wrong_type", "false_person"):
        for i, a, b, _ in damage[name]:
            labels[i][a:b] = ["B-PER"] + ["I-PER"] * (b - a - 1)
    for row in labels:  # A new person directly before an old one must not merge.
        previous = "O"
        for j, label in enumerate(row):
            if label.startswith("I-") and previous[2:] != label[2:]:
                row[j] = "B" + label[1:]
            previous = row[j]
    damaged = [{**r, "labels": x} for r, x in zip(rows, labels, strict=True)]
    persons = sum(x[2:] == "PER" for row in labels for x in row)
    count = {k: sum(b - a for _, a, b, _ in v) for k, v in damage.items()}
    changed = sum(
        x != y for r, row in zip(rows, labels) for x, y in zip(r["labels"], row)
    )
    return damaged, {
        "kind": kind,
        "seed": seed,
        "words": sum(len(r["tokens"]) for r in rows),
        "changed_labels": changed,
        "damaged_words": count,
        "person_words": persons,
        "share_of_person_words": {
            k: count[k] / max(1, persons) for k in ("false_person", "wrong_type")
        },
        "forms": {k: sorted({m[3] for m in v}) for k, v in damage.items()},
    }


# Trust in given labels --------------------------------------------------------

# Label groups that the Sorani and Kurmanji entity inventories share.
GROUPS = ("none", "PER", "LOC", "ORG")
GROUP_OF = {"PER": 1, "LOC": 2, "COUNTRY": 2, "ORG": 3, "POLITICAL_PARTY": 3}


def membership(labels: tuple[str, ...]) -> np.ndarray:
    """One-hot (labels, groups). Types without a shared meaning fall in ``none``."""
    result = np.zeros((len(labels), len(GROUPS)), np.float32)
    for i, label in enumerate(labels):
        result[i, GROUP_OF.get(label[2:], 0)] = 1
    return result


def grouped(log_probs: np.ndarray, labels: tuple[str, ...]) -> np.ndarray:
    values = np.exp(log_probs) @ membership(labels)
    return values / values.sum(-1, keepdims=True)


def given_groups(rows: list[dict], labels: tuple[str, ...]) -> np.ndarray:
    """The group of every word's given label, or -1 for a type without a group.

    ``none`` means unlabelled here. Types such as CURRENCY have no counterpart in
    the other teachers' label sets, so nothing can be said about them.
    """
    return np.array(
        [0 if x == "O" else GROUP_OF.get(x[2:], -1) for r in rows for x in r["labels"]]
    )


def trust(
    rows: list[dict], labels, referee: np.ndarray, nominal: np.ndarray
) -> np.ndarray:
    """How far each given label can be relied on, between 0 and 1.

    referee   (words, groups) from an entity teacher trained on human labels
    nominal   (words,) probability of a noun or proper noun from a POS teacher

    Neither teacher has seen the suspected labels. Two fixed rules apply:

    1. A label loses the probability that the referee gives to a *different* entity
       group. ``none`` from the referee does not count against an entity: it misses
       most names in a dialect it was not trained on.
    2. A person name is a noun, so a person label is also multiplied by the
       probability that the word is one.

    Both are averaged over all uses of a word form, because dictionary matching
    makes the same mistake on every use. Nothing is fitted to the suspected labels:
    a fitted rule learned the mistakes themselves (see the protocol).
    """
    given = given_groups(rows, labels)
    if not len(given) == len(referee) == len(nominal):
        raise ValueError("Evidence and words are not aligned")
    forms = np.array([key(t) for r in rows for t in r["tokens"]])
    place = np.unique(forms, return_inverse=True)[1]
    uses = np.bincount(place)

    def pooled(values):
        return (np.bincount(place, values) / uses)[place]

    average = np.stack([pooled(column) for column in referee.T], axis=1)
    known = np.maximum(given, 0)
    support = average[np.arange(len(given)), known]
    contradiction = 1 - average[:, 0] - np.where(given == 0, 0, support)
    result = 1 - contradiction
    result = np.where(given == 1, result * pooled(nominal), result)
    return np.clip(np.where(given < 0, 1.0, result), 0, 1).astype(np.float32)
