"""Non-neural reference systems on the same frozen partitions.

lexicon  POS: most frequent training tag per word. NER: longest match against the
         mentions seen in training. No learning beyond counting.
linear   Per-word logistic regression over word, affix, shape and context features.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from kurdish_nlp.corpora.releases import encoded
from kurdish_nlp.ner.dataset import spans
from kurdish_nlp.ner.grouping import normalized_tokens

from .evaluation import decode_bio, entity_vocabulary, report, vocabulary
from .experiment import LOCK
from .tasks import HEADS, TASKS, records

# "latin" and donor pools are deliberately absent: these systems are monolingual.
SYSTEMS = {
    "ckb-ner": {"limit": 6223},
    "ckb-ner-full": {"task": "ckb-ner"},
    "kmr-ner": {},
    "ckb-pos": {},
    "kmr-pos": {},
}
# Widened before the selection lock: 1e-6 was the edge of the first grid and won.
ALPHAS = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4)


def key(token: str) -> str:
    return " ".join(normalized_tokens([token])) or token


def lexicon_pos(train, rows):
    counts, overall = defaultdict(Counter), Counter()
    for record in train:
        for token, label in zip(record["tokens"], record["labels"]):
            if label is not None:
                counts[key(token)][label] += 1
                overall[label] += 1

    def best(counter):
        return min(counter, key=lambda label: (-counter[label], label))

    fallback = best(overall)
    return [
        [best(counts[key(t)]) if key(t) in counts else fallback for t in r["tokens"]]
        for r in rows
    ]


def lexicon_ner(train, rows):
    """Keep a mention if it is an entity in most of its training occurrences."""
    kinds, longest = defaultdict(Counter), 1
    for record in train:
        for a, b, kind in spans(record["labels"]):
            mention = normalized_tokens(record["tokens"][a:b])
            if mention:
                kinds[mention][kind] += 1
                longest = max(longest, len(mention))
    seen = Counter()
    for record in train:
        words = [key(t) for t in record["tokens"]]
        for i in range(len(words)):
            for size in range(1, min(longest, len(words) - i) + 1):
                candidate = tuple(words[i : i + size])
                if candidate in kinds:
                    seen[candidate] += 1
    table = {
        m: min(c, key=lambda k: (-c[k], k))
        for m, c in kinds.items()
        if 2 * sum(c.values()) > seen[m]
    }
    outputs = []
    for record in rows:
        words, labels, i = [key(t) for t in record["tokens"]], [], 0
        while i < len(words):
            for size in range(min(longest, len(words) - i), 0, -1):
                kind = table.get(tuple(words[i : i + size]))
                if kind:
                    labels += [f"B-{kind}"] + [f"I-{kind}"] * (size - 1)
                    i += size
                    break
            else:
                labels.append("O")
                i += 1
        outputs.append(labels)
    return outputs


def features(tokens: list[str], i: int) -> list[str]:
    word = key(tokens[i])
    found = ["bias", f"w={word}", f"cap={tokens[i][:1].isupper()}"]
    found.append(f"digit={any(c.isdigit() for c in word)}")
    found.append(f"punct={not any(c.isalnum() for c in tokens[i])}")
    found.append(f"first={i == 0}")
    for size in range(1, 5):
        if len(word) > size:
            found += [f"p={word[:size]}", f"s={word[-size:]}"]
    for offset in (-2, -1, 1, 2):
        j = i + offset
        near = key(tokens[j]) if 0 <= j < len(tokens) else "<edge>"
        found += [f"{offset}w={near}", f"{offset}s={near[-2:]}"]
        if 0 <= j < len(tokens):
            found.append(f"{offset}cap={tokens[j][:1].isupper()}")
    return found


class Linear:
    def __init__(self, task: str, alpha: float):
        from sklearn.feature_extraction import FeatureHasher
        from sklearn.linear_model import SGDClassifier

        self.labels = HEADS[TASKS[task].head]
        self.kind = TASKS[task].kind
        self.hasher = FeatureHasher(2**20, input_type="string", alternate_sign=False)
        self.model = SGDClassifier(
            loss="log_loss", alpha=alpha, random_state=1729, max_iter=30, n_jobs=4
        )

    def matrix(self, rows):
        return self.hasher.transform(
            features(r["tokens"], i) for r in rows for i in range(len(r["tokens"]))
        )

    def fit(self, rows, matrix):
        gold = np.array([x or "" for r in rows for x in r["labels"]])
        keep = np.flatnonzero(gold != "")
        self.model.fit(matrix[keep], gold[keep])
        return self

    def predict(self, rows, matrix):
        scores = np.full((matrix.shape[0], len(self.labels)), 1e-9)
        columns = [self.labels.index(c) for c in self.model.classes_]
        scores[:, columns] = np.maximum(self.model.predict_proba(matrix), 1e-9)
        outputs, start = [], 0
        for record in rows:
            part = scores[start : start + len(record["tokens"])]
            start += len(record["tokens"])
            outputs.append(
                decode_bio(np.log(part), self.labels)
                if self.kind == "ner"
                else [self.labels[i] for i in part.argmax(1)]
            )
        return outputs


def wrap(labels):
    return [{"labels": x} for x in labels]


def run(root: Path, name: str, split: str) -> tuple[dict, dict[str, list]]:
    """Metrics, and the predicted labels of both systems."""
    if split == "test" and not (root / LOCK).is_file():
        raise ValueError("Test evaluation requires the committed selection lock")
    options = SYSTEMS[name]
    task = options.get("task", name)
    train = records(root, task, "train", limit=options.get("limit"))
    dev = records(root, task, "dev")
    rows = dev if split == "dev" else records(root, task, split)
    is_ner = TASKS[task].kind == "ner"
    seen = entity_vocabulary(train) if is_ner else vocabulary(train)
    result = {"task": task, "split": split, "train_records": len(train)}
    lookup = lexicon_ner if is_ner else lexicon_pos
    matched = wrap(lookup(train, rows))
    result["lexicon"] = report(task, rows, matched, seen=seen)
    best, tuning = None, {}
    probe = Linear(task, 1.0)
    train_matrix, dev_matrix = probe.matrix(train), probe.matrix(dev)
    for alpha in ALPHAS:  # Ascending, so a tie keeps the stronger penalty.
        model = Linear(task, alpha).fit(train, train_matrix)
        guess = wrap(model.predict(dev, dev_matrix))
        tuning[alpha] = report(task, dev, guess)["headline"]
        if best is None or tuning[alpha] >= tuning[best[0]]:
            best = (alpha, model)  # Only one model stays in memory.
    alpha, model = best
    matrix = dev_matrix if split == "dev" else probe.matrix(rows)
    begin = time.perf_counter()
    guess = wrap(model.predict(rows, matrix))
    result["linear"] = report(task, rows, guess, seen=seen) | {
        "alpha": alpha,
        "dev_by_alpha": {str(a): v for a, v in tuning.items()},
        "scoring_seconds_excluding_features": round(time.perf_counter() - begin, 3),
    }
    if name == "kmr-pos":
        ud = [i for i, r in enumerate(rows) if r["id"].startswith("ud-kmr-")]
        for system, labels in (
            ("lexicon", matched),
            ("linear", guess),
        ):
            result[f"{system}@ud"] = report(
                task, [rows[i] for i in ud], [labels[i] for i in ud], seen=seen
            )
    labels = {"lexicon": matched, "linear": guess}
    return result, {k: [p["labels"] for p in v] for k, v in labels.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("names", nargs="*")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    for name in args.names or list(SYSTEMS):
        output = args.root / f"artifacts/multitask/classical/{name}-{args.split}.json"
        if output.exists():
            print(f"SKIP {output.name}")
            continue
        result, predictions = run(args.root, name, args.split)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.with_suffix(".predictions.json").write_text(json.dumps(predictions))
        output.write_bytes(encoded(result))
        scores = {
            k: round(100 * v["headline"], 2)
            for k, v in result.items()
            if isinstance(v, dict)
        }
        print(f"DONE {name} {args.split} {json.dumps(scores)}", flush=True)


if __name__ == "__main__":
    main()
