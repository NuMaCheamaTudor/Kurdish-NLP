"""Do errors against human labels come from the training labels? (RQ5)

    python -m kurdish_nlp.multitask.propagation     # after multitask.external

For every word that a system labels with the wrong type on AgaCKNER, look up how
the system's own Adyan training pool labels that word. A false person on a word
that training calls a person most of the time was taught by the labels. The rule
was registered in the evaluation protocol before any prediction on AgaCKNER.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from kurdish_nlp.corpora.releases import encoded, load

from .classical import SYSTEMS, key
from .external import MAPPING, OUTPUT, RELEASE, TYPES
from .tasks import records

RESULT = Path("docs/research/results/label-propagation.json")
ORIGINS = ("taught by the training labels", "training labels differ", "not in training")


def kinds(labels: list[str]) -> list[str]:
    """One registered type per word; every other type counts as no entity."""
    return [MAPPING.get(x.partition("-")[2], "O") for x in labels]


def usual_types(rows: list[dict]) -> dict[str, str | None]:
    """The type that more than half of a word's training labels have, if any."""
    words: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        for token, kind in zip(row["tokens"], kinds(row["labels"]), strict=True):
            words[key(token)][kind] += 1
    return {
        w: kind if 2 * n > c.total() else None
        for w, c in words.items()
        for kind, n in c.most_common(1)
    }


def origins(rows: list[dict], predicted: list[list[str]], usual: dict) -> dict:
    result = {}
    false = {kind: Counter() for kind in TYPES}
    given, words = Counter(), {kind: Counter() for kind in TYPES}
    for row, labels in zip(rows, predicted, strict=True):
        human, guess = kinds(row["labels"]), kinds(labels)
        for token, h, g in zip(row["tokens"], human, guess, strict=True):
            if g == "O":
                continue
            given[g] += 1
            if g == h:
                continue
            word = key(token)
            origin = 2 if word not in usual else 0 if usual[word] == g else 1
            false[g][ORIGINS[origin]] += 1
            words[g][word] += 1
    for kind in TYPES:
        total = false[kind].total()
        result[kind] = {
            "words_labelled": given[kind],
            "false": total,
            "false_by_origin": {o: false[kind][o] for o in ORIGINS},
            "share_taught": false[kind][ORIGINS[0]] / total if total else None,
            "most_frequent_false": dict(words[kind].most_common(10)),
        }
    return result


def pool(name: str) -> str:
    """The training pool of a system, by the names that ``external`` uses."""
    return (
        "ckb-ner-full"
        if name in ("released-v2",) or name.endswith("-full")
        else "ckb-ner"
    )


def analyse(root: Path) -> dict:
    rows, tables, result = load(root, RELEASE, "test"), {}, {}
    for path in sorted((root / OUTPUT).glob("*.predictions.json")):
        name = path.name.removesuffix(".predictions.json")
        source = pool(name)
        if source not in tables:
            limit = SYSTEMS[source].get("limit")
            tables[source] = usual_types(records(root, "ckb-ner", "train", limit=limit))
        predicted = json.loads(path.read_text("utf-8"))["agackner"]
        result[name] = {"training_pool": source} | origins(
            rows, predicted, tables[source]
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    result = analyse(args.root)
    if not result:
        parser.error("No predictions found. Run multitask.external first.")
    output = args.root / RESULT
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(encoded(result))
    for name, value in result.items():
        shares = {
            k: f"{value[k]['false']} false, {100 * (value[k]['share_taught'] or 0):.1f}% taught"
            for k in TYPES
        }
        print(name, json.dumps(shares))


if __name__ == "__main__":
    main()
