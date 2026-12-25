"""Sorani NER systems trained on Adyan, scored against human AgaCKNER labels.

The three-type mapping is fixed in docs/research/evaluation-protocol.md (RQ5).
Nothing here trains, tunes or selects a model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from kurdish_nlp.corpora.releases import encoded, load
from kurdish_nlp.ner.dataset import spans
from kurdish_nlp.ner.evaluation import metrics as entity_metrics

from . import experiment
from .evaluation import headline, interval
from .tasks import records

RELEASE = "sorani-ner-external-v1.0"
OUTPUT = Path("artifacts/multitask/external")
TYPES = ("LOC", "ORG", "PER")
MAPPING = {
    "PER": "PER",
    "LOC": "LOC",
    "COUNTRY": "LOC",
    "ORG": "ORG",
    "POLITICAL_PARTY": "ORG",
}


def coarse(labels: list[str]) -> set[tuple[int, int, str]]:
    """Entities of the shared three-type inventory; every other type is dropped."""
    return {(a, b, MAPPING[k]) for a, b, k in spans(labels) if k in MAPPING}


def score(rows: list[dict], predicted: list[list[str]]) -> dict:
    gold = [coarse(r["labels"]) for r in rows]
    guess = [coarse(p) for p in predicted]

    def counts(left, right):
        pairs = zip(left, right, strict=True)
        return np.array([(len(g & p), len(p - g), len(g - p)) for g, p in pairs], float)

    def untyped(sets):
        return [{(a, b) for a, b, _ in s} for s in sets]

    typed, boundary = counts(gold, guess), counts(untyped(gold), untyped(guess))
    detail = entity_metrics(gold, guess, list(TYPES))
    detail.pop("error_examples")
    return {
        "records": len(rows),
        "headline": float(headline("ner", typed.sum(0))),
        "headline_metric": "micro entity F1 (PER, LOC, ORG)",
        "confidence_interval_95": interval("ner", typed),
        "boundary_only_f1": float(headline("ner", boundary.sum(0))),
        **detail,
    }


def released_v2(root: Path, device: str):
    from spacy.tokens import Doc

    from kurdish_nlp.ner.deployment import load_pipeline

    nlp = load_pipeline(root / "models/ner/sorani-ner-v2", device=device)

    def label(rows):
        outputs = []
        docs = (Doc(nlp.vocab, words=r["tokens"]) for r in rows)
        for doc in nlp.pipe(docs, batch_size=16):
            tags = ["O"] * len(doc)
            for entity in doc.ents:
                tags[entity.start] = f"B-{entity.label_}"
                for i in range(entity.start + 1, entity.end):
                    tags[i] = f"I-{entity.label_}"
            outputs.append(tags)
        return outputs

    return label


def classical(root: Path, name: str, system: str):
    from .classical import SYSTEMS, Linear, lexicon_ner

    train = records(root, "ckb-ner", "train", limit=SYSTEMS[name].get("limit"))
    if system == "lexicon":
        return lambda rows: lexicon_ner(train, rows)
    # Regularization was already chosen on Adyan dev by the classical baseline run.
    chosen = json.loads(
        (root / f"artifacts/multitask/classical/{name}-dev.json").read_text("utf-8")
    )["linear"]["alpha"]
    model = Linear("ckb-ner", chosen)
    model.fit(train, model.matrix(train))
    return lambda rows: model.predict(rows, model.matrix(rows))


def multitask(root: Path, arm: str, seed: int, device: str):
    from .evaluation import predict

    model, config, target, _ = experiment.load_run(root, arm, seed, device)
    tokenizer = experiment.tokenizer_for(root)

    def label(rows):
        settings = {"device": target, "max_subwords": config["max_subwords"]}
        # The model never sees the human labels, and some of their types are unknown to it.
        blind = [r | {"labels": [None] * len(r["tokens"])} for r in rows]
        output = predict(model, tokenizer, blind, "ckb-ner", **settings)
        return [p["labels"] for p in output]

    return label


def systems(root: Path) -> list[str]:
    frozen = json.loads((root / experiment.LOCK).read_text("utf-8"))
    names = [
        f"{s}:{n}" for n in ("ckb-ner", "ckb-ner-full") for s in ("lexicon", "linear")
    ]
    runs = [n for n, r in frozen["runs"].items() if "ckb-ner" in r["development"]]
    return [*names, "released-v2", *sorted(runs)]


def evaluate(root: Path, name: str, device: str = "auto") -> dict:
    """Requires the selection lock. An existing result is never replaced."""
    frozen = json.loads((root / experiment.LOCK).read_text("utf-8"))["runs"]
    output = root / OUTPUT / f"{name.replace(':', '-')}.json"
    if output.exists():
        raise FileExistsError(f"{output.name} already exists")
    if name == "released-v2":
        label = released_v2(root, "cpu" if device == "auto" else device)
    elif ":" in name:
        system, _, pool = name.partition(":")
        label = classical(root, pool, system)
    else:
        label = multitask(root, frozen[name]["arm"], frozen[name]["seed"], device)
    result, predictions = {"system": name}, {}
    for key, rows in (
        ("agackner", load(root, RELEASE, "test")),
        ("adyan_test_three_types", records(root, "ckb-ner", "test")),
    ):
        predictions[key] = label(rows)
        result[key] = score(rows, predictions[key])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".predictions.json").write_text(json.dumps(predictions))
    output.write_bytes(encoded(result))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="default: every registered system")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    for name in args.names or systems(args.root):
        try:
            result = evaluate(args.root, name, args.device)
        except FileExistsError as error:
            print(f"SKIP {error}", flush=True)
            continue
        keys = ("agackner", "adyan_test_three_types")
        scores = {k: round(100 * result[k]["headline"], 2) for k in keys}
        print(f"DONE {name} {json.dumps(scores)}", flush=True)


if __name__ == "__main__":
    main()
