"""Scores of the locked parser runs on the 500 sentences that people verified."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kurdish_nlp.corpora.releases import encoded, load

from .data import RELEASE, rows
from .evaluation import (
    COLUMNS,
    Baseline,
    by_relation,
    counts,
    difference,
    errors,
    interval,
    on_words,
    scores,
)
from .experiment import LOCK, RUNS, read_predictions

OUTPUT = Path("docs/research/results/parsing")
NAMES = {
    "upos": "UPOS",
    "ufeats": "UFeats",
    "uas": "UAS",
    "las": "LAS",
    "las_subtypes": "LAS with subtypes",
}


def conllu(records: list[dict], predictions: list[dict] | None = None) -> str:
    """CoNLL-U text, for checking the scores with the official CoNLL 2018 script."""
    lines = []
    for number, record in enumerate(records):
        guess = predictions[number] if predictions else record
        tags = guess["upos"] if predictions else record["labels"]
        lines.append(f"# sent_id = {record['id']}")
        for i, form in enumerate(record["tokens"]):
            lines.append(
                "\t".join(
                    (str(i + 1), form, "_", tags[i], "_", guess["features"][i],
                     str(guess["heads"][i]), guess["relations"][i], "_", "_")
                )
            )  # fmt: skip
        lines.append("")
    return "\n".join(lines) + "\n"


def system(gold: list[dict], by_seed: dict[int, list[dict]]) -> dict:
    """Mean over seeds, with an interval that resamples sentences."""
    result, runs = {}, list(by_seed.values())
    for name, marks in (("all_words", True), ("without_punctuation", False)):
        tables = [counts(gold, r, punctuation=marks) for r in runs]
        each = [scores(t) for t in tables]
        result[name] = {
            "mean": {c: float(np.mean([e[c] for e in each])) for c in COLUMNS},
            "spread": {
                c: float(np.std([e[c] for e in each], ddof=1))
                if len(each) > 1
                else None
                for c in COLUMNS
            },
            "interval": interval(tables),
        }
    result["by_seed"] = {str(s): scores(counts(gold, r)) for s, r in by_seed.items()}
    return result | {"seeds": len(runs)}


def collect(root: Path) -> dict:
    gold = load(root, RELEASE, "test")
    locked = json.loads((root / LOCK).read_text("utf-8"))["runs"]
    groups, development = {}, {}
    for name, entry in locked.items():
        found = read_predictions(root / RUNS / name / "predictions-test.jsonl")
        groups.setdefault(entry["arm"], {})[entry["seed"]] = found
        run = json.loads((root / RUNS / name / "run.json").read_text("utf-8"))
        development[name] = run["development"]["all_words"]
    training, readable = rows(root, "train"), rows(root, "test")
    baseline = Baseline(training)
    baseline.fit_direction(rows(root, "dev"))
    groups["baseline"] = {0: [baseline.predict(r) for r in readable]}
    known = {t for r in training for t in r["tokens"]}
    words = [t for r in readable for t in r["tokens"]]
    return {
        "release": RELEASE,
        "sentences": len(gold),
        "words": len(words),
        "words_not_in_training": sum(w not in known for w in words),
        "scores_on_unseen_words": {
            name: on_words(
                readable, list(groups[name].values()), lambda w: w not in known
            )
            for name in ("parser", "baseline")
        },
        "systems": {name: system(gold, runs) for name, runs in groups.items()},
        "development_on_llm_labels": development,
        "errors": errors(gold, list(groups["parser"].values())),
        "parser_minus_baseline": difference(
            [counts(gold, r) for r in groups["parser"].values()],
            [counts(gold, groups["baseline"][0])],
        ),
        "relations": by_relation(gold, list(groups["parser"].values())),
    }


def markdown(value: dict) -> str:
    lines = [
        f"{value['sentences']} verified sentences, {value['words']:,} words, given words.",
        "",
        "| System | Seeds | " + " | ".join(NAMES.values()) + " |",
        "| --- | ---: |" + " ---: |" * len(NAMES),
    ]
    for name, found in value["systems"].items():
        cells = []
        for c in COLUMNS:
            low, high = found["all_words"]["interval"][c]
            mean = found["all_words"]["mean"][c]
            cells.append(f"{100 * mean:.1f} ({100 * low:.1f} to {100 * high:.1f})")
        lines.append(f"| {name} | {found['seeds']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(root: Path) -> None:
    value, output = collect(root), root / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    (output / "test.json").write_bytes(encoded(value))
    (output / "test.md").write_text(markdown(value))
    print(markdown(value))
