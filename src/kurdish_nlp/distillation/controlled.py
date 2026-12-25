"""What each training method does with label errors whose place is known.

    python -m kurdish_nlp.distillation.controlled

The models were trained on Kurmanji NER labels that ``noise.corrupt`` damaged. Here
they are scored on the clean human development labels. No test data is used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from kurdish_nlp.corpora.releases import encoded
from kurdish_nlp.multitask import experiment as study
from kurdish_nlp.multitask.classical import key
from kurdish_nlp.multitask.evaluation import (
    headline,
    paired_difference,
    sentence_counts,
)
from kurdish_nlp.multitask.tasks import records
from kurdish_nlp.ner.dataset import spans

from . import experiment

CONFIG = Path("configs/distillation/controlled-noise-v1.json")
REPORT = Path("docs/research/results/distillation/controlled-noise.json")
CLEAN = "single-kmr-ner"
MARGIN = 0.003  # Registered: below this, the simpler method is used.
CANDIDATES = ("sys-trust", "sys-trust-referee", "sys-trust-referee-gce")


def predictions(directory: Path, rows: list[dict]) -> list[dict]:
    path = directory / "predictions-dev-kmr-ner.jsonl"
    result = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    if [r["id"] for r in rows] != [p["id"] for p in result]:
        raise ValueError(f"{path} does not match the development data")
    return result


def errors(rows: list[dict], predicted: list[dict], forms: dict[str, set]) -> dict:
    """Errors of the three injected kinds, on damaged word forms and on others.

    false_person   unlabelled words that are called a person
    wrong_type     places, organizations and other names that are called a person
    missing        entities for which nothing at all is predicted
    """
    names = [f"{k}/{part}" for k in forms for part in ("damaged", "other")]
    wrong, seen = dict.fromkeys(names, 0), dict.fromkeys(names, 0)

    def add(kind: str, form: str, error: bool) -> None:
        name = f"{kind}/{'damaged' if form in forms[kind] else 'other'}"
        seen[name] += 1
        wrong[name] += error

    for row, prediction in zip(rows, predicted, strict=True):
        guess = [x[2:] or "O" for x in prediction["labels"]]
        for i, (token, gold) in enumerate(zip(row["tokens"], row["labels"])):
            if gold == "O" and token.isalpha():
                add("false_person", key(token), guess[i] == "PER")
        for a, b, kind in spans(row["labels"]):
            form = " ".join(key(t) for t in row["tokens"][a:b])
            if kind != "PER":
                add("wrong_type", form, "PER" in guess[a:b])
            add("missing", form, set(guess[a:b]) == {"O"})
    return {
        n: {"errors": wrong[n], "cases": seen[n], "rate": wrong[n] / max(1, seen[n])}
        for n in names
    }


def choose(scores: dict[str, dict[int, float]]) -> str:
    """The registered rule for arm E; candidates are ordered simple to complex."""
    means = {a: float(np.mean(list(scores[a].values()))) for a in CANDIDATES}
    best = max(means.values())
    return next(a for a in CANDIDATES if best - means[a] < MARGIN)


def analyse(root: Path) -> dict:
    config = experiment.load_config(root, CONFIG)
    rows = records(root, "kmr-ner", "dev")
    damage = {}
    for arm, spec in config["arms"].items():
        path = experiment.run_directory(root, arm, 1729) / "corruption.json"
        if path.is_file():
            damage[spec["corruption"]] = json.loads(path.read_text("utf-8"))
    forms = {k: set(v) for k, v in damage["systematic"]["forms"].items()}
    arms = {
        CLEAN: study.run_directory,
        **dict.fromkeys(config["arms"], experiment.run_directory),
    }
    counts, result, scores = {}, {}, {}
    for arm, place in arms.items():
        entries = {}
        for seed in config["seeds"]:
            directory = place(root, arm, seed)
            if not (directory / "run.json").is_file():
                continue
            predicted = predictions(directory, rows)
            counts.setdefault(arm, {})[seed] = sentence_counts("ner", rows, predicted)
            run = json.loads((directory / "run.json").read_text("utf-8"))
            score = float(headline("ner", counts[arm][seed].sum(0)))
            if abs(score - run["development"]["kmr-ner"]["headline"]) > 1e-9:
                raise ValueError(
                    f"{directory.name}: the recorded score is not repeated"
                )
            scores.setdefault(arm, {})[seed] = score
            entries[str(seed)] = {
                "f1": score,
                "per_label": {
                    k: {m: v[m] for m in ("precision", "recall", "f1")}
                    for k, v in run["development"]["kmr-ner"]["per_label"].items()
                },
                "errors": errors(rows, predicted, forms),
            }
        if entries:
            result[arm] = {"mean_f1": float(np.mean([e["f1"] for e in entries.values()])),
                           "seeds": entries}  # fmt: skip
    comparisons = []
    for arm in config["arms"]:
        prefix = arm.partition("-")[0]
        for other in (f"{prefix}-ce", f"{prefix}-kd"):
            seeds = sorted(set(counts.get(arm, {})) & set(counts.get(other, {})))
            if arm != other and seeds:
                value = paired_difference(
                    "ner",
                    [counts[arm][s] for s in seeds],
                    [counts[other][s] for s in seeds],
                )
                comparisons.append(
                    {"left": arm, "right": other, "seeds": seeds, **value}
                )
    report = {
        "damage": {
            k: {x: y for x, y in v.items() if x != "forms"} for k, v in damage.items()
        },
        "damaged_forms": {k: len(v) for k, v in forms.items()},
        "arms": result,
        "comparisons": comparisons,
    }
    if all(len(scores.get(a, {})) == len(config["seeds"]) for a in CANDIDATES):
        report["chosen_for_arm_E"] = choose(scores)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    root = parser.parse_args().root
    report = analyse(root)
    (root / REPORT).parent.mkdir(parents=True, exist_ok=True)
    (root / REPORT).write_bytes(encoded(report))
    kinds = ("false_person", "wrong_type", "missing")
    print(
        f"{'arm':24} seeds    F1 | rate on damaged forms (other forms): {', '.join(kinds)}"
    )
    for arm, value in report["arms"].items():
        cells = []
        for kind in kinds:
            damaged, other = (
                np.mean(
                    [
                        s["errors"][f"{kind}/{p}"]["rate"]
                        for s in value["seeds"].values()
                    ]
                )
                for p in ("damaged", "other")
            )
            cells.append(f"{100 * damaged:5.1f} ({100 * other:4.1f})")
        print(
            f"{arm:24} {len(value['seeds'])}    {100 * value['mean_f1']:.2f} | {'  '.join(cells)}"
        )
    print("arm E:", report.get("chosen_for_arm_E", "not decided yet"))


if __name__ == "__main__":
    main()
