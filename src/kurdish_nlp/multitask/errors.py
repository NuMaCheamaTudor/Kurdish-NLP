"""Qualitative error analysis on *development* predictions.

    python -m kurdish_nlp.multitask.errors joint 1729     # examples from one run
    python -m kurdish_nlp.multitask.errors summary        # all runs, counts only

Development data is used so that reading errors cannot influence test results.
Corpus sentences are printed only as short windows around an error.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from kurdish_nlp.corpora.releases import encoded
from kurdish_nlp.ner.dataset import spans

from . import experiment
from .experiment import run_directory
from .results import CONFIG, OUTPUT
from .tasks import TASKS, records

WINDOW = 3


def excerpt(tokens: list[str], start: int, stop: int) -> str:
    left = tokens[max(0, start - WINDOW) : start]
    right = tokens[stop : stop + WINDOW]
    return " ".join([*left, "[", *tokens[start:stop], "]", *right])


def entity_errors(rows, predictions) -> tuple[Counter, dict[str, list]]:
    """Each wrong prediction or missed entity gets exactly one category."""
    totals, examples = Counter(), {}
    for row, prediction in zip(rows, predictions, strict=True):
        gold, guess = set(spans(row["labels"])), set(spans(prediction["labels"]))
        totals["correct"] += len(gold & guess)
        missed, wrong = gold - guess, guess - gold

        def note(category, item, detail, tokens=row["tokens"]):
            totals[category] += 1
            examples.setdefault(category, []).append(
                {"text": excerpt(tokens, item[0], item[1]), "detail": detail}
            )

        for item in sorted(wrong):
            overlapping = [g for g in missed if g[0] < item[1] and item[0] < g[1]]
            same = next((g for g in overlapping if g[:2] == item[:2]), None)
            if same:
                note("wrong type", item, f"{same[2]} read as {item[2]}")
            elif overlapping:
                other = overlapping[0]
                kind = (
                    "wrong boundary"
                    if other[2] == item[2]
                    else "wrong boundary and type"
                )
                note(kind, item, f"{other[2]} read as {item[2]}")
            else:
                note("spurious", item, item[2])
        for item in sorted(missed):
            if not any(p[0] < item[1] and item[0] < p[1] for p in wrong):
                note("missed", item, item[2])
    return totals, examples


def tag_errors(rows, predictions) -> tuple[Counter, dict[str, list]]:
    totals, examples = Counter(), {}
    for row, prediction in zip(rows, predictions, strict=True):
        for i, (gold, guess) in enumerate(zip(row["labels"], prediction["labels"])):
            if gold is None:
                continue
            if gold == guess:
                totals["correct"] += 1
                continue
            name = f"{gold} read as {guess}"
            totals[name] += 1
            examples.setdefault(name, []).append(
                {"text": excerpt(row["tokens"], i, i + 1), "detail": name}
            )
    return totals, examples


def analyse(root: Path, arm: str, seed: int, shown: int = 3) -> dict:
    config = experiment.resolve(experiment.load_config(root, CONFIG), arm, seed)
    result = {}
    for task in config["evaluate"]:
        if TASKS[task].kind == "lid":
            continue
        path = run_directory(root, arm, seed) / f"predictions-dev-{task}.jsonl"
        predictions = [json.loads(x) for x in path.read_text("utf-8").splitlines()]
        rows = records(root, task, "dev")
        count = entity_errors if TASKS[task].kind == "ner" else tag_errors
        totals, examples = count(rows, predictions)
        wrong = [(k, n) for k, n in totals.most_common() if k != "correct"][:8]
        result[task] = {
            "correct": totals["correct"],
            "errors": sum(n for k, n in totals.items() if k != "correct"),
            "categories": {k: n for k, n in wrong},
            # Evenly spaced examples, not a hand-picked selection.
            "examples": {
                k: examples[k][:: max(1, len(examples[k]) // shown)][:shown]
                for k, _ in wrong
            },
        }
    return result


def summarize(root: Path) -> dict:
    """task -> arm -> mean number of errors per seed. Holds no corpus text."""
    config, result = experiment.load_config(root, CONFIG), {}
    for arm, spec in config["arms"].items():
        if spec.get("pilot"):
            continue
        for task in experiment.resolve(config, arm, 0)["evaluate"]:
            kind, seeds = TASKS[task].kind, config["seeds"]
            totals = Counter()
            rows = records(root, task, "dev")
            if kind == "lid":  # One label per text; read it like a one-word record.
                rows = [{"tokens": ["-"], "labels": [r["labels"]]} for r in rows]
            for seed in seeds:
                path = run_directory(root, arm, seed) / f"predictions-dev-{task}.jsonl"
                lines = path.read_text("utf-8").splitlines()
                count = entity_errors if kind == "ner" else tag_errors
                totals.update(count(rows, [json.loads(x) for x in lines])[0])
            correct = totals.pop("correct", 0)
            result.setdefault(task, {})[arm] = {
                "correct": correct / len(seeds),
                "errors": totals.total() / len(seeds),
                "categories": {k: n / len(seeds) for k, n in totals.most_common(10)},
            }
    return result


def markdown(result: dict) -> str:
    names = {"ckb-ner": "Sorani NER", "kmr-ner": "Kurmanji NER", "ckb-pos": "Sorani POS",
             "kmr-pos": "Kurmanji POS", "lid": "Language ID"}  # fmt: skip
    lines = [
        "# Error analysis: dev data",
        "",
        "Generated by `python -m kurdish_nlp.multitask.errors summary`. Do not edit by hand.",
        "Mean number of errors per run over all seeds. Every wrong or missed entity has",
        "exactly one category. For tags, the six most frequent confusions are shown.",
        "",
    ]
    for task, arms in result.items():
        lines += [f"## {names[task]}", ""]
        if TASKS[task].kind == "ner":
            order = (
                "spurious",
                "missed",
                "wrong boundary",
                "wrong type",
                "wrong boundary and type",
            )
            lines += [
                f"| System | Correct | {' | '.join(k.capitalize() for k in order)} |",
                f"| --- |{' ---: |' * (len(order) + 1)}",
            ]
            for arm, v in arms.items():
                cells = [f"{v['categories'].get(k, 0):.0f}" for k in order]
                lines.append(f"| `{arm}` | {v['correct']:.0f} | {' | '.join(cells)} |")
        else:
            lines += ["| System | Errors | Most frequent |", "| --- | ---: | --- |"]
            for arm, v in arms.items():
                top = ", ".join(
                    f"{k} {n:.0f}" for k, n in list(v["categories"].items())[:6]
                )
                lines.append(f"| `{arm}` | {v['errors']:.0f} | {top} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", help="an arm, or 'summary'")
    parser.add_argument("seed", type=int, nargs="?")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if args.arm == "summary":
        result, output = summarize(args.root), args.root / OUTPUT
        output.mkdir(parents=True, exist_ok=True)
        (output / "errors-dev.json").write_bytes(encoded(result))
        (output / "errors-dev.md").write_text(markdown(result), "utf-8")
        return
    if args.seed is None:
        parser.error("a seed is required for a single run")
    print(
        json.dumps(
            analyse(args.root, args.arm, args.seed), ensure_ascii=False, indent=1
        )
    )


if __name__ == "__main__":
    main()
