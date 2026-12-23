"""Aggregate finished runs into tables, corrected comparisons and figures.

    python -m kurdish_nlp.multitask.results dev|test

Every number is recomputed from saved per-sentence predictions or read from a
run's own result file. Missing runs are listed, never filled in.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from kurdish_nlp.corpora.releases import encoded

from . import experiment
from .evaluation import headline, interval, paired_difference
from .tasks import TASKS, records

CONFIG = Path("configs/multitask/experiments-v1.json")
OUTPUT = Path("docs/research/results")
# (question, task, left arm, right arm); positive differences favour ``left``.
PRIMARY = (
    ("RQ1", "ckb-ner", "joint", "single-ckb-ner"),
    ("RQ1", "kmr-ner", "joint", "single-kmr-ner"),
    ("RQ1", "ckb-pos", "joint", "single-ckb-pos"),
    ("RQ1", "kmr-pos@ud", "joint", "pos-donors-kmr"),
)
SECONDARY = (
    ("RQ2", "kmr-pos@ud", "pos-shared", "pos-donors-kmr"),
    ("RQ3", "kmr-ner", "kmr-ner-100-from-v2", "kmr-ner-100"),
    ("RQ3", "kmr-ner", "kmr-ner-500-from-v2", "kmr-ner-500"),
    ("RQ3", "kmr-ner", "kmr-ner-2000-from-v2", "kmr-ner-2000"),
    ("RQ3", "kmr-ner", "kmr-ner-from-v2", "single-kmr-ner"),
    ("RQ4", "kmr-pos@ud", "pos-shared-latin", "pos-shared"),
)
NAMES = {
    "ckb-ner": "Sorani NER",
    "kmr-ner": "Kurmanji NER",
    "ckb-pos": "Sorani POS",
    "kmr-pos@ud": "Kurmanji POS (UD)",
    "kmr-pos@bezeyni": "Kurmanji POS (Bezeyni)",
    "lid": "Language ID",
}
PREFIX = {"ud": "ud-kmr-", "bezeyni": "bezeyni-"}


def counts(root: Path, arm: str, seed: int, task: str, split: str) -> np.ndarray:
    base, _, part = task.partition("@")
    values = experiment.counts_for(root, arm, seed, base, split)
    if not part:
        return values
    keep = [r["id"].startswith(PREFIX[part]) for r in records(root, base, split)]
    return values[np.array(keep)]


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the original order."""
    order = np.argsort(p_values)
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def load_results(root: Path, split: str) -> tuple[dict, list[str]]:
    """arm -> seed -> task -> report."""
    config = experiment.load_config(root, CONFIG)
    found, missing = {}, []
    for arm, spec in config["arms"].items():
        if spec.get("pilot"):
            continue
        for seed in config["seeds"]:
            directory = experiment.run_directory(root, arm, seed)
            path = directory / ("run.json" if split == "dev" else "test.json")
            if not path.is_file():
                missing.append(f"{arm}-s{seed}")
                continue
            value = json.loads(path.read_text("utf-8"))
            value = value["development"] if split == "dev" else value
            found.setdefault(arm, {})[seed] = value
    return found, missing


def summarize(root: Path, found: dict, split: str) -> dict:
    table = {}
    for arm, by_seed in found.items():
        for task in next(iter(by_seed.values())):
            if task not in NAMES:
                continue
            scores = {s: r[task]["headline"] for s, r in by_seed.items()}
            runs = [counts(root, arm, s, task, split) for s in by_seed]
            macro = [r[task]["macro_f1"] for r in by_seed.values()]
            table.setdefault(task, {})[arm] = {
                "seeds": {str(s): v for s, v in scores.items()},
                "mean": float(np.mean(list(scores.values()))),
                "std": float(np.std(list(scores.values()), ddof=1))
                if len(scores) > 1
                else None,
                "macro_f1_mean": float(np.mean(macro)),
                "test_sampling_interval_95": pooled_interval(task, runs),
            }
    return table


def pooled_interval(task: str, runs: list[np.ndarray]) -> dict:
    """Bootstrap over sentences of the seed-averaged score."""
    from .evaluation import resample

    kind = TASKS[task.partition("@")[0]].kind
    if len(runs) == 1:
        return interval(kind, runs[0])
    draws = resample(len(runs[0]), 2000, 1729)
    scores = np.mean([headline(kind, draws @ c) for c in runs], axis=0)
    low, high = np.percentile(scores, [2.5, 97.5])
    return {"low": float(low), "high": float(high), "samples": 2000}


def compare(root: Path, found: dict, plan, split: str) -> list[dict]:
    rows = []
    for question, task, left, right in plan:
        seeds = sorted(set(found.get(left, {})) & set(found.get(right, {})))
        if not seeds:
            continue
        kind = TASKS[task.partition("@")[0]].kind
        value = paired_difference(
            kind,
            [counts(root, left, s, task, split) for s in seeds],
            [counts(root, right, s, task, split) for s in seeds],
        )
        per_seed = [
            found[left][s][task]["headline"] - found[right][s][task]["headline"]
            for s in seeds
        ]
        rows.append(
            {"question": question, "task": task, "left": left, "right": right}
            | value
            | {"seeds": seeds, "difference_by_seed": per_seed}
        )
    return rows


def build(root: Path, split: str) -> dict:
    found, missing = load_results(root, split)
    primary = compare(root, found, PRIMARY, split)
    for row, p in zip(primary, holm([r["p_two_sided"] for r in primary])):
        row["p_holm"] = p
    classical = {}
    for path in sorted(
        (root / "artifacts/multitask/classical").glob(f"*-{split}.json")
    ):
        value = json.loads(path.read_text("utf-8"))
        classical[path.stem.removesuffix(f"-{split}")] = {
            k: {"headline": v["headline"], "interval": v["confidence_interval_95"]}
            for k, v in value.items()
            if isinstance(v, dict)
        }
    external = {}
    if split == "test":
        for path in sorted((root / "artifacts/multitask/external").glob("*.json")):
            if path.name.endswith(".predictions.json"):
                continue
            value = json.loads(path.read_text("utf-8"))
            external[value["system"]] = {
                k: {
                    n: value[k][n]
                    for n in ("headline", "boundary_only_f1", "confidence_interval_95")
                }
                for k in ("agackner", "adyan_test_three_types")
            }
    return {
        "split": split,
        "missing_runs": missing,
        "scores": summarize(root, found, split),
        "primary": primary,
        "secondary": compare(root, found, SECONDARY, split),
        "classical": classical,
        "external": external,
    }


def pct(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{100 * value:.{digits}f}"


def markdown(result: dict) -> str:
    lines = [
        f"# Results: {result['split']} data",
        "",
        "Generated by `python -m kurdish_nlp.multitask.results`. Do not edit by hand.",
        "NER scores are micro entity F1, others are accuracy, in percent. Intervals are",
        "95% bootstrap intervals over sentences and do not cover training-seed variation.",
        "",
    ]
    if result["missing_runs"]:
        lines += [f"**Missing runs:** {', '.join(result['missing_runs'])}", ""]
    for task, arms in result["scores"].items():
        lines += [
            f"## {NAMES[task]}",
            "",
            "| System | Mean | SD | Per seed | 95% interval | Macro F1 |",
            "| --- | ---: | ---: | --- | --- | ---: |",
        ]
        for arm, v in sorted(arms.items(), key=lambda item: -item[1]["mean"]):
            bounds = v["test_sampling_interval_95"]
            seeds = ", ".join(pct(x) for x in v["seeds"].values())
            lines.append(
                f"| `{arm}` | {pct(v['mean'])} | {pct(v['std'])} | {seeds} | "
                f"{pct(bounds['low'])} to {pct(bounds['high'])} | {pct(v['macro_f1_mean'])} |"
            )
        base, _, part = task.partition("@")
        for name, systems in result["classical"].items():
            if name.removesuffix("-full") != base:
                continue
            for system in ("lexicon", "linear"):
                value = systems.get(f"{system}@{part}" if part else system)
                if value:
                    low, high = value["interval"]["low"], value["interval"]["high"]
                    label = f"{system}, all training data" if "full" in name else system
                    lines.append(
                        f"| {label} (no neural network) | {pct(value['headline'])} | - | - "
                        f"| {pct(low)} to {pct(high)} | - |"
                    )
        lines.append("")
    for title, key in (
        ("Primary comparisons", "primary"),
        ("Secondary comparisons", "secondary"),
    ):
        if not result[key]:
            continue
        last = "Holm p" if key == "primary" else "p (uncorrected)"
        lines += [
            f"## {title}",
            "",
            f"| Question | Task | Comparison | Difference (points) | 95% interval | Per seed | {last} |",
            "| --- | --- | --- | ---: | --- | --- | ---: |",
        ]
        for r in result[key]:
            p = r.get("p_holm", r["p_two_sided"])
            seeds = ", ".join(f"{100 * d:+.2f}" for d in r["difference_by_seed"])
            lines.append(
                f"| {r['question']} | {NAMES[r['task']]} | `{r['left']}` - `{r['right']}` | "
                f"{100 * r['difference']:+.2f} | {100 * r['low']:+.2f} to {100 * r['high']:+.2f} | "
                f"{seeds} | {p:.4f} |"
            )
        lines.append("")
    if result["external"]:
        lines += [
            "## RQ5: Sorani NER against human labels",
            "",
            "Micro F1 on PER, LOC and ORG after the registered mapping.",
            "",
            "| System | Adyan test | AgaCKNER | 95% interval | AgaCKNER, boundaries only |",
            "| --- | ---: | ---: | --- | ---: |",
        ]
        for name, v in result["external"].items():
            aga = v["agackner"]
            low, high = (aga["confidence_interval_95"][k] for k in ("low", "high"))
            lines.append(
                f"| `{name}` | {pct(v['adyan_test_three_types']['headline'])} | "
                f"{pct(aga['headline'])} | {pct(low)} to {pct(high)} | "
                f"{pct(aga['boundary_only_f1'])} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    result = build(args.root, args.split)
    output = args.root / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{args.split}.json").write_bytes(encoded(result))
    (output / f"{args.split}.md").write_text(markdown(result), "utf-8")
    from .figures import draw

    names = draw(result, output / "figures")
    print(json.dumps({"missing": len(result["missing_runs"]), "figures": names}))


if __name__ == "__main__":
    main()
