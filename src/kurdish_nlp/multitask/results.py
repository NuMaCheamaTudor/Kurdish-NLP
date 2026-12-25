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
from .evaluation import (
    headline,
    interval,
    paired_difference,
    resample,
    sentence_counts,
)
from .tasks import TASKS, records

CONFIG = Path("configs/multitask/experiments-v1.json")
EXPLORATORY = (
    Path("configs/multitask/ablations-v1.json"),
    Path("configs/multitask/budget-v1.json"),
    Path("configs/multitask/robustness-v1.json"),
)
OUTPUT = Path("docs/research/results")
LANGID = Path("artifacts/langid/experiments/baseline-v1")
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
# Does the neural single-task model beat systems without a neural network that
# saw the same training records?
AGAINST_BASELINES = (
    ("ckb-ner", "single-ckb-ner"),
    ("kmr-ner", "single-kmr-ner"),
    ("ckb-pos", "single-ckb-pos"),
    ("kmr-pos@ud", "single-kmr-pos"),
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
    return values[selected(root, base, part, split)] if part else values


def selected(root: Path, base: str, part: str, split: str) -> np.ndarray:
    return np.array(
        [r["id"].startswith(PREFIX[part]) for r in records(root, base, split)]
    )


def baseline_files(root: Path, split: str) -> dict[str, dict[str, Path]]:
    """pool -> system -> metrics file, for every system without a neural network."""
    found: dict[str, dict[str, Path]] = {}
    for folder, systems in (("classical", ("lexicon", "linear")), ("crf", ("crf",))):
        directory = root / "artifacts/multitask" / folder
        for path in sorted(directory.glob(f"*-{split}.json")):
            pool = found.setdefault(path.stem.removesuffix(f"-{split}"), {})
            pool.update(dict.fromkeys(systems, path))
    return found


def baseline_counts(root: Path, path: Path, system: str, task: str, split: str):
    base, _, part = task.partition("@")
    stored = json.loads(path.with_suffix(".predictions.json").read_text("utf-8"))
    guesses = [{"labels": x} for x in stored[system]]
    values = sentence_counts(TASKS[base].kind, records(root, base, split), guesses)
    return values[selected(root, base, part, split)] if part else values


def seed_aware_interval(kind: str, left: list, right: list, samples=5000) -> dict:
    """Resample training seeds as well as sentences.

    With three seeds this still understates seed variation. It is a sensitivity
    check on the registered interval, not a replacement for it.
    """
    draws, rng = resample(len(left[0]), samples, 1729), np.random.default_rng(1729)

    def score(runs):
        by_seed = np.stack([headline(kind, draws @ c) for c in runs])
        chosen = rng.integers(len(runs), size=(len(runs), samples))
        return by_seed[chosen, np.arange(samples)].mean(0)

    low, high = np.percentile(score(left) - score(right), [2.5, 97.5])
    return {"low": float(low), "high": float(high)}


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


def familiarity(reports: list[dict]) -> dict | None:
    """Mean score on names or words that occur in the training data and on new ones."""
    found = {}
    for part in ("seen", "unseen"):
        values = [
            r["recall_by_training_mention"][part]
            if "recall_by_training_mention" in r
            else r.get(f"accuracy_{part}_words")
            for r in reports
        ]
        scores = [v.get("recall", v.get("accuracy")) for v in values if v]
        if len(scores) != len(reports) or None in scores:
            return None
        found[part] = float(np.mean(scores))
        found[f"{part}_items"] = values[0]["support"]
    return found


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
                "familiarity": familiarity([r[task] for r in by_seed.values()]),
            }
    return table


def pooled_interval(task: str, runs: list[np.ndarray]) -> dict:
    """Bootstrap over sentences of the seed-averaged score."""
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
        runs = [
            [counts(root, arm, s, task, split) for s in seeds] for arm in (left, right)
        ]
        value = paired_difference(kind, *runs)
        value["interval_with_seeds"] = seed_aware_interval(kind, *runs)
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


def compare_baselines(root: Path, found: dict, files: dict, split: str) -> list[dict]:
    rows = []
    for task, arm in AGAINST_BASELINES:
        base = task.partition("@")[0]
        kind = TASKS[base].kind
        for system in ("linear", "crf"):
            path = files.get(base, {}).get(system)
            if arm not in found or path is None:
                continue
            seeds = sorted(found[arm])
            left = [counts(root, arm, s, task, split) for s in seeds]
            right = [baseline_counts(root, path, system, task, split)]
            other = float(headline(kind, right[0].sum(0)))
            value = paired_difference(kind, left, right)
            value["interval_with_seeds"] = seed_aware_interval(kind, left, right)
            rows.append(
                {"question": "Baseline", "task": task, "left": arm, "right": system}
                | value
                | {
                    "seeds": seeds,
                    "difference_by_seed": [
                        found[arm][s][task]["headline"] - other for s in seeds
                    ],
                }
            )
    return rows


def ablations(root: Path) -> list[dict]:
    """Exploratory variants on development data, one seed each.

    A variant is compared with every system in its ``references``: another arm
    with the same seed, or a baseline without a neural network.
    """
    files, rows = baseline_files(root, "dev"), []

    def reference_counts(name: str, seed: int, task: str):
        if name in ("lexicon", "linear", "crf"):
            path = files.get(task.partition("@")[0], {}).get(name)
            return path and baseline_counts(root, path, name, task, "dev")
        # A reference may cover only some of the variant's tasks.
        file = f"predictions-dev-{task.partition('@')[0]}.jsonl"
        path = experiment.run_directory(root, name, seed) / file
        return counts(root, name, seed, task, "dev") if path.is_file() else None

    for config in (experiment.load_config(root, path) for path in EXPLORATORY):
        for arm, spec in config["arms"].items():
            for seed in config["seeds"]:
                path = experiment.run_directory(root, arm, seed) / "run.json"
                if not path.is_file():
                    continue
                variant = json.loads(path.read_text("utf-8"))["development"]
                for task in (t for t in variant if t in NAMES):
                    kind = TASKS[task.partition("@")[0]].kind
                    mine = counts(root, arm, seed, task, "dev")
                    for name in spec.get("references", ["joint"]):
                        other = reference_counts(name, seed, task)
                        if other is None:
                            continue
                        value = paired_difference(kind, [mine], [other])
                        rows.append(
                            {
                                "variant": arm,
                                "seed": seed,
                                "task": task,
                                "headline": variant[task]["headline"],
                                "reference": name,
                                "reference_headline": float(
                                    headline(kind, other.sum(0))
                                ),
                            }
                            | {k: value[k] for k in ("difference", "low", "high")}
                        )
    return rows


def language_id_baselines(root: Path, split: str) -> dict:
    """The frozen baseline-v1 classifiers on the same file, all training data."""
    rows, result = records(root, "lid", split), {}
    names = ("test",) if split == "test" else ("dev_tune", "dev_calib")
    for folder, name in (("tfidf_lr", "TF-IDF"), ("fasttext", "fastText")):
        directory = root / LANGID / folder
        if not (directory / "inference.json").is_file():
            continue
        labels = json.loads((directory / "inference.json").read_text("utf-8"))["labels"]
        guess = {}
        for part in names:
            path = directory / "predictions" / f"{part}.jsonl"
            for line in path.read_text("utf-8").splitlines():
                value = json.loads(line)
                guess[value["id"]] = labels[int(np.argmax(value["proba"]))]
        values = sentence_counts(
            "lid", rows, [{"labels": [guess[r["id"]]]} for r in rows]
        )
        result[name] = {
            "headline": float(headline("lid", values.sum(0))),
            "interval": interval("lid", values),
        }
    return result


def build(root: Path, split: str) -> dict:
    found, missing = load_results(root, split)
    primary = compare(root, found, PRIMARY, split)
    for row, p in zip(primary, holm([r["p_two_sided"] for r in primary])):
        row["p_holm"] = p
    files, classical = baseline_files(root, split), {}
    for pool, systems in files.items():
        for path in sorted(set(systems.values())):
            value = json.loads(path.read_text("utf-8"))
            classical.setdefault(pool, {}).update(
                {
                    k: {
                        "headline": v["headline"],
                        "interval": v["confidence_interval_95"],
                        "familiarity": familiarity([v]),
                    }
                    for k, v in value.items()
                    if isinstance(v, dict)
                }
            )
    language_id = language_id_baselines(root, split)
    if language_id:
        classical["lid"] = language_id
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
                | {
                    "per_label": {
                        label: {m: v[m] for m in ("precision", "recall", "f1")}
                        for label, v in value[k]["per_label"].items()
                    }
                }
                for k in ("agackner", "adyan_test_three_types")
            }
    return {
        "split": split,
        "missing_runs": missing,
        "scores": summarize(root, found, split),
        "primary": primary,
        "secondary": compare(root, found, SECONDARY, split),
        "against_baselines": compare_baselines(root, found, files, split),
        "ablations": ablations(root) if split == "dev" else [],
        "classical": classical,
        "external": external,
    }


def pct(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{100 * value:.{digits}f}"


def signed(value: float) -> str:
    return f"{100 * value:+.2f}"


def all_seeds(result: dict) -> list[str]:
    """Every seed in ascending order, the column order of all tables."""
    arms = [v for task in result["scores"].values() for v in task.values()]
    return sorted({s for v in arms for s in v["seeds"]}, key=int)


def markdown(result: dict) -> str:
    order = all_seeds(result)
    per_seed = f"Seeds {', '.join(order)}"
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
            f"| System | Mean | SD | {per_seed} | 95% interval | Macro F1 |",
            "| --- | ---: | ---: | --- | --- | ---: |",
        ]
        for arm, v in sorted(arms.items(), key=lambda item: -item[1]["mean"]):
            bounds = v["test_sampling_interval_95"]
            seeds = ", ".join(
                pct(v["seeds"][s]) if s in v["seeds"] else "-" for s in order
            )
            lines.append(
                f"| `{arm}` | {pct(v['mean'])} | {pct(v['std'])} | {seeds} | "
                f"{pct(bounds['low'])} to {pct(bounds['high'])} | {pct(v['macro_f1_mean'])} |"
            )
        base, _, part = task.partition("@")
        for name, systems in result["classical"].items():
            if name.removesuffix("-full") != base:
                continue
            for system in ("lexicon", "linear", "crf", "TF-IDF", "fastText"):
                value = systems.get(f"{system}@{part}" if part else system)
                if value:
                    low, high = value["interval"]["low"], value["interval"]["high"]
                    everything = "full" in name or name == "lid"
                    label = f"{system}, all training data" if everything else system
                    lines.append(
                        f"| {label} (no neural network) | {pct(value['headline'])} | - | - "
                        f"| {pct(low)} to {pct(high)} | - |"
                    )
        lines.append("")
    for title, key in (
        ("Primary comparisons", "primary"),
        ("Secondary comparisons", "secondary"),
        (
            "Neural models against baselines without a neural network",
            "against_baselines",
        ),
    ):
        if not result.get(key):
            continue
        last = "Holm p" if key == "primary" else "p (uncorrected)"
        lines += [
            f"## {title}",
            "",
            f"| Question | Task | Comparison | Difference (points) | 95% interval | Interval with seeds | {per_seed} | {last} |",
            "| --- | --- | --- | ---: | --- | --- | --- | ---: |",
        ]
        for r in result[key]:
            p = r.get("p_holm", r["p_two_sided"])
            by_seed = dict(zip(map(str, r["seeds"]), r["difference_by_seed"]))
            seeds = ", ".join(
                signed(by_seed[s]) if s in by_seed else "-" for s in order
            )
            wide = r["interval_with_seeds"]
            lines.append(
                f"| {r['question']} | {NAMES[r['task']]} | `{r['left']}` - `{r['right']}` | "
                f"{signed(r['difference'])} | {signed(r['low'])} to {signed(r['high'])} | "
                f"{signed(wide['low'])} to {signed(wide['high'])} | {seeds} | {p:.4f} |"
            )
        lines.append("")
    lines += known_and_new(result)
    if result.get("ablations"):
        lines += [
            "## Exploratory variants",
            "",
            "Development data and one seed only. Differences are variant minus reference.",
            "",
            "| Variant | Task | Variant score | Reference | Reference score | Difference (points) | 95% interval |",
            "| --- | --- | ---: | --- | ---: | ---: | --- |",
        ]
        for r in result["ablations"]:
            lines.append(
                f"| `{r['variant']}` | {NAMES[r['task']]} | {pct(r['headline'])} | "
                f"`{r['reference']}` | {pct(r['reference_headline'])} | "
                f"{signed(r['difference'])} | {signed(r['low'])} to {signed(r['high'])} |"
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
        lines += [
            "",
            "Precision, recall and F1 by type on AgaCKNER:",
            "",
            "| System | PER | LOC | ORG |",
            "| --- | --- | --- | --- |",
        ]
        for name, v in result["external"].items():
            types = v["agackner"].get("per_label", {})
            cells = " | ".join(
                " / ".join(pct(types[t][m]) for m in ("precision", "recall", "f1"))
                if t in types
                else "-"
                for t in ("PER", "LOC", "ORG")
            )
            lines.append(f"| `{name}` | {cells} |")
        lines.append("")
    return "\n".join(lines)


def known_and_new(result: dict) -> list[str]:
    lines = [
        "## Known and new words",
        "",
        "Recall on entities for NER, accuracy on words for POS. *Known* means that the entity",
        "or word occurs in the training data for that task.",
        "",
        "| Task | System | Known | New | Number of known, new |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    empty = len(lines)
    for task, arms in result["scores"].items():
        rows = [(f"`{a}`", v.get("familiarity")) for a, v in arms.items()]
        for pool in (task, f"{task}-full"):
            note = ", all training data" if pool != task else ""
            rows += [
                (f"{system}{note} (no neural network)", v.get("familiarity"))
                for system, v in result["classical"].get(pool, {}).items()
                if "@" not in system
            ]
        rows = [(name, v) for name, v in rows if v]
        for name, v in sorted(rows, key=lambda row: -row[1]["unseen"]):
            lines.append(
                f"| {NAMES[task]} | {name} | {pct(v['seen'])} | {pct(v['unseen'])} | "
                f"{v['seen_items']}, {v['unseen_items']} |"
            )
    return [*lines, ""] if len(lines) > empty else []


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
