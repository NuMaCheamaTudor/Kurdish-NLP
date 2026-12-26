"""Held-out tables and registered comparisons of the data-centric study.

    python -m kurdish_nlp.datacentric.results

Every score is recomputed from saved predictions. Earlier systems are read from
the predictions that their own studies stored.
"""

from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path

import numpy as np

from kurdish_nlp.corpora.releases import encoded
from kurdish_nlp.distillation import results as distilled
from kurdish_nlp.multitask import external
from kurdish_nlp.multitask.evaluation import (
    headline,
    interval,
    paired_difference,
    resample,
    sentence_counts,
)
from kurdish_nlp.multitask.punctuation import clean
from kurdish_nlp.multitask.results import holm, pct, seed_aware_interval, signed
from kurdish_nlp.ner.dataset import spans

from . import experiment, gate, selection
from .tasks import TASKS

OUTPUT = Path("docs/research/results/datacentric")
KARIM_MAPPING = {"PER": "PER", "GEO": "LOC", "LOC": "LOC", "ORG": "ORG"}
# board -> (held-out set, title)
BOARDS = {
    "agackner": ("agackner", "Sorani NER, AgaCKNER, 3 types"),
    "karim3": ("ckb-ner-v3", "Sorani NER, Karim test, 3 types"),
    "karim": ("ckb-ner-v3", "Sorani NER, Karim test, 15 types"),
    "kmr-ner": ("kmr-ner", "Kurmanji NER, KuNER"),
    "ckb-pos": ("ckb-pos", "Sorani POS, Kurdish_POS"),
    "kmr-pos@ud": ("kmr-pos", "Kurmanji POS, UD"),
    "kmr-pos@bezeyni": ("kmr-pos", "Kurmanji POS, Bezeyni"),
    "morad2024": ("morad2024", "Kurmanji POS, Morad"),
    "lid": ("lid", "Language ID"),
}
FIVE = ("agackner", "kmr-ner", "ckb-pos", "kmr-pos@ud", "morad2024")
SIX = (*FIVE, "karim")
JOINT, INSTALLED = "multitask/joint", "distillation/kd-noise-aware-cross-task"
NER_BOARDS, POS_BOARDS = ("agackner", "karim"), ("kmr-pos@ud", "morad2024")


def plan(selected: dict[str, str]) -> dict[str, list[tuple]]:
    """question -> (left, right, boards); a positive difference favours ``left``."""
    new = {k: selection.full_name(v) for k, v in selected.items()}
    own = selection.full_name
    return {
        "C1": [
            (new["ner"], old, ("agackner", "karim3"))
            for old in (
                "multitask/single-ckb-ner",
                JOINT,
                "distillation/kd-noise-aware",
            )
        ],
        "C2": [
            (own("ner-copies"), own("ner-original-6"), NER_BOARDS),
            (own("ner-adyan"), own("ner-original"), NER_BOARDS),
            (own("ner-kurmanji"), own("ner-original"), NER_BOARDS),
            (own("ner-text"), new["ner_base"], NER_BOARDS),
        ],
        "C3": [
            (own("pos-human"), "multitask/pos-donors-kmr", POS_BOARDS),
            (own("pos-text-trust"), own("pos-human"), POS_BOARDS),
            (own("pos-text-trust"), own("pos-text"), POS_BOARDS),
            (new["pos"], "distillation/kd-cross-task", POS_BOARDS),
        ],
        "C4": [
            (new["unified"], JOINT, FIVE),
            (new["unified"], INSTALLED, FIVE),
            (own("unified"), JOINT, FIVE),
        ],
        "C5": [
            (own("unified-cross-trust"), own("unified-cross"), SIX),
            (own("unified-cross"), own("unified"), SIX),
        ],
        "C6": [(own("unified-all-6"), own("unified-all"), SIX)],
        "C8": [
            (own("pos-darbest"), own("pos-human"), POS_BOARDS),
            (own("ckb-pos-darbest"), "multitask/single-ckb-pos", ("ckb-pos",)),
        ],
    }


def types(run: str) -> dict[str, str]:
    return KARIM_MAPPING if run.startswith("datacentric/") else external.MAPPING


def coarse(labels: list[str], mapping: dict[str, str]) -> set[tuple]:
    return {(a, b, mapping[k]) for a, b, k in spans(labels) if k in mapping}


@functools.cache
def rows_of(root: Path, name: str) -> list[dict]:
    return gate.held_out(root, name)[0]


def guesses(root: Path, run: str, name: str, spelling="normalized") -> list | None:
    """Saved predictions of a run of any study on one held-out set."""
    folder, _, short = run.rpartition("/")
    if folder == "datacentric":
        path = root / experiment.RUNS / short / f"predictions-test-{name}.jsonl"
        if not (path.parent / "test.json").is_file():
            return None
    elif name == gate.KARIM:
        path = (
            root / gate.REFERENCE / short / f"predictions-test-karim-{spelling}.jsonl"
        )
    else:
        try:
            return distilled.guesses(root, short, name, "test")
        except FileNotFoundError:
            return None
    if not path.is_file():
        return None
    found = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    if [p["id"] for p in found] != [r["id"] for r in rows_of(root, name)]:
        raise ValueError(f"{path} does not match the data")
    return found


@functools.cache
def counts(root: Path, run: str, board: str, spelling="normalized"):
    """Per-sentence counts, or None if this run was not scored on this board."""
    name = BOARDS[board][0]
    if board == "karim" and not run.startswith("datacentric/"):
        return None  # Its 15 types are unknown to earlier systems.
    data, found = rows_of(root, name), guesses(root, run, name, spelling)
    if found is None:
        return None
    if board in ("agackner", "karim3", "karim"):
        found = [
            {"labels": clean(r["tokens"], p["labels"])}
            for r, p in zip(data, found, strict=True)
        ]
    if board in ("agackner", "karim3"):
        truth = external.MAPPING if board == "agackner" else KARIM_MAPPING
        pairs = [
            (coarse(r["labels"], truth), coarse(p["labels"], types(run)))
            for r, p in zip(data, found, strict=True)
        ]
        return np.array([(len(g & p), len(p - g), len(g - p)) for g, p in pairs], float)
    values = sentence_counts(kind_of(board), data, found)
    if "@" in board:
        values = values[experiment.parts_of(name, data)[board]]
    return values


def kind_of(board: str) -> str:
    if board in ("agackner", "karim3", "karim"):
        return "ner"
    return "pos" if board == "morad2024" else TASKS[BOARDS[board][0]].kind


def runs_of(root: Path, arm: str, board: str, spelling="normalized") -> dict:
    if arm == gate.RELEASED:
        names = {selection.FIRST: arm}
    else:
        names = {s: f"{arm}-s{s}" for s in selection.SEEDS}
    found = {s: counts(root, n, board, spelling) for s, n in names.items()}
    return {s: c for s, c in found.items() if c is not None}


def summary(kind: str, runs: dict[int, np.ndarray]) -> dict:
    values = {s: float(headline(kind, c.sum(0))) for s, c in runs.items()}
    draws = resample(len(next(iter(runs.values()))), 2000, 1729)
    pooled = np.mean([headline(kind, draws @ c) for c in runs.values()], axis=0)
    low, high = np.percentile(pooled, [2.5, 97.5])
    result = {
        "seeds": {str(s): v for s, v in values.items()},
        "mean": float(np.mean(list(values.values()))),
        "std": float(np.std(list(values.values()), ddof=1)) if len(values) > 1 else None,
        "sampling_interval_95": interval(kind, next(iter(runs.values())))
        if len(runs) == 1
        else {"low": float(low), "high": float(high), "samples": 2000},
    }  # fmt: skip
    if kind == "ner":
        hit, extra, missed = np.mean([c.sum(0) for c in runs.values()], axis=0)
        result |= {
            "precision": float(hit / max(hit + extra, 1)),
            "recall": float(hit / max(hit + missed, 1)),
        }
    return result


def by_type(root: Path, arm: str, board: str) -> dict:
    """Precision, recall and F1 per entity type, summed over seeds."""
    name = BOARDS[board][0]
    truth = external.MAPPING if board == "agackner" else KARIM_MAPPING
    total: dict[str, np.ndarray] = {}
    for seed in runs_of(root, arm, board):
        run = arm if arm == gate.RELEASED else f"{arm}-s{seed}"
        found = guesses(root, run, name)
        for row, p in zip(rows_of(root, name), found, strict=True):
            labels = clean(row["tokens"], p["labels"])
            if board == "karim":
                g, p = set(spans(row["labels"])), set(spans(labels))
            else:
                g, p = coarse(row["labels"], truth), coarse(labels, types(run))
            for part, column in ((g & p, 0), (p - g, 1), (g - p, 2)):
                for _, _, kind in part:
                    total.setdefault(kind, np.zeros(3))[column] += 1
    return {
        kind: {
            "precision": float(a / max(a + b, 1)),
            "recall": float(a / max(a + c, 1)),
            "f1": float(headline("ner", np.array([a, b, c]))),
        }
        for kind, (a, b, c) in sorted(total.items())
    }


def compare(root: Path, left: str, right: str, board: str) -> dict | None:
    a, b = runs_of(root, left, board), runs_of(root, right, board)
    seeds = [s for s in a if s in b]
    if right == gate.RELEASED:  # One released model against every seed.
        seeds, b = list(a), dict.fromkeys(a, b.get(selection.FIRST))
    if not seeds or any(b[s] is None for s in seeds):
        return None
    kind, runs = kind_of(board), [[x[s] for s in seeds] for x in (a, b)]
    return {
        "board": board,
        "left": left,
        "right": right,
        "seeds": seeds,
        "difference_by_seed": [
            float(headline(kind, x.sum(0)) - headline(kind, y.sum(0)))
            for x, y in zip(*runs, strict=True)
        ],
        **paired_difference(kind, *runs),
        "interval_with_seeds": seed_aware_interval(kind, *runs),
    }


def comparisons(root: Path, selected: dict[str, str]) -> list[dict]:
    result = []
    for question, entries in plan(selected).items():
        found = [
            row
            for left, right, boards in dict.fromkeys(entries)  # No pair twice.
            if left != right
            for board in boards
            if (row := compare(root, left, right, board))
        ]
        for row, p in zip(found, holm([r["p_two_sided"] for r in found]), strict=True):
            result.append({"question": question, **row, "p_holm": p})
    return result


def default_rule(root: Path, selected: dict[str, str]) -> dict:
    """The registered condition for replacing the Studio's default Sorani NER."""
    result = {}
    for group in ("ner", "unified"):
        arm = selection.full_name(selected[group])
        human = compare(root, arm, gate.RELEASED, "agackner")
        karim = compare(root, arm, gate.RELEASED, "karim3")
        if human and karim:
            result[arm] = {
                "agackner": human,
                "karim3": karim,
                "condition_met": human["interval_with_seeds"]["low"] > 0
                and karim["high"] >= 0,
            }
    return result


def arms(root: Path) -> list[str]:
    own = [
        selection.full_name(arm)
        for path in gate.CONFIGS
        for arm in experiment.load_config(root, path)["arms"]
    ]
    old = ["multitask/single-ckb-ner", "multitask/single-kmr-ner", "multitask/single-ckb-pos",
           "multitask/pos-donors-kmr", JOINT, "distillation/kd-noise-aware",
           "distillation/kd-cross-task", INSTALLED]  # fmt: skip
    return [gate.RELEASED, *old, *own]


def costs(root: Path) -> dict:
    result = {}
    for path in sorted((root / experiment.RUNS).glob("*/run.json")):
        run = json.loads(path.read_text("utf-8"))
        result[path.parent.name] = {
            "minutes": run["training"]["seconds"] / 60,
            "updates": run["training"]["updates"],
            "bytes": run["model_bytes"],
        }
    return result


def build(root: Path) -> dict:
    lock = json.loads((root / gate.LOCK).read_text("utf-8"))
    selected = lock["selected"] | {"ner_base": ner_base(root)}
    scores = {
        board: {
            arm: summary(kind_of(board), runs)
            for arm in arms(root)
            if (runs := runs_of(root, arm, board))
        }
        for board in BOARDS
    }
    shown = {gate.RELEASED, JOINT, INSTALLED, "distillation/kd-noise-aware",
             *(selection.full_name(selected[g]) for g in ("ner", "unified"))}  # fmt: skip
    return {
        "selected": selected,
        "missing_runs": [
            name
            for name in lock["runs"]
            if not (root / experiment.RUNS / name / "test.json").is_file()
        ],
        "scores": scores,
        "comparisons": comparisons(root, selected),
        "by_type": {
            board: {a: by_type(root, a, board) for a in scores[board] if a in shown}
            for board in ("agackner", "karim3", "karim")
        },
        "published_spelling": {
            arm: summary("ner", runs)
            for arm in (gate.RELEASED, *gate.EARLIER)
            if (runs := runs_of(root, arm, "karim3", "published"))
        },
        "default_rule": default_rule(root, selected),
        "costs": costs(root),
    }


def ner_base(root: Path) -> str:
    """The arm whose ensemble labelled the text of ``ner-text``."""
    config = experiment.load_config(root, gate.TEXT)
    runs = config["teachers"]["sorani-entities"]["runs"]
    return runs[0].removeprefix("datacentric/").rpartition("-s")[0]


def markdown(result: dict) -> str:
    lines = [
        "# Data-centric study: held-out results",
        "",
        "Generated by `python -m kurdish_nlp.datacentric.results`. Do not edit by hand.",
        "NER scores are micro entity F1 without punctuation marks, others are accuracy, in",
        "percent. Intervals are 95% bootstrap intervals over sentences. See the",
        "[protocol](../../data-centric-protocol.md) for the status of each set.",
        "",
    ]
    if result["missing_runs"]:
        lines += [f"**Missing runs:** {', '.join(result['missing_runs'])}", ""]
    chosen = ", ".join(f"{k}: `{v}`" for k, v in result["selected"].items())
    lines += [f"Selected on development data: {chosen}.", ""]
    for board, table in result["scores"].items():
        if not table:
            continue
        ner = kind_of(board) == "ner"
        extra = (" Precision | Recall |", " ---: | ---: |") if ner else ("", "")
        lines += [
            f"## {BOARDS[board][1]}",
            "",
            f"| System | Mean | SD | Seeds 1729, 42, 7 | 95% interval |{extra[0]}",
            f"| --- | ---: | ---: | --- | --- |{extra[1]}",
        ]
        for arm, v in table.items():
            seeds = ", ".join(pct(v["seeds"].get(str(s))) for s in selection.SEEDS)
            low, high = (pct(v["sampling_interval_95"][k]) for k in ("low", "high"))
            cells = f" {pct(v['precision'])} | {pct(v['recall'])} |" if ner else ""
            lines.append(
                f"| `{arm}` | {pct(v['mean'])} | {pct(v['std'])} | {seeds} | "
                f"{low} to {high} |{cells}"
            )
        lines.append("")
    lines += [
        "## Registered comparisons",
        "",
        "Difference in points, left minus right. The second interval also resamples seeds.",
        "",
        "| Question | Left | Right | Data | Difference | 95% interval | With seeds | p (Holm) |",
        "| --- | --- | --- | --- | ---: | --- | --- | ---: |",
    ]
    for row in result["comparisons"]:
        wide = row["interval_with_seeds"]
        lines.append(
            f"| {row['question']} | `{row['left']}` | `{row['right']}` | "
            f"{BOARDS[row['board']][1]} | {signed(row['difference'])} | "
            f"{signed(row['low'])} to {signed(row['high'])} | "
            f"{signed(wide['low'])} to {signed(wide['high'])} | {row['p_holm']:.4f} |"
        )
    lines += ["", "## By entity type", ""]
    for board, table in result["by_type"].items():
        lines += [
            f"### {BOARDS[board][1]}",
            "",
            "| System | Type | Precision | Recall | F1 |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for arm, kinds in table.items():
            lines += [
                f"| `{arm}` | {k} | {pct(v['precision'])} | {pct(v['recall'])} | "
                f"{pct(v['f1'])} |"
                for k, v in kinds.items()
            ]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    root = parser.parse_args().root
    result = build(root)
    (root / OUTPUT).mkdir(parents=True, exist_ok=True)
    (root / OUTPUT / "test.json").write_bytes(encoded(result))
    (root / OUTPUT / "test.md").write_text(markdown(result), "utf-8")
    for board, table in result["scores"].items():
        shown = {a.rpartition("/")[2]: pct(v["mean"]) for a, v in table.items()}
        print(board, json.dumps(shown))


if __name__ == "__main__":
    main()
