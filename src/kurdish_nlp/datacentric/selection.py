"""Choices on development data, by the rules of the registered protocol.

    python -m kurdish_nlp.datacentric.selection ner pos teachers unified

No test part is read here. Every group is reported with all its candidates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from kurdish_nlp.corpora.releases import encoded
from kurdish_nlp.multitask.evaluation import (
    decode_bio,
    headline,
    paired_difference,
    sentence_counts,
)

from . import experiment, teachers
from .tasks import HEADS, TASKS, rows

OUTPUT = Path("docs/research/results/datacentric")
SEEDS = (1729, 42, 7)
FIRST = SEEDS[0]
MARGIN = 0.003  # A simpler arm this close to the best is preferred.
STOP = 0.010  # Further below the best with the first seed: no more seeds.
NER = ("ckb-ner-v3",)
POS = ("kmr-pos@ud", "kmr-pos@bezeyni", "kmr-pos-glossed")
FOUR = ("ckb-ner-v3", "kmr-ner", "ckb-pos", "kmr-pos@ud")
# Candidates from simple to complex, and arms that always get three seeds.
GROUPS = {
    "ner": {
        "boards": NER,
        "arms": ("ner-original", "ner-original-6", "ner-copies", "ner-adyan",
                 "ner-kurmanji", "ner-text"),
        "always": {"ner-original"},
    },
    "pos": {
        "boards": POS,
        "arms": ("multitask/pos-donors-kmr", "pos-human", "pos-darbest", "pos-text",
                 "pos-text-trust"),
        "always": {"multitask/pos-donors-kmr", "pos-human"},
    },
    "unified": {
        "boards": FOUR,
        "arms": ("unified", "unified-cross", "unified-cross-trust", "unified-all",
                 "unified-all-6"),
        "always": {"unified", "unified-cross", "unified-cross-trust"},
    },
}  # fmt: skip
# task -> candidate ensembles; the first study's best single run is one of them.
CANDIDATES = {
    "kmr-pos": {
        "pos-donors-kmr": [f"multitask/pos-donors-kmr-s{s}" for s in SEEDS],
        "pos-human": [f"datacentric/pos-human-s{s}" for s in SEEDS],
        "kd-cross-task": [f"distillation/kd-cross-task-s{s}" for s in SEEDS],
    },
    "kmr-ner": {
        "single-kmr-ner": [f"multitask/single-kmr-ner-s{s}" for s in SEEDS],
        "single-kmr-ner-10-passes": ["multitask/single-kmr-ner-10-passes-s1729"],
    },
    "ckb-pos": {
        "single-ckb-pos": [f"multitask/single-ckb-pos-s{s}" for s in SEEDS],
        "single-ckb-pos-10-passes": ["multitask/single-ckb-pos-10-passes-s1729"],
    },
}
BOARDS = {"kmr-pos": POS, "kmr-ner": ("kmr-ner",), "ckb-pos": ("ckb-pos",)}


# group -> (longer or larger arm, its counterpart); amendment A5 of the protocol.
CONTROLS = {
    "ner": (("ner-text", "ner-copies-4"), ("ner-copies-4", "ner-copies")),
    "pos": (("pos-text", "pos-human-7"), ("pos-text-trust", "pos-human-7"),
            ("pos-human-7", "pos-human")),
}  # fmt: skip
WEIGHTS = {
    0.0: "unified",
    0.25: "cross-trust-quarter",
    0.5: "unified-cross-trust",
    1.0: "cross-trust-full",
}


def full_name(arm: str) -> str:
    return arm if "/" in arm else f"datacentric/{arm}"


def board_score(root: Path, runs: list[str], board: str, device: str = "auto") -> float:
    """Development score of an ensemble; one run is an ensemble of one."""
    task, _, part = board.partition("@")
    data = rows(root, task, "dev")
    if part:
        chosen = experiment.parts_of(task, data)[board]
        data = [data[i] for i in chosen]
    found = teachers.ensemble(root, {"runs": runs, "task": task}, data, device=device)
    labels, kind = HEADS[TASKS[task].head], TASKS[task].kind
    guesses = [
        {
            "labels": decode_bio(found[r["id"]], labels)
            if kind == "ner"
            else [labels[i] for i in found[r["id"]].argmax(-1)]
        }
        for r in data
    ]
    return float(headline(kind, sentence_counts(kind, data, guesses).sum(0)))


def recorded(root: Path, run: str, boards, device: str) -> dict | None:
    """Scores stored by the run itself; older runs lack the new development sets."""
    path = experiment.find_run(root, run) / "run.json"
    if not path.is_file():
        return None
    known = {
        b: r["headline"]
        for b, r in json.loads(path.read_text("utf-8"))["development"].items()
    }
    return {
        b: known[b] if b in known else board_score(root, [run], b, device)
        for b in boards
    }


def prefer(scores: dict[str, float]) -> str:
    """The first candidate, from simple to complex, that is close to the best."""
    best = max(scores.values())
    return next(n for n, value in scores.items() if value >= best - MARGIN)


def group(root: Path, name: str, device: str = "auto") -> dict:
    spec, arms = GROUPS[name], {}
    for arm in spec["arms"]:
        found = {
            seed: value
            for seed in SEEDS
            if (value := recorded(root, f"{full_name(arm)}-s{seed}", spec["boards"], device))
        }  # fmt: skip
        if found:
            by_seed = {s: float(np.mean(list(v.values()))) for s, v in found.items()}
            arms[arm] = {
                "boards": {
                    b: float(np.mean([v[b] for v in found.values()]))
                    for b in spec["boards"]
                },
                "by_seed": {str(s): v for s, v in by_seed.items()},
                "mean": float(np.mean(list(by_seed.values()))),
            }
    first = {a: v["by_seed"][str(FIRST)] for a, v in arms.items() if str(FIRST) in v["by_seed"]}  # fmt: skip
    stopped = [
        a for a, v in first.items()
        if v < max(first.values()) - STOP
        and a not in spec["always"]
        and len(arms[a]["by_seed"]) < 3  # A later arm may have raised the best.
    ]  # fmt: skip
    waiting = [a for a in arms if a not in stopped and len(arms[a]["by_seed"]) < 3]
    finalists = {a: v["mean"] for a, v in arms.items() if a not in stopped}
    return {
        "arms": arms,
        "not_yet_trained": [a for a in spec["arms"] if a not in arms],
        "stopped_after_one_seed": stopped,
        "need_more_seeds": waiting,
        "selected": None if waiting else prefer(finalists),
    }


def ablations(root: Path, device: str = "auto") -> dict:
    """The loss weight of the cross-task path, one seed, development data only."""
    boards, table = (*FOUR, "kmr-pos@bezeyni", "kmr-pos-glossed"), {}
    for weight, arm in WEIGHTS.items():
        found = recorded(root, f"{full_name(arm)}-s{FIRST}", boards, device)
        if found:
            four = float(np.mean([found[b] for b in FOUR]))
            table[arm] = {"weight": weight, "boards": found, "mean_of_four": four}
    return {"seed": FIRST, "arms": table}


def development_counts(root: Path, run: str, board: str) -> np.ndarray:
    """Per-sentence counts from the predictions that a run saved."""
    task, _, part = board.partition("@")
    data = rows(root, task, "dev")
    path = experiment.find_run(root, run) / f"predictions-dev-{task}.jsonl"
    found = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    if [p["id"] for p in found] != [r["id"] for r in data]:
        raise ValueError(f"{path} does not match the data")
    values = sentence_counts(TASKS[task].kind, data, found)
    return values[experiment.parts_of(task, data)[board]] if part else values


def controls(root: Path, device: str = "auto") -> list[dict]:
    """Does text help more than training the base arm for as many updates?"""
    result = []
    for name, arms in CONTROLS.items():
        for board in GROUPS[name]["boards"]:
            for left, right in arms:
                runs = [
                    [
                        development_counts(root, f"{full_name(arm)}-s{seed}", board)
                        for seed in SEEDS
                    ]
                    for arm in (left, right)
                ]
                kind = TASKS[board.partition("@")[0]].kind
                means = [
                    float(np.mean([headline(kind, c.sum(0)) for c in side]))
                    for side in runs
                ]
                result.append(
                    {
                        "board": board,
                        "left": left,
                        "right": right,
                        "means": means,
                        **paired_difference(kind, *runs),
                    }
                )
    return result


def teacher_table(root: Path, device: str = "auto") -> dict:
    result = {}
    for task, candidates in CANDIDATES.items():
        table = {}
        for name, runs in candidates.items():
            scores = {b: board_score(root, runs, b, device) for b in BOARDS[task]}
            table[name] = {
                "runs": runs,
                "boards": scores,
                "mean": float(np.mean(list(scores.values()))),
            }
        means = {n: v["mean"] for n, v in table.items()}
        result[task] = {"candidates": table, "selected": max(means, key=means.get)}
    return result


OTHER = {"teachers": teacher_table, "ablations": ablations, "controls": controls}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="+", choices=[*GROUPS, *OTHER])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    for part in args.parts:
        value = (
            OTHER[part](args.root, args.device)
            if part in OTHER
            else group(args.root, part, args.device)
        )
        output = args.root / OUTPUT / f"selection-{part}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(encoded(value))
        print(json.dumps({part: value}, indent=1))


if __name__ == "__main__":
    main()
