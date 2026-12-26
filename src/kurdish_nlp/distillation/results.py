"""Tables and registered comparisons of the distillation study.

    python -m kurdish_nlp.distillation.results dev|test

Every score is recomputed from saved predictions. Missing runs are listed, never
filled in. Systems of the completed study are read from their own result files.
"""

from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path

import numpy as np

from kurdish_nlp.corpora.releases import encoded, load
from kurdish_nlp.multitask import experiment as study
from kurdish_nlp.multitask import external
from kurdish_nlp.multitask.evaluation import (
    headline,
    interval,
    paired_difference,
    sentence_counts,
)
from kurdish_nlp.multitask.propagation import kinds, origins, usual_types
from kurdish_nlp.multitask.results import (
    NAMES,
    holm,
    pct,
    pooled_interval,
    seed_aware_interval,
    selected,
    signed,
)
from kurdish_nlp.multitask.tasks import TASKS, records

from . import experiment, gate, gold

OUTPUT = Path("docs/research/results/distillation")
REFERENCE = "joint"
COMBINED = "kd-noise-aware-cross-task"
STUDENTS = ("kd", "kd-confidence", "kd-noise-aware", "kd-cross-task", COMBINED)
LONGER = "joint-10-passes"
# Held-out set -> the task whose head is scored on it.
HELD_OUT = {"agackner": "ckb-ner", "morad2024": "kmr-pos"}
BOARDS = NAMES | {
    "ckb-ner": "Sorani NER, automatic labels (Adyan)",
    "agackner": "Sorani NER, human labels (AgaCKNER)",
    "morad2024": "Kurmanji POS (Morad et al.)",
}
SPECIALIST = {
    "ckb-ner": "single-ckb-ner",
    "agackner": "single-ckb-ner",
    "kmr-ner": "single-kmr-ner",
    "ckb-pos": "single-ckb-pos",
    "kmr-pos@ud": "pos-donors-kmr",
    "kmr-pos@bezeyni": "pos-donors-kmr",
    "morad2024": "pos-donors-kmr",
}
FOUR = ("ckb-ner", "kmr-ner", "ckb-pos", "kmr-pos@ud")
# question -> (left arm, right arm, boards); positive differences favour ``left``.
REGISTERED = {
    "D1": (("kd", REFERENCE, (*FOUR, "morad2024")),),
    "D3": (("kd-confidence", "kd", (*FOUR, "agackner")),),
    "D4": (
        ("kd-noise-aware", REFERENCE, ("agackner", *FOUR)),
        ("kd-noise-aware", "kd", ("agackner", *FOUR)),
    ),
    "D5": (
        (
            "kd-cross-task",
            "kd",
            ("kmr-pos@ud", "morad2024", "ckb-ner", "kmr-ner", "ckb-pos"),
        ),
    ),
    # Added by an amendment, from development data only.
    "D6": ((COMBINED, REFERENCE, ("agackner", *FOUR, "morad2024")),),
}
ABLATIONS = {
    "kd-temperature-1": "kd",
    "kd-temperature-4": "kd",
    "kd-only": "kd",
    "noise-aware-without-kd": "kd-noise-aware",
}


def base_task(board: str) -> str:
    return HELD_OUT.get(board, board.partition("@")[0])


def kind_of(board: str) -> str:
    return TASKS[base_task(board)].kind


@functools.cache
def rows_of(root: Path, board: str, split: str) -> list[dict]:
    if board == "agackner":
        return load(root, external.RELEASE, "test")
    if board == "morad2024":
        return gold.morad(root)[0]
    return records(root, base_task(board), split)


def prediction_file(root: Path, run: str, board: str, split: str) -> Path:
    """Where a run of either study keeps its predictions for one data set."""
    part = board if board in HELD_OUT else base_task(board)
    name = f"predictions-{split}-{part}.jsonl"
    for folder in (experiment.RUNS, gate.REFERENCE, study.RUNS):
        path = root / folder / run / name
        if path.is_file():
            return path
    return root / external.OUTPUT / f"{run}.predictions.json"


def guesses(root: Path, run: str, board: str, split: str) -> list[dict] | None:
    path, rows = prediction_file(root, run, board, split), rows_of(root, board, split)
    if path.suffix == ".json":
        if board != "agackner" or not path.is_file():
            return None
        found = [{"labels": x} for x in json.loads(path.read_text("utf-8"))[board]]
        if [len(p["labels"]) for p in found] != [len(r["tokens"]) for r in rows]:
            raise ValueError(f"{path} does not match the data")
        return found
    found = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    if [p["id"] for p in found] != [r["id"] for r in rows]:
        raise ValueError(f"{path} does not match the data")
    return found


def coarse_counts(rows: list[dict], predicted: list[dict]) -> np.ndarray:
    pairs = [
        (external.coarse(r["labels"]), external.coarse(p["labels"]))
        for r, p in zip(rows, predicted, strict=True)
    ]
    return np.array([(len(g & p), len(p - g), len(g - p)) for g, p in pairs], float)


@functools.cache
def counts(root: Path, run: str, board: str, split: str) -> np.ndarray | None:
    predicted = guesses(root, run, board, split)
    if predicted is None:
        return None
    rows = rows_of(root, board, split)
    if board == "agackner":
        return coarse_counts(rows, predicted)
    values = sentence_counts(kind_of(board), rows, predicted)
    base, _, part = board.partition("@")
    return values[selected(root, base, part, split)] if part else values


def seeds_of(root: Path, arm: str, board: str, split: str) -> dict[int, np.ndarray]:
    seeds = study.load_config(root, experiment.STUDY)["seeds"]
    found = {s: counts(root, f"{arm}-s{s}", board, split) for s in seeds}
    return {s: c for s, c in found.items() if c is not None}


def boards(split: str) -> list[str]:
    return [b for b in BOARDS if split == "test" or b not in HELD_OUT]


def score_table(root: Path, split: str) -> dict:
    table = {}
    for board in boards(split):
        kind, arms = kind_of(board), {}
        names = [SPECIALIST.get(board), REFERENCE, *STUDENTS, LONGER]
        for arm in filter(None, names):
            runs = seeds_of(root, arm, board, split)
            if not runs:
                continue
            values = {s: float(headline(kind, c.sum(0))) for s, c in runs.items()}
            arms[arm] = {
                "seeds": {str(s): v for s, v in values.items()},
                "mean": float(np.mean(list(values.values()))),
                "std": float(np.std(list(values.values()), ddof=1))
                if len(values) > 1
                else None,
                "sampling_interval_95": interval(kind, next(iter(runs.values())))
                if len(runs) == 1
                else pooled_interval(base_task(board), list(runs.values())),
            }
            if kind == "ner":
                hit, extra, missed = np.mean([c.sum(0) for c in runs.values()], axis=0)
                arms[arm] |= {"precision": float(hit / (hit + extra)),
                              "recall": float(hit / (hit + missed))}  # fmt: skip
        table[board] = arms
    return table


def compare(root: Path, left: str, right: str, board: str, split: str) -> dict | None:
    a, b = (seeds_of(root, arm, board, split) for arm in (left, right))
    seeds = [s for s in a if s in b]  # The order of all tables.
    if not seeds:
        return None
    kind, runs = kind_of(board), [[x[s] for s in seeds] for x in (a, b)]
    single = [
        float(headline(kind, a[s].sum(0)) - headline(kind, b[s].sum(0))) for s in seeds
    ]
    return {
        "board": board,
        "left": left,
        "right": right,
        "seeds": seeds,
        "difference_by_seed": single,
        **paired_difference(kind, *runs),
        "interval_with_seeds": seed_aware_interval(kind, *runs),
    }


def comparisons(root: Path, split: str) -> list[dict]:
    """The registered comparisons, Holm-corrected within each question."""
    result = []
    for question, plan in REGISTERED.items():
        rows = [
            value
            for left, right, names in plan
            for board in names
            if board in boards(split)
            and (value := compare(root, left, right, board, split))
        ]
        for row, p in zip(rows, holm([r["p_two_sided"] for r in rows]), strict=True):
            result.append({"question": question, **row, "p_holm": p})
    return result


def ablation_table(root: Path, split: str) -> list[dict]:
    result = []
    names = boards("dev") if split == "dev" else ["agackner"]
    for arm, reference in ABLATIONS.items():
        for board in names:
            value = compare(root, arm, reference, board, split)
            if value:
                runs = seeds_of(root, arm, board, split)
                score = np.mean(
                    [headline(kind_of(board), c.sum(0)) for c in runs.values()]
                )
                result.append({"headline": float(score), **value})
    return result


# Do students repeat their teacher's errors? --------------------------------


def repeated(
    rows, teacher: list[dict], student: list[dict], false_person: bool
) -> np.ndarray:
    """Per sentence: (teacher errors the student repeats, teacher errors, 0)."""
    result = []
    for row, t, s in zip(rows, teacher, student, strict=True):
        triples = zip(
            kinds(row["labels"]), kinds(t["labels"]), kinds(s["labels"]), strict=True
        )
        wrong = [
            (b == c)
            for a, b, c in triples
            if a != b and (not false_person or (a, b) == ("O", "PER"))
        ]
        result.append((sum(wrong), len(wrong), 0))
    return np.array(result, float)


def propagation(root: Path) -> dict:
    """Errors of the Sorani NER teacher on human labels, and who repeats them."""
    frozen = json.loads((root / experiment.TEACHERS).read_text("utf-8"))["teachers"]
    teacher = frozen["ckb-ner"]["run"]
    rows, split = rows_of(root, "agackner", "test"), "test"
    of_teacher = guesses(root, teacher, "agackner", split)
    if of_teacher is None:
        return {}
    limit = study.load_config(root, experiment.STUDY)["arms"][REFERENCE]["train"][
        "ckb-ner"
    ]
    usual = usual_types(records(root, "ckb-ner", "train", limit=limit.get("limit")))
    result = {"teacher": teacher, "systems": {}, "comparisons": []}
    result["teacher_origins"] = origins(rows, [p["labels"] for p in of_teacher], usual)
    shares: dict[str, dict[str, dict[int, np.ndarray]]] = {}
    seeds = study.load_config(root, experiment.STUDY)["seeds"]
    for arm in ("single-ckb-ner", REFERENCE, *STUDENTS):
        predicted = {s: guesses(root, f"{arm}-s{s}", "agackner", split) for s in seeds}
        predicted = {s: p for s, p in predicted.items() if p is not None}
        if not predicted:
            continue
        shares[arm] = {
            part: {s: repeated(rows, of_teacher, p, part == "false_person")
                   for s, p in predicted.items()}
            for part in ("all", "false_person")
        }  # fmt: skip
        taught = [
            origins(rows, [x["labels"] for x in p], usual) for p in predicted.values()
        ]
        result["systems"][arm] = {
            "teacher_errors_repeated": {
                part: float(np.mean([headline("pos", c.sum(0)) for c in by_seed.values()]))
                for part, by_seed in shares[arm].items()
            },
            "false_words": {
                k: float(np.mean([t[k]["false"] for t in taught])) for k in external.TYPES
            },
            "false_words_taught_by_the_labels": {
                k: float(np.mean([t[k]["false_by_origin"]["taught by the training labels"]
                                  for t in taught]))
                for k in external.TYPES
            },
        }  # fmt: skip
    for left, right in (("kd", REFERENCE), ("kd-confidence", "kd"), ("kd-noise-aware", "kd"),
                        ("kd-noise-aware", REFERENCE), (COMBINED, REFERENCE)):  # fmt: skip
        if left not in shares or right not in shares:
            continue
        for part in ("all", "false_person"):
            a, b = (list(shares[x][part].values()) for x in (left, right))
            if len(a) == len(b):
                result["comparisons"].append(
                    {
                        "left": left,
                        "right": right,
                        "errors": part,
                        **paired_difference("pos", a, b),
                    }
                )
    return result


# Costs ---------------------------------------------------------------------


def costs(root: Path) -> dict:
    """Training time, updates and size as recorded by the runs themselves."""
    frozen = json.loads((root / experiment.TEACHERS).read_text("utf-8"))["teachers"]

    def of(run: str) -> dict | None:
        path = experiment.teacher_directory(root, run) / "run.json"
        if not path.is_file():
            return None
        value = json.loads(path.read_text("utf-8"))
        spent = value["training"]
        # Runs of the completed study do not count time before a restart.
        seconds = (
            spent["seconds"] if "seconds" in spent else spent["seconds_this_session"]
        )
        return {
            "minutes": seconds / 60,
            "updates": value["training"]["updates"],
            "bytes": value["model_bytes"],
        }

    seeds = study.load_config(root, experiment.STUDY)["seeds"]
    result = {
        "teachers": {t: {"run": e["run"], **of(e["run"])} for t, e in frozen.items()}
    }
    for arm in (REFERENCE, LONGER, *STUDENTS):
        found = [v for s in seeds if (v := of(f"{arm}-s{s}"))]
        if found:
            result[arm] = {k: float(np.median([v[k] for v in found])) for k in found[0]}
    return result


# Output --------------------------------------------------------------------


def teacher_scores(root: Path) -> dict:
    """Held-out scores of exactly the four frozen teacher runs, for the record."""
    frozen = json.loads((root / experiment.TEACHERS).read_text("utf-8"))["teachers"]
    result = {}
    for task, teacher in frozen.items():
        result[teacher["run"]] = {
            board: float(headline(kind_of(board), found.sum(0)))
            for board in boards("test")
            if base_task(board) == task
            and prediction_file(root, teacher["run"], board, "test").is_file()
            and (found := counts(root, teacher["run"], board, "test")) is not None
        }
    return result


def build(root: Path, split: str) -> dict:
    seeds = study.load_config(root, experiment.STUDY)["seeds"]
    marker = "run.json" if split == "dev" else "test.json"
    wanted = [f"{a}-s{s}" for a in STUDENTS for s in seeds]
    wanted += [f"{a}-s1729" for a in ABLATIONS]
    return {
        "split": split,
        "missing_runs": [
            r for r in wanted if not (root / experiment.RUNS / r / marker).is_file()
        ],
        "scores": score_table(root, split),
        "comparisons": comparisons(root, split),
        "ablations": ablation_table(root, split),
        "propagation": propagation(root) if split == "test" else {},
        "teachers": teacher_scores(root) if split == "test" else {},
        "costs": costs(root),
    }


def markdown(result: dict) -> str:
    title = "development data" if result["split"] == "dev" else "held-out data"
    lines = [
        f"# Distillation study: {title}",
        "",
        "Generated by `python -m kurdish_nlp.distillation.results`. Do not edit by hand.",
        "NER scores are micro entity F1, others are accuracy, in percent. Intervals are 95%",
        "bootstrap intervals over sentences. See the [protocol](../../distillation-protocol.md):",
        "all comparisons are exploratory except those on Morad et al.",
        "",
    ]
    if result["missing_runs"]:
        lines += [f"**Missing runs:** {', '.join(result['missing_runs'])}", ""]
    lines += ["| Data | System | Mean | SD | Seeds 1729, 42, 7 | 95% interval | Precision | Recall |",
              "| --- | --- | ---: | ---: | --- | --- | ---: | ---: |"]  # fmt: skip
    for board, arms in result["scores"].items():
        for arm, v in arms.items():
            seeds = ", ".join(pct(v["seeds"].get(s)) for s in ("1729", "42", "7"))
            low, high = (pct(v["sampling_interval_95"][k]) for k in ("low", "high"))
            lines.append(
                f"| {BOARDS[board]} | `{arm}` | {pct(v['mean'])} | {pct(v['std'])} | {seeds} | "
                f"{low} to {high} | {pct(v.get('precision'))} | {pct(v.get('recall'))} |"
            )
    lines += [
        "",
        "## Registered comparisons",
        "",
        "| Question | Data | Comparison | Difference (points) | 95% interval | Interval with seeds | By seed (1729, 42, 7) | Holm p |",
        "| --- | --- | --- | ---: | --- | --- | --- | ---: |",
    ]
    for r in result["comparisons"]:
        wide = r["interval_with_seeds"]
        lines.append(
            f"| {r['question']} | {BOARDS[r['board']]} | `{r['left']}` - `{r['right']}` | "
            f"{signed(r['difference'])} | {signed(r['low'])} to {signed(r['high'])} | "
            f"{signed(wide['low'])} to {signed(wide['high'])} | "
            f"{', '.join(map(signed, r['difference_by_seed']))} | {r['p_holm']:.4f} |"
        )
    if result["ablations"]:
        lines += [
            "",
            "## Ablations",
            "",
            "One seed. Differences are variant minus reference.",
            "",
            "| Variant | Data | Score | Reference | Difference (points) | 95% interval |",
            "| --- | --- | ---: | --- | ---: | --- |",
        ]
        lines += [
            f"| `{r['left']}` | {BOARDS[r['board']]} | {pct(r['headline'])} | `{r['right']}` | "
            f"{signed(r['difference'])} | {signed(r['low'])} to {signed(r['high'])} |"
            for r in result["ablations"]
        ]
    if any(result["teachers"].values()):
        lines += ["", "## Teachers", "", "The four frozen runs themselves, one seed each.",
                  "", "| Teacher | Data | Score |", "| --- | --- | ---: |"]  # fmt: skip
        lines += [
            f"| `{run}` | {BOARDS[board]} | {pct(score)} |"
            for run, found in result["teachers"].items()
            for board, score in found.items()
        ]
    if result["propagation"]:
        found = result["propagation"]
        lines += [
            "",
            "## Do students repeat the errors of the Sorani NER teacher?",
            "",
            f"Words on AgaCKNER that the teacher `{found['teacher']}` labels wrongly, and the share",
            "to which a system gives the same wrong type. The first two systems never saw this",
            "teacher. *Taught* words have that wrong type in most of their training uses.",
            "",
            "| System | Teacher errors repeated | False persons repeated | False person words | Taught by the labels |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for arm, v in found["systems"].items():
            same = v["teacher_errors_repeated"]
            lines.append(
                f"| `{arm}` | {pct(same['all'])} | {pct(same['false_person'])} | "
                f"{v['false_words']['PER']:.0f} | {v['false_words_taught_by_the_labels']['PER']:.0f} |"
            )
        lines += ["", "| Comparison | Errors | Difference (points) | 95% interval |",
                  "| --- | --- | ---: | --- |"]  # fmt: skip
        lines += [
            f"| `{r['left']}` - `{r['right']}` | {r['errors'].replace('_', ' ')} | "
            f"{signed(r['difference'])} | {signed(r['low'])} to {signed(r['high'])} |"
            for r in found["comparisons"]
        ]
    lines += ["", "## Training cost", "", "| System | Minutes | Updates | Weights (GB) |",
              "| --- | ---: | ---: | ---: |"]  # fmt: skip
    teachers = result["costs"]["teachers"]
    rows = [
        (f"Teacher: {NAMES.get(t, 'Kurmanji POS')}", v) for t, v in teachers.items()
    ]
    total = {
        k: sum(v[k] for v in teachers.values()) for k in ("minutes", "updates", "bytes")
    }
    rows += [("All four teachers", total)]
    rows += [(f"`{a}`", v) for a, v in result["costs"].items() if a != "teachers"]
    lines += [
        f"| {name} | {v['minutes']:.1f} | {v['updates']:,.0f} | {v['bytes'] / 1e9:.2f} |"
        for name, v in rows
    ]
    return "\n".join([*lines, ""])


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
    print(json.dumps({"missing": result["missing_runs"]}))


if __name__ == "__main__":
    main()
