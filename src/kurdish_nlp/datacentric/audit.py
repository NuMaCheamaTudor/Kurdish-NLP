"""Second, independent computation of every score of the data-centric study.

    python -m kurdish_nlp.datacentric.audit [--weights]

Entity extraction and metrics come from ``multitask.audit``, which was written
separately from the evaluation code. The mapping to three types and the removal
of punctuation are written again here.
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path

from kurdish_nlp.corpora.releases import encoded
from kurdish_nlp.multitask.audit import TOLERANCE, entities, f1, scores
from kurdish_nlp.ner.dataset import sha256

from . import experiment, gate, results
from .tasks import TASKS, rows

OUTPUT = Path("docs/research/results/datacentric/audit.json")
PLACE, PARTY = {"GEO", "LOC", "COUNTRY"}, {"ORG", "POLITICAL_PARTY"}


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def wordlike(token: str) -> bool:
    return any(unicodedata.category(c)[0] in "LN" for c in token)


def trimmed(tokens: list[str], tags: list[str]) -> set[tuple]:
    """Entities whose first and last words are not punctuation."""
    found = set()
    for first, stop, kind in entities(tags):
        inside = [i for i in range(first, stop) if wordlike(tokens[i])]
        if inside:
            found.add((inside[0], inside[-1] + 1, kind))
    return found


def three(found: set[tuple]) -> set[tuple]:
    names = dict.fromkeys(PLACE, "LOC") | dict.fromkeys(PARTY, "ORG") | {"PER": "PER"}
    return {(a, b, names[k]) for a, b, k in found if k in names}


def entity_score(data: list[dict], predictions: list[dict], coarse: bool) -> float:
    hit = given = wanted = 0
    for row, prediction in zip(data, predictions, strict=True):
        truth = set(entities(row["labels"]))
        guess = trimmed(row["tokens"], prediction["labels"])
        if coarse:
            truth, guess = three(truth), three(guess)
        hit += len(truth & guess)
        given += len(guess)
        wanted += len(truth)
    return f1(hit, given, wanted)


def other_score(task: str, data: list[dict], predictions: list[dict]) -> float:
    kind = TASKS[task].kind
    truth = [r["labels"] if kind != "lid" else [r["labels"]] for r in data]
    return scores(kind, truth, [p["labels"] for p in predictions])[0]


def close(a: float, b: float) -> bool:
    return abs(a - b) <= TOLERANCE


def check_development(root: Path, directory: Path, run: dict) -> tuple[int, list[str]]:
    problems, compared = [], 0
    for path in sorted(directory.glob("predictions-dev-*.jsonl")):
        task = path.stem.removeprefix("predictions-dev-")
        data, predictions = rows(root, task, "dev"), read(path)
        if [r["id"] for r in data] != [p["id"] for p in predictions]:
            problems.append(f"{task}: predictions are not aligned with the data")
            continue
        parts = {task: list(range(len(data)))} | experiment.parts_of(task, data)
        for name, chosen in parts.items():
            value = other_score(
                task, [data[i] for i in chosen], [predictions[i] for i in chosen]
            )
            compared += 1
            if not close(value, run["development"][name]["headline"]):
                problems.append(f"{name}: development score differs ({value})")
    return compared, problems


def check_board(root: Path, board: str, arm: str, seed: int, reported: float) -> bool:
    name = results.BOARDS[board][0]
    run = arm if arm == gate.RELEASED else f"{arm}-s{seed}"
    folder, _, short = run.rpartition("/")
    if folder == "datacentric":
        path = root / experiment.RUNS / short / f"predictions-test-{name}.jsonl"
        predictions = read(path)
    elif name == gate.KARIM:
        path = root / gate.REFERENCE / short / "predictions-test-karim-normalized.jsonl"
        predictions = read(path)
    else:
        predictions = results.guesses(root, run, name)
    data, task = gate.held_out(root, name)
    if board in ("agackner", "karim3", "karim"):
        value = entity_score(data, predictions, board != "karim")
    else:
        if "@" in board:
            chosen = experiment.parts_of(name, data)[board]
            data = [data[i] for i in chosen]
            predictions = [predictions[i] for i in chosen]
        value = other_score(task, data, predictions)
    return close(value, reported)


def audit(root: Path, weights: bool = False) -> dict:
    problems, compared, checked, code = {}, 0, [], {}
    lock = {}
    if (root / gate.LOCK).is_file():
        lock = json.loads((root / gate.LOCK).read_text("utf-8"))["runs"]
    for path in (*gate.CONFIGS, gate.ABLATIONS, gate.CONTROLS):
        if not (root / path).is_file():
            continue
        config = experiment.load_config(root, path)
        for arm in config["arms"]:
            for seed in config["seeds"]:
                directory = experiment.run_directory(root, arm, seed)
                if not (directory / "run.json").is_file():
                    continue
                run = json.loads((directory / "run.json").read_text("utf-8"))
                number, found = check_development(root, directory, run)
                compared += number
                if run["identity"]["config"] != experiment.resolve(config, arm, seed):
                    found.append("configuration differs from the tracked file")
                if not run["training"]["completed"]:
                    found.append("training did not complete")
                if (
                    weights
                    and sha256(directory / "model.safetensors") != run["model_sha256"]
                ):
                    found.append("weights differ from the recorded hash")
                if (directory / "test.json").is_file():
                    tested = json.loads((directory / "test.json").read_text("utf-8"))
                    frozen = lock.get(directory.name, {}).get("model_sha256")
                    if not frozen == run["model_sha256"] == tested["model_sha256"]:
                        found.append("held-out result of a run that is not in the lock")
                    found += [
                        f"{name}: stored test predictions changed"
                        for name, entry in tested["predictions"].items()
                        if sha256(directory / f"predictions-test-{name}.jsonl")
                        != entry["sha256"]
                    ]
                for file, digest in run["identity"]["code"].items():
                    code.setdefault(file, set()).add(digest)
                checked.append(directory.name)
                if found:
                    problems[directory.name] = found
    report = root / results.OUTPUT / "test.json"
    if report.is_file():
        for board, table in json.loads(report.read_text("utf-8"))["scores"].items():
            for arm, value in table.items():
                for seed, score in value["seeds"].items():
                    compared += 1
                    if not check_board(root, board, arm, int(seed), score):
                        problems.setdefault(f"{arm}-s{seed}", []).append(board)
    return {
        "runs_checked": len(checked),
        "scores_recomputed": compared,
        "weights_hashed": weights,
        "problems": problems,
        "code_versions": {k: len(v) for k, v in code.items() if len(v) > 1},
        "passed": bool(checked) and not problems,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", action="store_true", help="hash every weight file")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    result = audit(args.root, args.weights)
    output = args.root / OUTPUT
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(encoded(result))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
