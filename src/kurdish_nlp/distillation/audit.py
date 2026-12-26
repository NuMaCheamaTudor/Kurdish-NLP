"""Second, independent computation of every reported score.

    python -m kurdish_nlp.distillation.audit [--weights]

Entity extraction, metrics and the three-type mapping are not imported from the
code that produced the results: the first two come from ``multitask.audit``, which
was written separately, and the mapping is written again here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kurdish_nlp.corpora.releases import encoded, load
from kurdish_nlp.multitask.audit import TOLERANCE, entities, f1, scores
from kurdish_nlp.multitask.tasks import TASKS, records
from kurdish_nlp.ner.dataset import sha256

from . import controlled, experiment, gate, gold

OUTPUT = Path("docs/research/results/distillation/audit.json")
CONFIGS = (controlled.CONFIG, *gate.CONFIGS)
SAME = {"COUNTRY": "LOC", "POLITICAL_PARTY": "ORG"}


def three_types(tags: list[str]) -> set[tuple]:
    found = ((a, b, SAME.get(k, k)) for a, b, k in entities(tags))
    return {e for e in found if e[2] in ("PER", "LOC", "ORG")}


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def check(rows: list[dict], path: Path, task: str, reported: dict) -> list[str]:
    """Compare one file of predictions with the scores in a report."""
    name, guesses, kind = path.stem, read(path), TASKS[task].kind
    if [g["id"] for g in guesses] != [r["id"] for r in rows]:
        return [f"{name}: predictions are not aligned with the data"]
    if any(not 0 <= c <= 1 for g in guesses for c in g["confidence"]):
        return [f"{name}: confidence outside 0 to 1"]
    gold_labels = [r["labels"] if kind != "lid" else [r["labels"]] for r in rows]
    labels = [g["labels"] for g in guesses]
    if name.endswith("agackner"):
        hit = given = wanted = 0
        for g, p in zip(gold_labels, labels, strict=True):
            if len(g) != len(p):
                return [f"{name}: wrong number of labels"]
            a, b = three_types(g), three_types(p)
            hit, given, wanted = hit + len(a & b), given + len(b), wanted + len(a)
        parts = {"agackner": (f1(hit, given, wanted), None)}
    elif name.endswith("morad2024"):
        parts = {"morad2024": scores(kind, gold_labels, labels)}
    else:
        parts = {task: scores(kind, gold_labels, labels)}
        if task == "kmr-pos":
            for part, prefix in (("ud", "ud-kmr-"), ("bezeyni", "bezeyni-")):
                keep = [i for i, r in enumerate(rows) if r["id"].startswith(prefix)]
                parts[f"{task}@{part}"] = scores(
                    kind, [gold_labels[i] for i in keep], [labels[i] for i in keep]
                )
    problems = []
    for part, (headline, macro) in parts.items():
        theirs = reported[part]
        pairs = [(headline, theirs["headline"])]
        if macro is not None:
            pairs.append((macro, theirs["macro_f1"]))
        if any(abs(a - b) > TOLERANCE for a, b in pairs):
            problems.append(f"{part}: recomputed {pairs[0][0]}, reported {pairs[0][1]}")
    return problems


def audit(root: Path, weights: bool = False) -> dict:
    problems, checked, missing, compared, code = {}, [], [], 0, {}
    locked = {}
    if (root / gate.LOCK).is_file():
        locked = json.loads((root / gate.LOCK).read_text("utf-8"))["runs"]

    def rows_of(name: str, split: str) -> tuple[list[dict], str]:
        if name == "agackner":
            return load(root, "sorani-ner-external-v1.0", "test"), "ckb-ner"
        if name == "morad2024":
            return gold.morad(root)[0], "kmr-pos"
        return records(root, name, split), name

    def files(directory: Path, split: str, reported: dict) -> list[str]:
        nonlocal compared
        found = []
        for path in sorted(directory.glob(f"predictions-{split}-*.jsonl")):
            rows, task = rows_of(path.stem.removeprefix(f"predictions-{split}-"), split)
            found += check(rows, path, task, reported)
            compared += (
                1 if path.stem.endswith("agackner") else 6 if task == "kmr-pos" else 2
            )
        return found

    for config_path in CONFIGS:
        config = experiment.load_config(root, config_path)
        for arm in config["arms"]:
            for seed in config["seeds"]:
                directory = experiment.run_directory(root, arm, seed)
                if directory.name in {*checked, *missing}:
                    continue  # The combined arm is named in two configurations.
                if not (directory / "run.json").is_file():
                    missing.append(directory.name)
                    continue
                run = json.loads((directory / "run.json").read_text("utf-8"))
                found = files(directory, "dev", run["development"])
                if run["identity"]["config"] != experiment.resolve(
                    root, config, arm, seed
                ):
                    found.append("configuration differs from the tracked file")
                if not run["training"]["completed"]:
                    found.append("training did not complete")
                if (
                    weights
                    and sha256(directory / "model.safetensors") != run["model_sha256"]
                ):
                    found.append("weights differ from the recorded hash")
                if (directory / "test.json").is_file():
                    if (
                        locked.get(directory.name, {}).get("model_sha256")
                        != run["model_sha256"]
                    ):
                        found.append("held-out result of a run that is not in the lock")
                    found += files(
                        directory,
                        "test",
                        json.loads((directory / "test.json").read_text("utf-8")),
                    )
                for file, digest in run["identity"]["code"].items():
                    code.setdefault(file, set()).add(digest)
                checked.append(directory.name)
                if found:
                    problems[directory.name] = found
    references = sorted(p for p in (root / gate.REFERENCE).glob("*") if p.is_dir())
    for directory in references:
        reported = {}
        for path in directory.glob("*.json"):
            value = json.loads(path.read_text("utf-8"))
            reported |= value if path.stem == "test" else {path.stem: value}
        if found := files(directory, "test", reported):
            problems[directory.name] = found
    return {
        "runs_checked": len(checked),
        "references_checked": len(references),
        "runs_not_trained": missing,
        "weights_hashed": weights,
        "scores_recomputed": compared,
        "problems": problems,
        "code_versions": {k: len(v) for k, v in code.items() if len(v) > 1},
        "passed": not problems,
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
