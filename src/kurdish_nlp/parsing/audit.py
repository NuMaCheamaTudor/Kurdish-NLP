"""Check the parser's scores with the official script of the CoNLL 2018 shared task.

    python -m kurdish_nlp.parsing.audit <conll18_ud_eval.py>

The script is not part of this repository. It is available from
https://github.com/ufal/conll2018 (evaluation_script) and must have the hash below.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from kurdish_nlp.corpora.releases import encoded, load
from kurdish_nlp.ner.dataset import sha256

from .data import RELEASE
from .experiment import INVENTORY, LOCK, RUNS, read_predictions
from .results import OUTPUT, conllu

SCRIPT = "589506a892ccb4aa8b0164b2dcc6536ecb571441786f0618c0f6328656c1a582"
OFFICIAL = {"UPOS": "upos", "UAS": "uas", "LAS": "las"}
TOLERANCE = 6e-5  # The script prints percentages with two decimals.


def official(script: Path, gold: str, guess: str) -> dict[str, float]:
    """F1 per metric. For given words it equals the share of correct words."""
    if sha256(script) != SCRIPT:
        raise ValueError("This is not the reviewed version of the official script")
    with tempfile.TemporaryDirectory() as folder:
        paths = [Path(folder) / name for name in ("gold.conllu", "system.conllu")]
        for path, text in zip(paths, (gold, guess)):
            path.write_text(text, "utf-8")
        done = subprocess.run(
            [sys.executable, "-I", str(script), "-v", *map(str, paths)],
            check=True,
            capture_output=True,
            text=True,
        )
    rows = re.findall(
        r"^(\w+)\s*\|\s*[\d.]+ \|\s*[\d.]+ \|\s*([\d.]+)", done.stdout, re.MULTILINE
    )
    return {name: float(value) / 100 for name, value in rows}


def recount(gold: str, guess: str) -> dict[str, float]:
    """All features and full relations, which the official script shortens."""
    pairs = [
        (a.split("\t"), b.split("\t"))
        for a, b in zip(gold.splitlines(), guess.splitlines(), strict=True)
        if a and a[0] != "#"
    ]
    features = sum(a[5] == b[5] for a, b in pairs)
    labelled = sum(a[6:8] == b[6:8] for a, b in pairs)
    return {
        "ufeats": features / len(pairs),
        "las_subtypes": labelled / len(pairs),
    }


def compare(script: Path, records, predictions, reported: dict) -> list[str]:
    """Names of the metrics that differ from the reported value."""
    gold, guess = conllu(records), conllu(records, predictions)
    found = official(script, gold, guess)
    second = {ours: found[theirs] for theirs, ours in OFFICIAL.items()}
    second |= recount(gold, guess)
    return [
        f"{k}: reported {reported[k]:.6f}, second count {v:.6f}"
        for k, v in second.items()
        if abs(reported[k] - v) > TOLERANCE
    ]


def audit(root: Path, script: Path) -> dict:
    lock = json.loads((root / LOCK).read_text("utf-8"))
    report = json.loads((root / OUTPUT / "test.json").read_text("utf-8"))
    records, problems = load(root, RELEASE, "test"), {}
    if sha256(root / INVENTORY) != lock["labels_sha256"]:
        problems["labels"] = ["The label sets changed after the lock"]
    for name, entry in lock["runs"].items():
        directory = root / RUNS / name
        test = json.loads((directory / "test.json").read_text("utf-8"))
        path, found = directory / "predictions-test.jsonl", []
        if sha256(path) != test["predictions_sha256"]:
            found.append("Predictions changed after the test")
        if sha256(directory / "model.safetensors") != entry["model_sha256"]:
            found.append("Weights differ from the lock")
        reported = report["systems"][entry["arm"]]["by_seed"][str(entry["seed"])]
        found += compare(script, records, read_predictions(path), reported)
        if found:
            problems[name] = found
    return {
        "script_sha256": SCRIPT,
        "runs_checked": len(lock["runs"]),
        "problems": problems,
        "passed": not problems,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("script", type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    value = audit(args.root, args.script)
    (args.root / OUTPUT / "audit.json").write_bytes(encoded(value))
    print(json.dumps(value, indent=1))
    if not value["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
