"""Independent audit of the multitask-v1 data, predictions and runs.

    python -m kurdish_nlp.multitask.audit data
    python -m kurdish_nlp.multitask.audit runs [--weights] [--split test]
    python -m kurdish_nlp.multitask.audit reload joint-s1729 single-kmr-ner-s42

Text normalization, leakage search, entity extraction and metrics are written
again here on purpose. Importing the audited functions would hide their errors.
Only counts are written; no corpus text leaves the data directories.
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from kurdish_nlp.corpora.releases import encoded, load
from kurdish_nlp.ner.dataset import sha256

from . import experiment
from .tasks import TASKS, records

OUTPUT = Path("docs/research/results")
CONFIGS = (
    "experiments-v1.json",
    "ablations-v1.json",
    "budget-v1.json",
    "robustness-v1.json",
)
WIDTH, COVERED = 5, 0.5
TOLERANCE = 1e-9
# The batching fix described in the protocol's amendment log.
KNOWN_CODE_CHANGE = "encoding.py"
FOLD = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ە": "ه", "ة": "ه", "ـ": ""})


# Data -----------------------------------------------------------------------


def words(tokens: list[str]) -> tuple[str, ...]:
    """Letters and digits only, so different tokenizers still match."""
    text = unicodedata.normalize("NFKC", " ".join(tokens)).translate(FOLD).casefold()
    kept = "".join(
        c if c.isalnum() or c.isspace() else "" if unicodedata.category(c) in {"Mn", "Cf"} else " "
        for c in text
    )  # fmt: skip
    return tuple(kept.split())


def grams(sequence: tuple[str, ...]) -> set[int]:
    return {hash(sequence[i : i + WIDTH]) for i in range(len(sequence) - WIDTH + 1)}


def overlap(evaluation: list[dict], training: list[dict]) -> dict:
    """Held-out records whose text also occurs in a training pool.

    ``covered`` asks for half of a record's 5-word sequences anywhere in the
    pool. That is stricter than the pairwise rule used to build the releases.
    """
    seen, pool = set(), set()
    for row in training:
        sequence = words(row["tokens"])
        seen.add(sequence)
        pool |= grams(sequence)
    result = Counter(records=len(evaluation))
    for row in evaluation:
        sequence = words(row["tokens"])
        if sequence and sequence in seen:
            result["identical" if len(sequence) >= WIDTH else "identical_short"] += 1
        result["covered"] += is_covered(sequence, pool)
    return {
        k: result[k] for k in ("records", "identical", "identical_short", "covered")
    }


def is_covered(sequence: tuple[str, ...], pool: set[int]) -> bool:
    own = grams(sequence)
    return bool(own) and len(own & pool) / len(own) >= COVERED


def uncovered(root: Path, task: str, split: str) -> list[int]:
    """Positions of held-out records that share little text with the full pool."""
    pool: set[int] = set()
    for row in records(root, task, "train"):
        pool |= grams(words(row["tokens"]))
    rows = records(root, task, split)
    return [i for i, r in enumerate(rows) if not is_covered(words(r["tokens"]), pool)]


def data_audit(root: Path) -> dict:
    pools = {
        name: records(root, name, "train", limit=400 if name == "lid" else None)
        for name in TASKS
    }
    evaluated = [t for t in TASKS if t not in ("fa-pos", "tr-pos")]
    partitions = {
        f"{t}/{s}": records(root, t, s) for t in evaluated for s in ("dev", "test")
    }
    partitions["agackner/test"] = load(root, "sorani-ner-external-v1.0", "test")
    matrix = {
        held: {name: overlap(rows, pool) for name, pool in pools.items()}
        for held, rows in partitions.items()
    }
    between = {
        t: overlap(partitions[f"{t}/test"], partitions[f"{t}/dev"]) for t in evaluated
    }
    return {
        "rule": {"words": WIDTH, "covered_share": COVERED},
        "training_records": {k: len(v) for k, v in pools.items()},
        "held_out_text_in_training_pools": matrix,
        "test_text_in_development_data": between,
        "official_files_unchanged": official_files(root),
    }


def official_files(root: Path) -> dict:
    """Parse the published test files again and compare them with the releases."""
    lock = json.loads((root / "configs/corpora/sources.lock.json").read_text("utf-8"))
    kuner = root / lock["sources"]["kuner"]["directory"] / "test.txt"
    pinned = json.loads((root / "configs/pos/source-v2.lock.json").read_text("utf-8"))
    treebank = root / pinned["files"]["test"]["path"]
    raw_ner = []
    for line in kuner.read_text("utf-8-sig").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            raw_ner.append((parts[0], parts[-1]))
    raw_pos = []
    for line in treebank.read_text("utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) == 10 and parts[0].isdigit():
            raw_pos.append((parts[1], parts[3]))
    built_ner = pairs(load(root, "kurmanji-ner-v1.0", "test"))
    built_pos = pairs(
        r
        for r in load(root, "kurmanji-pos-v2.1", "test")
        if r["id"].startswith("ud-kmr-")
    )
    return {
        "kurmanji-ner-v1.0": {
            "tokens": len(raw_ner),
            "identical": raw_ner == built_ner,
        },
        "kurmanji-pos-v2.1 (UD)": {
            "tokens": len(raw_pos),
            "identical": raw_pos == built_pos,
        },
    }


def pairs(rows) -> list[tuple]:
    return [p for r in rows for p in zip(r["tokens"], r["labels"], strict=True)]


# Predictions ----------------------------------------------------------------


def entities(tags: list[str]) -> set[tuple[int, int, str]]:
    """Strict BIO reading: an inside tag must continue an entity of its type."""
    found, current = set(), None
    for i, tag in enumerate(tags):
        prefix, _, kind = tag.partition("-")
        if prefix == "I":
            if current is None or current[2] != kind:
                raise ValueError(f"Inside tag without a beginning at {i}")
            current[1] = i + 1
            continue
        if current:
            found.add(tuple(current))
        current = [i, i + 1, kind] if prefix == "B" else None
    if current:
        found.add(tuple(current))
    return found


def f1(hit: int, predicted: int, gold: int) -> float:
    return 2 * hit / (predicted + gold) if predicted + gold else 0.0


def scores(kind: str, gold: list, predicted: list) -> tuple[float, float]:
    """(headline, macro F1) from label sequences, written from the definitions."""
    hit, emitted, support = Counter(), Counter(), Counter()
    right = total = 0
    for i, (g, p) in enumerate(zip(gold, predicted, strict=True)):
        if len(g) != len(p):
            raise ValueError(f"Record {i}: {len(p)} labels for {len(g)} words")
        if kind == "ner":
            wanted, given = entities(g), entities(p)
            support.update(e[2] for e in wanted)
            emitted.update(e[2] for e in given)
            hit.update(e[2] for e in wanted & given)
            continue
        for a, b in zip(g, p):
            if a is None:
                continue
            total += 1
            right += a == b
            support[a] += 1
            emitted[b] += 1
            hit[a] += a == b
    macro = [f1(hit[k], emitted[k], support[k]) for k in support]
    if kind == "ner":
        headline = f1(sum(hit.values()), sum(emitted.values()), sum(support.values()))
    else:
        headline = right / total
    return headline, sum(macro) / len(macro)


def run_audit(
    root: Path,
    directory: Path,
    planned: dict,
    split: str,
    weights: bool,
    clean: dict[str, list[int]] | None = None,
):
    """Problems found in one finished run. An empty list means it passed.

    ``clean`` maps a task to the records kept when overlapping text is removed.
    """
    result = json.loads((directory / "run.json").read_text("utf-8"))
    identity, problems, reduced = result["identity"], [], {}
    if identity["config"] != planned:
        problems.append("configuration differs from the tracked file")
    if not result["training"]["completed"]:
        problems.append("training did not complete")
    if weights and sha256(directory / "model.safetensors") != result["model_sha256"]:
        problems.append("weights differ from the recorded hash")
    reported = (
        result["development"]
        if split == "dev"
        else json.loads((directory / "test.json").read_text("utf-8"))
    )
    compared = 0
    for task in planned["evaluate"]:
        kind = TASKS[task].kind
        rows = records(root, task, split)
        path = directory / f"predictions-{split}-{task}.jsonl"
        guesses = [json.loads(x) for x in path.read_text("utf-8").splitlines()]
        if [r["id"] for r in rows] != [g["id"] for g in guesses]:
            problems.append(f"{task}: predictions are not aligned with the data")
            continue
        if any(not 0 <= c <= 1 for g in guesses for c in g["confidence"]):
            problems.append(f"{task}: confidence outside 0 to 1")
        gold = [r["labels"] if kind != "lid" else [r["labels"]] for r in rows]
        parts = {task: range(len(rows))}
        if task == "kmr-pos":
            for name, prefix in (("ud", "ud-kmr-"), ("bezeyni", "bezeyni-")):
                parts[f"{task}@{name}"] = [
                    i for i, r in enumerate(rows) if r["id"].startswith(prefix)
                ]
        for name, chosen in parts.items():
            mine = scores(
                kind, [gold[i] for i in chosen], [guesses[i]["labels"] for i in chosen]
            )
            theirs = (reported[name]["headline"], reported[name]["macro_f1"])
            compared += 2
            if name in (clean or {}):
                kept = clean[name]
                reduced[name] = scores(
                    kind, [gold[i] for i in kept], [guesses[i]["labels"] for i in kept]
                )[0]
            if max(abs(a - b) for a, b in zip(mine, theirs)) > TOLERANCE:
                problems.append(f"{name}: recomputed {mine}, reported {theirs}")
    return problems, compared, identity, reduced


def runs_audit(root: Path, split: str = "dev", weights: bool = False) -> dict:
    finished, missing, failed, compared = [], [], {}, 0
    clean = {t: uncovered(root, t, split) for t in ("ckb-ner", "kmr-ner")}
    sensitivity = defaultdict(dict)
    code = defaultdict(lambda: defaultdict(list))
    for name in CONFIGS:
        config = experiment.load_config(root, Path("configs/multitask") / name)
        if split == "test" and name != CONFIGS[0]:
            continue  # Exploratory runs never see test data.
        for arm, spec in config["arms"].items():
            if spec.get("pilot"):
                continue
            for seed in config["seeds"]:
                directory = experiment.run_directory(root, arm, seed)
                marker = "run.json" if split == "dev" else "test.json"
                if not (directory / marker).is_file():
                    missing.append(directory.name)
                    continue
                planned = experiment.resolve(config, arm, seed)
                problems, count, identity, reduced = run_audit(
                    root, directory, planned, split, weights, clean
                )
                for task, value in reduced.items():
                    sensitivity[task][directory.name] = value
                compared += count
                finished.append(directory.name)
                if problems:
                    failed[directory.name] = problems
                for file, digest in identity["code"].items():
                    code[file][digest].append(directory.name)
    changed = {f: list(v.values()) for f, v in code.items() if len(v) > 1}
    unexpected = {f: v for f, v in changed.items() if f != KNOWN_CODE_CHANGE}
    return {
        "split": split,
        "runs_checked": len(finished),
        "runs_missing": missing,
        "weights_hashed": weights,
        "scores_recomputed": compared,
        "problems": failed,
        "headline_without_overlapping_text": {
            t: {"records_kept": len(clean[t]), "runs": runs}
            for t, runs in sensitivity.items()
        },
        "code_versions": {f: [len(g) for g in v] for f, v in changed.items()},
        "unexplained_code_changes": sorted(unexpected),
        "passed": not failed and not unexpected,
    }


def reload_audit(root: Path, names: list[str], device: str = "auto") -> dict:
    """Load saved weights again and repeat the development predictions.

    A hash shows that a file is unchanged. This shows that it still gives the
    recorded output, so the test evaluation will measure the model that was
    selected. A few labels may differ, because GPU kernels are not bit-exact.
    """
    from .evaluation import predict

    result = {}
    tokenizer = experiment.tokenizer_for(root)
    for name in names:
        arm, _, seed = name.rpartition("-s")
        model, config, target, directory = experiment.load_run(
            root, arm, int(seed), device
        )
        tasks = {}
        for task in config["evaluate"]:
            if TASKS[task].kind == "lid":
                continue  # Same encoder; its 12,468 texts would dominate the time.
            path = directory / f"predictions-dev-{task}.jsonl"
            saved = [
                json.loads(x)["labels"] for x in path.read_text("utf-8").splitlines()
            ]
            again = predict(
                model, tokenizer, records(root, task, "dev"), task,
                device=target, max_subwords=config["max_subwords"],
            )  # fmt: skip
            same = [a == b for x, y in zip(saved, again, strict=True)
                    for a, b in zip(x, y["labels"], strict=True)]  # fmt: skip
            tasks[task] = {"labels": len(same), "different": same.count(False)}
        result[name] = {"device": target.type, "tasks": tasks}
        del model
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("data", "runs", "reload"))
    parser.add_argument("names", nargs="*", help="runs for the reload check")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--weights", action="store_true", help="hash every weight file")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if args.part == "data":
        result, name = data_audit(args.root), "audit-data.json"
    elif args.part == "reload":
        result = reload_audit(args.root, args.names, args.device)
        name = "audit-reload.json"
    else:
        result = runs_audit(args.root, args.split, args.weights)
        name = f"audit-runs-{args.split}.json"
    output = args.root / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    (output / name).write_bytes(encoded(result))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
