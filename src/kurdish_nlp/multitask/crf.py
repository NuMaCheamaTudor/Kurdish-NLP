"""Linear-chain CRF baseline over the same features as the linear baseline.

    python -m kurdish_nlp.multitask.crf dev|test [names]

The linear baseline scores each word on its own. A CRF also learns which labels
follow each other, and is the usual non-neural reference for tagging.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

from kurdish_nlp.corpora.releases import encoded

from .classical import SYSTEMS, features, wrap
from .evaluation import entity_vocabulary, report, vocabulary
from .experiment import LOCK
from .tasks import TASKS, records

OUTPUT = Path("artifacts/multitask/crf")
PENALTIES = (0.001, 0.01, 0.1, 1.0, 10.0)  # L2 strength; chosen on development data.
ITERATIONS = 100


def repair(tags: list[str]) -> tuple[list[str], int]:
    """Read an inside tag that continues nothing as a beginning, and count it.

    A CRF gives unseen label pairs a weight of zero, not of minus infinity, so
    it can emit a few of them. This is the convention of the CoNLL scorer.
    """
    fixed, changes = [], 0
    for tag in tags:
        previous = fixed[-1] if fixed else "O"
        if tag.startswith("I-") and previous[2:] != tag[2:]:
            tag, changes = f"B-{tag[2:]}", changes + 1
        fixed.append(tag)
    return fixed, changes


def fit(rows: list[dict], penalty: float, path: Path) -> None:
    import pycrfsuite

    trainer = pycrfsuite.Trainer(algorithm="lbfgs", verbose=False)
    trainer.set_params({"c1": 0.0, "c2": penalty, "max_iterations": ITERATIONS})
    for row in rows:
        # Masked labels split a sentence; the CRF never sees an invented label.
        start = 0
        for stop in range(len(row["tokens"]) + 1):
            if stop < len(row["tokens"]) and row["labels"][stop] is not None:
                continue
            if stop > start:
                items = [features(row["tokens"], i) for i in range(start, stop)]
                trainer.append(items, row["labels"][start:stop])
            start = stop + 1
    trainer.train(str(path))


def tag(path: Path, rows: list[dict], is_ner: bool) -> tuple[list[list[str]], int]:
    import pycrfsuite

    tagger = pycrfsuite.Tagger()
    tagger.open(str(path))
    outputs, repairs = [], 0
    for row in rows:
        labels = tagger.tag(
            [features(row["tokens"], i) for i in range(len(row["tokens"]))]
        )
        if is_ner:
            labels, changed = repair(labels)
            repairs += changed
        outputs.append(labels)
    tagger.close()
    return outputs, repairs


def run(root: Path, name: str, split: str) -> tuple[dict, list[list[str]]]:
    if split == "test" and not (root / LOCK).is_file():
        raise ValueError("Test evaluation requires the committed selection lock")
    options = SYSTEMS[name]
    task = options.get("task", name)
    is_ner = TASKS[task].kind == "ner"
    train = records(root, task, "train", limit=options.get("limit"))
    dev = records(root, task, "dev")
    rows = dev if split == "dev" else records(root, task, split)
    seen = entity_vocabulary(train) if is_ner else vocabulary(train)
    tuning, seconds = {}, {}
    with tempfile.TemporaryDirectory() as temporary:
        for penalty in PENALTIES:
            path, begin = Path(temporary) / f"{penalty}.crf", time.monotonic()
            fit(train, penalty, path)
            seconds[str(penalty)] = round(time.monotonic() - begin, 1)
            guess, _ = tag(path, dev, is_ner)
            tuning[penalty] = report(task, dev, wrap(guess))["headline"]
        penalty = max(PENALTIES, key=lambda p: (tuning[p], p))
        path = Path(temporary) / f"{penalty}.crf"
        guess, repairs = tag(path, rows, is_ner)
        size = path.stat().st_size
    result = {
        "task": task,
        "split": split,
        "train_records": len(train),
        "crf": report(task, rows, wrap(guess), seen=seen)
        | {
            "l2": penalty,
            "dev_by_l2": {str(p): v for p, v in tuning.items()},
            "repaired_tags": repairs,
            "training_seconds": seconds,
            "model_bytes": size,
        },
    }
    if name == "kmr-pos":
        ud = [i for i, r in enumerate(rows) if r["id"].startswith("ud-kmr-")]
        result["crf@ud"] = report(
            task, [rows[i] for i in ud], wrap([guess[i] for i in ud]), seen=seen
        )
    return result, guess


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("names", nargs="*")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    for name in args.names or list(SYSTEMS):
        output = args.root / OUTPUT / f"{name}-{args.split}.json"
        if output.exists():
            print(f"SKIP {output.name}")
            continue
        result, guess = run(args.root, name, args.split)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.with_suffix(".predictions.json").write_text(json.dumps({"crf": guess}))
        output.write_bytes(encoded(result))
        scores = {
            k: round(100 * v["headline"], 2)
            for k, v in result.items()
            if isinstance(v, dict)
        }
        extra = {
            k: result["crf"][k] for k in ("l2", "repaired_tags", "training_seconds")
        }
        print(
            f"DONE {name} {args.split} {json.dumps(scores)} {json.dumps(extra)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
