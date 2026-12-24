"""Does splitting words into many subwords go with more errors?

    python -m kurdish_nlp.multitask.fragmentation

Development data only. The CRF baseline is the control: it reads whole words, so
words that are simply hard are hard for it too. A gap that grows with the number
of subwords points at the tokenizer; it does not prove a cause.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from kurdish_nlp.corpora.releases import encoded

from . import experiment
from .classical import SYSTEMS, key
from .evaluation import vocabulary
from .experiment import run_directory
from .tasks import TASKS, records

OUTPUT = Path("docs/research/results/fragmentation-dev.json")
ARMS = {
    "ckb-ner": "single-ckb-ner",
    "kmr-ner": "single-kmr-ner",
    "ckb-pos": "single-ckb-pos",
}
BUCKETS = (1, 2, 3, 4, 5)  # The last one means "five or more".
MARKER = "\u2581"


def pieces(tokenizer, rows: list[dict]) -> list[tuple[int, bool]]:
    """(number of subwords, first subword is a bare word marker) for every word."""
    marker = tokenizer.convert_tokens_to_ids(MARKER)
    result = []
    for start in range(0, len(rows), 256):
        batch = tokenizer(
            [r["tokens"] for r in rows[start : start + 256]],
            is_split_into_words=True,
            add_special_tokens=False,
        )
        for i, row in enumerate(rows[start : start + 256]):
            found = [[] for _ in row["tokens"]]
            for token, word in zip(batch["input_ids"][i], batch.word_ids(i)):
                found[word].append(token)
            result += [(len(f), bool(f) and f[0] == marker) for f in found]
    return result


def table(counts, seen, neural, control, keep) -> list[dict]:
    """Accuracy by number of subwords, for words in and outside the training data.

    ``neural`` has one row per seed; ``control`` is a single system.
    """
    size, rows = np.minimum(counts, BUCKETS[-1]), []
    for known in (True, False):
        for bucket in BUCKETS:
            chosen = keep & (size == bucket) & (seen == known)
            if not chosen.any():
                continue
            ours, other = neural[:, chosen].mean(), control[chosen].mean()
            rows.append(
                {
                    "in_training_vocabulary": known,
                    "subwords": bucket,
                    "words": int(chosen.sum()),
                    "neural": float(ours),
                    "crf": float(other),
                    "gap": float(ours - other),
                }
            )
    return rows


def standardized_gap(rows: list[dict]) -> dict:
    """Mean gap for few (1-2) and many (3+) subwords at equal shares of known words."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["subwords"] >= 3, row["in_training_vocabulary"])].append(row)
    share = {
        known: sum(r["words"] for r in rows if r["in_training_vocabulary"] == known)
        for known in (True, False)
    }
    result = {}
    for name, many in (("one_or_two", False), ("three_or_more", True)):
        total = 0.0
        for known, weight in share.items():
            part = grouped.get((many, known), [])
            words = sum(r["words"] for r in part)
            if words:
                gap = sum(r["gap"] * r["words"] for r in part) / words
                total += gap * weight / sum(share.values())
        result[name] = total
    return result


def analyse(root: Path) -> dict:
    tokenizer = experiment.tokenizer_for(root)
    seeds = experiment.load_config(root, Path("configs/multitask/experiments-v1.json"))[
        "seeds"
    ]
    result = {}
    for task, arm in ARMS.items():
        stored = root / f"artifacts/multitask/crf/{task}-dev.predictions.json"
        if not stored.is_file():
            print(f"SKIP {task}: no CRF predictions yet")
            continue
        rows = records(root, task, "dev")
        known = vocabulary(
            records(root, task, "train", limit=SYSTEMS[task].get("limit"))
        )
        parts = pieces(tokenizer, rows)
        gold = np.array([x or "" for r in rows for x in r["labels"]])
        keep = gold != ""
        if TASKS[task].kind == "ner":
            keep &= gold != "O"  # Words outside entities are easy for every system.
        predictions, used = [], []
        for seed in seeds:
            path = run_directory(root, arm, seed) / f"predictions-dev-{task}.jsonl"
            if not (path.parent / "run.json").is_file():
                continue
            lines = path.read_text("utf-8").splitlines()
            predictions.append(
                [x for line in lines for x in json.loads(line)["labels"]]
            )
            used.append(seed)
        control = np.array(
            [x for r in json.loads(stored.read_text("utf-8"))["crf"] for x in r]
        )
        seen = np.array([key(t) in known for r in rows for t in r["tokens"]])
        counts = np.array([n for n, _ in parts])
        by_size = table(
            counts, seen, np.array(predictions) == gold, control == gold, keep
        )
        result[task] = {
            "arm": arm,
            "seeds": used,
            "words": len(counts),
            "scored_words": int(keep.sum()),
            "scored": "words inside gold entities"
            if TASKS[task].kind == "ner"
            else "all words",
            "subwords_per_word": float(counts.mean()),
            "first_subword_is_bare_marker": float(np.mean([m for _, m in parts])),
            "by_subwords": by_size,
            "standardized_gap": standardized_gap(by_size),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    result = analyse(args.root)
    (args.root / OUTPUT).write_bytes(encoded(result))
    for task, value in result.items():
        print(task, value["seeds"], round(value["subwords_per_word"], 2),
              f"bare {value['first_subword_is_bare_marker']:.1%}",
              {k: f"{100 * v:+.2f}" for k, v in value["standardized_gap"].items()})  # fmt: skip
        for r in value["by_subwords"]:
            print("  ", "seen  " if r["in_training_vocabulary"] else "unseen", r["subwords"],
                  str(r["words"]).rjust(6), f"neural {100 * r['neural']:6.2f}  crf {100 * r['crf']:6.2f}",
                  f"gap {100 * r['gap']:+6.2f}")  # fmt: skip


if __name__ == "__main__":
    main()
