"""Task inventory: label sets, heads and frozen data sources."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from kurdish_nlp.corpora.readers import KUNER_TYPES, SORANI_POS_TAGS
from kurdish_nlp.corpora.releases import load
from kurdish_nlp.corpora.translit import romanize
from kurdish_nlp.ner.build import read_jsonl
from kurdish_nlp.ner.build import verify as verify_ner
from kurdish_nlp.ner.dataset import sha256
from kurdish_nlp.pos.conllu import UPOS

ADYAN_TYPES = (
    "COUNTRY", "CURRENCY", "DAY", "EQUIPMENT", "EVENT", "LOC", "MISC", "MONTH",
    "ORG", "PER", "POLITICAL_PARTY", "POSITION", "RELIGION", "SEASON", "SPORT",
)  # fmt: skip
LID_LABELS = ("ar", "ckb", "en", "fa", "kmr", "sdh", "tr")


def bio(types) -> tuple[str, ...]:
    return ("O", *(f"{prefix}-{kind}" for kind in types for prefix in "BI"))


HEADS = {
    "ner_ckb": bio(ADYAN_TYPES),
    "ner_kmr": bio(KUNER_TYPES),
    "pos_ckb": SORANI_POS_TAGS,
    "upos": UPOS,
    "lid": LID_LABELS,
}


@dataclass(frozen=True)
class Task:
    kind: str  # ner | pos | lid
    head: str
    release: str
    sources: tuple[str, ...] = ()


TASKS = {
    "ckb-ner": Task("ner", "ner_ckb", "sorani-ner-v2.0"),
    "kmr-ner": Task("ner", "ner_kmr", "kurmanji-ner-v1.0"),
    "ckb-pos": Task("pos", "pos_ckb", "sorani-pos-v1.0"),
    "kmr-pos": Task("pos", "upos", "kurmanji-pos-v2.1"),
    "fa-pos": Task("pos", "upos", "ud-donors-v1.0", ("ud-fa-seraji",)),
    "tr-pos": Task("pos", "upos", "ud-donors-v1.0", ("ud-tr-boun",)),
    "lid": Task("lid", "lid", "dataset-v1"),
}


def _rank(seed: int, name: str) -> bytes:
    return hashlib.sha256(f"{seed}:{name}".encode()).digest()


def subsample(records: list[dict], limit: int | None, seed: int = 1729) -> list[dict]:
    """Nested, order-independent subsets: a smaller limit is always a subset."""
    if limit is None or limit >= len(records):
        return records
    chosen = sorted(records, key=lambda r: _rank(seed, r["id"]))[:limit]
    return sorted(chosen, key=lambda r: r["id"])


def _lid(root: Path, split: str) -> list[dict]:
    base = root / "data/langid/builds/dataset-v1"
    lock = json.loads((root / "configs/langid/dataset-v1.lock.json").read_text("utf-8"))
    expected = json.dumps(lock)
    path = base / f"{split}.jsonl"
    if sha256(path) not in expected:
        raise ValueError("Language-ID split differs from its frozen lock")
    return [
        {
            "id": r["id"],
            "tokens": r["text"].split() or [r["text"]],
            "labels": r["label"],
        }
        for r in read_jsonl(path)
    ]


def records(
    root: Path,
    name: str,
    split: str,
    *,
    limit: int | None = None,
    latin: bool = False,
) -> list[dict]:
    """Load one frozen partition. ``limit`` is per class for language ID."""
    task = TASKS[name]
    if task.release == "sorani-ner-v2.0":
        base = root / "data/ner/builds/sorani-ner-v2.0"
        verify_ner(base, root / "configs/ner/ner-v2.lock.json")
        rows = [
            {"id": r["id"], "tokens": r["tokens"], "labels": r["tags"]}
            for r in read_jsonl(base / f"{split}.jsonl")
        ]
    elif task.kind == "lid":
        rows = _lid(root, split)
        if limit is not None:
            by_class = {label: [] for label in LID_LABELS}
            for row in rows:
                by_class[row["labels"]].append(row)
            return [r for rs in by_class.values() for r in subsample(rs, limit)]
        return rows
    else:
        rows = load(root, task.release, split)
        if task.sources:
            rows = [r for r in rows if r["source"] in task.sources]
    rows = subsample(rows, limit)
    if latin:
        rows = [{**r, "tokens": [romanize(t) for t in r["tokens"]]} for r in rows]
    return rows
