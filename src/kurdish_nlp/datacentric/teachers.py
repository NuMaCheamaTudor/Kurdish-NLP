"""Ensemble teachers, and how far each of their labels can be trusted.

A teacher is a fixed list of finished runs. Its distribution for a word is the
mean of its members' probabilities, so disagreement lowers its confidence.

Trust in a teacher's label is that confidence, and zero where the label
contradicts a label that people gave to the same word: a name cannot start on a
verb, and the first word of a person or place is nominal. Nothing is replaced or
corrected; an untrusted word simply teaches nothing.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from kurdish_nlp.corpora.releases import encoded
from kurdish_nlp.distillation.soft_labels import FLOOR, blind, text_digest
from kurdish_nlp.multitask.evaluation import word_log_probs
from kurdish_nlp.multitask.punctuation import is_word

from .tasks import HEADS, TASKS

CACHE = Path("artifacts/datacentric/soft-labels")
MINIMUM = 0.5  # Below this a label is more likely wrong than right.
NOMINAL = frozenset({"NOUN", "PROPN", "ADJ", "NUM"})
# Entity types that name something. The others can be verbs or adverbs, for
# example ATTACK (کوژرا, "was killed") or TIME (ئەمڕۆ, "today").
NAMING = frozenset(
    {"PER", "LOC", "GEO", "ORG", "MISC", "COUNTRY", "NATIONALITY", "COMPETITION"}
)


def run_log_probs(root: Path, run: str, task: str, rows, *, device="auto") -> dict:
    """``{record id: log-probabilities (words, labels)}`` of one run, cached."""
    from . import experiment

    directory = experiment.find_run(root, run)
    unique = list({r["id"]: r for r in rows}.values())
    identity = {
        "run": run,
        "model_sha256": json.loads((directory / "run.json").read_text("utf-8"))[
            "model_sha256"
        ],
        "labels": list(HEADS[TASKS[task].head]),
        "text_sha256": text_digest(unique),
        "words": sum(len(r["tokens"]) for r in unique),
    }
    key = hashlib.sha256(encoded(identity)).hexdigest()[:16]
    path = root / CACHE / f"{directory.name}--{task}--{key}.npz"
    if not path.is_file():
        model, config, target = experiment.restore(root, directory, device)
        arrays = word_log_probs(
            model, experiment.tokenizer_for(root), blind(unique), task,
            device=target, max_subwords=config["max_subwords"], batch_size=64,
        )  # fmt: skip
        del model
        values = np.maximum(np.concatenate(arrays), FLOOR).astype(np.float16)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial.npz")
        np.savez(partial, values=values, identity=json.dumps(identity))
        partial.rename(path)
    with np.load(path, allow_pickle=False) as stored:
        values, recorded = stored["values"], json.loads(str(stored["identity"]))
    if recorded != identity or len(values) != identity["words"]:
        raise ValueError(f"{path.name} does not belong to this teacher and text")
    ends = np.cumsum([len(r["tokens"]) for r in unique])[:-1]
    parts = np.split(values.astype(np.float32), ends)
    return {r["id"]: p for r, p in zip(unique, parts, strict=True)}


def ensemble(root: Path, teacher: dict, rows, *, device="auto") -> dict:
    """Log of the members' mean probability, per record."""
    members = [
        run_log_probs(root, run, teacher["task"], rows, device=device)
        for run in teacher["runs"]
    ]
    result = {}
    for name in members[0]:
        mean = np.mean([np.exp(m[name]) for m in members], axis=0)
        result[name] = np.log(np.maximum(mean, np.exp(FLOOR))).astype(np.float32)
    return result


def without_punctuation(
    tokens: list[str], log_probs: np.ndarray, labels: tuple[str, ...]
) -> np.ndarray:
    """A mark is never an entity. Karim's text has no punctuation to learn it from."""
    marks = [i for i, t in enumerate(tokens) if not is_word(t)]
    if marks:
        log_probs = log_probs.copy()
        log_probs[marks] = FLOOR
        log_probs[np.ix_(marks, [labels.index("O")])] = 0.0
    return log_probs


def contradicts(teacher_label: str, human_label: str | None) -> bool:
    """Do a teacher's label and a human label of the other task exclude each other?"""
    if human_label is None:
        return False
    for entity, tag in ((teacher_label, human_label), (human_label, teacher_label)):
        if entity[:2] == "B-" and entity[2:] in NAMING and tag not in NOMINAL:
            return True
    return False


def trust(
    log_probs: np.ndarray, labels: tuple[str, ...], human: list[str | None] | None
) -> np.ndarray:
    best = log_probs.argmax(-1)
    value = np.exp(log_probs[np.arange(len(best)), best])
    value = np.where(value >= MINIMUM, value, 0.0)
    if human is not None:
        for i, (label, given) in enumerate(zip(best, human, strict=True)):
            if contradicts(labels[label], given):
                value[i] = 0.0
    return value.astype(np.float32)


def targets(root: Path, task: str, rows, config: dict, *, device="auto") -> list[dict]:
    """Per-record arrays for ``distillation.training``; empty for plain training.

    ``config["soft"]`` names a teacher for the task's own labels, which is the only
    signal on text without labels. ``config["cross"]`` names one for the head of
    another task on the same sentences.
    """
    result: list[dict] = [{} for _ in rows]
    for kind, (weights, scores) in {
        "soft": ("soft", "teacher"),
        "cross": ("cross", "other"),
    }.items():
        spec = config.get(kind, {}).get(task)
        if spec is None:
            continue
        teacher = config["teachers"][spec["teacher"]]
        labels = HEADS[TASKS[teacher["task"]].head]
        if kind == "soft" and labels != HEADS[TASKS[task].head]:
            raise ValueError(f"{task}: the teacher has other labels")
        found = ensemble(root, teacher, rows, device=device)
        for row, arrays in zip(rows, result, strict=True):
            log_probs = found[row["id"]]
            if TASKS[teacher["task"]].kind == "ner":
                log_probs = without_punctuation(row["tokens"], log_probs, labels)
            weight = np.full(len(log_probs), spec["weight"], np.float32)
            if spec["trust"]:
                human = row["labels"] if kind == "cross" else None
                weight = weight * trust(log_probs, labels, human)
            arrays |= {weights: weight, scores: log_probs}
    return result
