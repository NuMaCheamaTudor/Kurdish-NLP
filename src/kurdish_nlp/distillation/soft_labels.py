"""Teacher distributions for whole words, computed once and cached.

Teacher and student may split a text into different windows, so nothing is matched
by subword position. A distribution belongs to one word of one record, and the
cache is refused if the teacher, the label set or a single token has changed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from kurdish_nlp.corpora.releases import encoded
from kurdish_nlp.corpora.translit import romanize
from kurdish_nlp.multitask import experiment
from kurdish_nlp.multitask.evaluation import word_log_probs
from kurdish_nlp.multitask.tasks import HEADS, TASKS

CACHE = Path("artifacts/distillation/soft-labels")
FLOOR = -30.0  # e^-30 is zero for every purpose here; keeps float16 finite.


# How a text is shown to the teacher. The Kurmanji teachers know Latin script, and
# names there begin with a capital, which Sorani script cannot mark.
READINGS = {"original": str, "latin-capitals": lambda t: romanize(t).capitalize()}


def text_digest(rows: list[dict]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(json.dumps([row["id"], row["tokens"]]).encode())
    return digest.hexdigest()


def blind(rows: list[dict]) -> list[dict]:
    """Without gold labels: a teacher must not depend on them."""
    return [{**r, "labels": [None] * len(r["tokens"])} for r in rows]


def word_distributions(
    root: Path,
    directory: Path,
    task: str,
    rows: list[dict],
    *,
    reading: str = "original",
    device: str = "auto",
) -> dict[str, np.ndarray]:
    """``{record id: log-probabilities (words, labels)}`` of one finished run.

    ``task`` names the teacher's head. The rows may come from any corpus.
    """
    change = READINGS[reading]
    unique = [
        {"id": r["id"], "tokens": [change(t) for t in r["tokens"]]}
        for r in {r["id"]: r for r in rows}.values()
    ]
    run = json.loads((directory / "run.json").read_text("utf-8"))
    labels = HEADS[TASKS[task].head]
    identity = {
        "teacher": directory.name,
        "model_sha256": run["model_sha256"],
        "labels": list(labels),
        "text_sha256": text_digest(unique),
        "words": sum(len(r["tokens"]) for r in unique),
    }
    key = hashlib.sha256(encoded(identity)).hexdigest()[:16]
    path = root / CACHE / f"{directory.name}--{task}--{key}.npz"
    if not path.is_file():
        model, config, target, _ = experiment.restore(root, directory, device)
        arrays = word_log_probs(
            model,
            experiment.tokenizer_for(root),
            blind(unique),
            task,
            device=target,
            max_subwords=config["max_subwords"],
            batch_size=64,
        )
        del model
        values = np.maximum(np.concatenate(arrays), FLOOR).astype(np.float16)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial.npz")
        np.savez(partial, values=values, identity=json.dumps(identity))
        partial.rename(path)
    with np.load(path, allow_pickle=False) as stored:
        values, recorded = stored["values"], json.loads(str(stored["identity"]))
    if recorded != identity or values.shape != (identity["words"], len(labels)):
        raise ValueError(f"{path.name} does not belong to this teacher and text")
    if not np.isfinite(values).all():
        raise ValueError(f"{path.name} contains invalid values")
    ends = np.cumsum([len(r["tokens"]) for r in unique])
    parts = np.split(values.astype(np.float32), ends[:-1])
    return {r["id"]: part for r, part in zip(unique, parts, strict=True)}
