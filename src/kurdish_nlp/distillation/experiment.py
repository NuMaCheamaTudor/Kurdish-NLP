"""Configured student runs and their development scores.

    python -m kurdish_nlp.distillation run [arms] [--config PATH]

A student copies its task list, data, batch plan and budget from an arm of the
completed study (``base``). Only the training targets differ.
"""

from __future__ import annotations

import gc
import json
import shutil
from pathlib import Path

import numpy as np

from kurdish_nlp.corpora.releases import encoded
from kurdish_nlp.multitask import experiment as study
from kurdish_nlp.multitask.tasks import HEADS, TASKS
from kurdish_nlp.ner.dataset import sha256

from . import noise
from .soft_labels import word_distributions
from .teachers import LOCK as TEACHERS
from .teachers import soften

STUDY = Path("configs/multitask/experiments-v1.json")
RUNS = Path("artifacts/distillation/runs")
CODE = ("experiment.py", "losses.py", "noise.py", "soft_labels.py", "training.py")

# The specialist that teaches each training pool. Persian and Turkish sentences
# belong to the training data of the Kurmanji POS teacher and share its labels.
TEACHER_OF = {
    "ckb-ner": "ckb-ner",
    "ckb-pos": "ckb-pos",
    "kmr-ner": "kmr-ner",
    "kmr-pos": "kmr-pos",
    "fa-pos": "kmr-pos",
    "tr-pos": "kmr-pos",
}
# Same language, other task: that specialist never saw these sentences.
CROSS = {
    "ckb-ner": "ckb-pos",
    "ckb-pos": "ckb-ner",
    "kmr-ner": "kmr-pos",
    "kmr-pos": "kmr-ner",
}


def load_config(root: Path, path: Path) -> dict:
    config = json.loads((root / path).read_text("utf-8"))
    known = {
        "temperature", "weight", "confidence", "cross_weight", "noise", "robust",
        "teachers",
    }  # fmt: skip
    for name, arm in config["arms"].items():
        unknown = set(arm.get("distill") or {}) - known
        if unknown:
            raise ValueError(f"Arm {name} has unknown settings: {sorted(unknown)}")
    return config


def resolve(root: Path, config: dict, arm: str, seed: int) -> dict:
    """The base arm's complete configuration plus this arm's own settings."""
    spec = config["arms"][arm]
    base = study.resolve(study.load_config(root, STUDY), spec["base"], seed)
    distill = spec.get("distill")
    if distill is not None:
        distill = {**config["distill_defaults"], **distill}
    return {
        **base,
        "arm": arm,
        "base": spec["base"],
        "corruption": spec.get("corruption"),
        "distill": distill,
    }


def run_directory(root: Path, arm: str, seed: int) -> Path:
    return root / RUNS / f"{arm}-s{seed}"


def teacher_directory(root: Path, name: str) -> Path:
    """A teacher is a run of the completed study or of a controlled experiment."""
    own = root / RUNS / name
    return own if own.is_dir() else root / study.RUNS / name


def teachers(root: Path, distill: dict) -> dict[str, dict]:
    """Frozen teachers, checked against the lock, with declared replacements."""
    frozen = json.loads((root / TEACHERS).read_text("utf-8"))["teachers"]
    result = {}
    for task, entry in frozen.items():
        directory = teacher_directory(root, entry["run"])
        run = json.loads((directory / "run.json").read_text("utf-8"))
        if run["model_sha256"] != entry["model_sha256"]:
            raise ValueError(f"{task}: the teacher differs from its lock")
        if tuple(entry["labels"]) != HEADS[TASKS[task].head]:
            raise ValueError(f"{task}: teacher and student label sets differ")
        result[task] = {"directory": directory, "temperature": entry["temperature"]}
    for name, entry in distill["teachers"].items():
        result[name] = {
            "directory": teacher_directory(root, entry["run"]),
            "temperature": entry.get("temperature", 1.0),
            "head": entry.get("head", name),
        }
    return result


def targets(root: Path, task: str, rows: list[dict], distill: dict, device) -> list:
    """Per-record arrays for the student loss; see ``training.ARRAYS``."""
    if TASKS[task].kind == "lid":
        return [{} for _ in rows]
    available = teachers(root, distill)

    def ask(name: str, reading: str = "original") -> dict[str, np.ndarray]:
        teacher = available[name]
        return word_distributions(
            root, teacher["directory"], teacher.get("head", name), rows,
            reading=reading, device=device,
        )  # fmt: skip

    name, weight = TEACHER_OF[task], distill["weight"]
    result: list[dict[str, np.ndarray]] = [{} for _ in rows]
    if weight:
        own = ask(name)
        for row, arrays in zip(rows, result, strict=True):
            log_probs = own[row["id"]]
            soft = np.full(len(log_probs), weight, np.float32)
            if distill["confidence"]:
                calibrated = soften(log_probs, available[name]["temperature"])
                soft = soft * np.exp(calibrated.max(-1))
            arrays |= {"teacher": log_probs, "soft": soft, "gold": 1 - soft}
    if distill["noise"] and task == distill["noise"]["task"]:
        spec = distill["noise"]
        head = HEADS[
            TASKS[available[spec["referee"]].get("head", spec["referee"])].head
        ]
        readings = [ask(spec["referee"], reading) for reading in spec["readings"]]
        views = [
            np.mean([noise.grouped(r[row["id"]], head) for r in readings], axis=0)
            for row in rows
        ]
        tags = HEADS[TASKS[spec["pos_teacher"]].head]
        nominal = [tags.index(tag) for tag in spec["nominal_tags"]]
        pos = ask(spec["pos_teacher"])
        trust = noise.trust(
            rows,
            HEADS[TASKS[task].head],
            np.concatenate(views),
            np.concatenate([np.exp(pos[r["id"]][:, nominal]).sum(-1) for r in rows]),
        )
        ends = np.cumsum([len(r["tokens"]) for r in rows])[:-1]
        for arrays, view, r in zip(result, views, np.split(trust, ends), strict=True):
            arrays["gold"] = arrays.get("gold", 1) * r
            if weight:
                arrays["soft"] = arrays["soft"] * r
            if spec["referee_weight"]:
                arrays["referee"] = spec["referee_weight"] * (1 - r)
                arrays["groups"] = view
    if distill["cross_weight"] and task in CROSS:
        other = ask(CROSS[task])
        for row, arrays in zip(rows, result, strict=True):
            arrays["other"] = other[row["id"]]
            arrays["cross"] = np.full(
                len(row["tokens"]), distill["cross_weight"], np.float32
            )
    return result


def code_identity() -> dict:
    here = Path(__file__).parent
    own = {f"distillation/{name}": sha256(here / name) for name in CODE}
    return study.code_identity() | own


def loss_settings(distill: dict | None) -> dict:
    import torch

    if distill is None:
        return {}
    settings = {
        "temperature": distill["temperature"],
        "robust": distill["robust"],
        "cross": CROSS,
    }
    if distill["noise"]:
        labels = HEADS[TASKS[distill["noise"]["task"]].head]
        settings["groups"] = torch.tensor(noise.membership(labels))
    return settings


def run(root: Path, config_path: Path, arm: str, seed: int, *, device="auto") -> dict:
    from safetensors.torch import save_file

    from kurdish_nlp.multitask.encoding import encode
    from kurdish_nlp.multitask.training import pick_device

    from .training import attach, train

    config = resolve(root, load_config(root, config_path), arm, seed)
    directory = run_directory(root, arm, seed)
    if (directory / "run.json").is_file():
        raise FileExistsError(f"{directory.name} is already complete")
    directory.mkdir(parents=True, exist_ok=True)
    target, distill = pick_device(device), config["distill"]
    rows = study.training_rows(root, config["train"])
    if config["corruption"]:
        ((task, pool),) = rows.items()
        rows[task], report = noise.corrupt(pool, config["corruption"])
        (directory / "corruption.json").write_bytes(encoded(report))
    identity = {
        "config": config,
        "code": code_identity(),
        "records": {t: len(r) for t, r in rows.items()},
        "teachers": {
            t: json.loads((e["directory"] / "run.json").read_text("utf-8"))[
                "model_sha256"
            ]
            for t, e in teachers(root, distill).items()
        }
        if distill
        else {},
        "device": target.type,
    }
    tokenizer = study.tokenizer_for(root)
    datasets = {
        t: encode(tokenizer, r, t, config["max_subwords"]) for t, r in rows.items()
    }
    if distill:
        for task, pool in rows.items():
            attach(datasets[task], targets(root, task, pool, distill, device))
    model = study.build_model(root, config)
    summary = train(
        model, tokenizer, datasets, config, loss_settings(distill), directory,
        device=target, identity=identity,
    )  # fmt: skip
    weights = directory / "model.safetensors"
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
        weights,
    )
    result = {
        "identity": identity,
        "training": summary,
        "model_sha256": sha256(weights),
        "model_bytes": weights.stat().st_size,
        "development": study.evaluate(
            root, model, tokenizer, config, "dev", target, directory
        ),
    }
    (directory / "run.json").write_bytes(encoded(result))
    shutil.rmtree(directory / "state", ignore_errors=True)  # Now redundant.
    del model
    gc.collect()
    return result
