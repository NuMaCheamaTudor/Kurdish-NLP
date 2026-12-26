"""Select, calibrate and freeze one specialist teacher per task.

    python -m kurdish_nlp.distillation.teachers compare   # development data only
    python -m kurdish_nlp.distillation.teachers freeze    # writes the teacher lock

Teachers are finished runs of the completed study. They are read, never changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from kurdish_nlp.corpora.releases import encoded
from kurdish_nlp.multitask import experiment
from kurdish_nlp.multitask.evaluation import (
    decode_bio,
    headline,
    paired_difference,
    sentence_counts,
    word_log_probs,
)
from kurdish_nlp.multitask.tasks import HEADS, TASKS
from kurdish_nlp.ner.dataset import sha256

CONFIG = Path("configs/distillation/teachers-v1.json")
LOCK = Path("configs/distillation/teachers-v1.lock.json")
REPORT = Path("docs/research/results/distillation/teacher-candidates.json")
TEMPERATURES = np.round(np.arange(0.5, 5.01, 0.05), 2)
BINS = 15


def split_run(name: str) -> tuple[str, int]:
    arm, _, seed = name.rpartition("-s")
    return arm, int(seed)


def soften(log_probs: np.ndarray, temperature: float) -> np.ndarray:
    """Log-probabilities at a temperature. Any constant shift of logits is harmless."""
    scaled = log_probs / temperature
    top = scaled.max(-1, keepdims=True)
    return scaled - top - np.log(np.exp(scaled - top).sum(-1, keepdims=True))


def gold_index(rows: list[dict], task: str) -> np.ndarray:
    index = {label: i for i, label in enumerate(HEADS[TASKS[task].head])}
    return np.array([-1 if x is None else index[x] for r in rows for x in r["labels"]])


def reliability(log_probs: np.ndarray, gold: np.ndarray) -> dict:
    """Loss, expected calibration error and sharpness over labelled words."""
    kept = gold >= 0
    log_probs, gold = log_probs[kept], gold[kept]
    confidence = np.exp(log_probs.max(-1))
    right = log_probs.argmax(-1) == gold
    place = np.minimum((confidence * BINS).astype(int), BINS - 1)
    gaps = [
        abs(right[place == b].mean() - confidence[place == b].mean())
        * (place == b).sum()
        for b in range(BINS)
        if (place == b).any()
    ]
    probabilities = np.exp(log_probs)
    return {
        "words": len(gold),
        "accuracy": float(right.mean()),
        "mean_confidence": float(confidence.mean()),
        "calibration_error": float(sum(gaps) / len(gold)),
        "loss": float(-log_probs[np.arange(len(gold)), gold].mean()),
        "entropy": float(-(probabilities * log_probs).sum(-1).mean()),
        "words_below_90_percent": float((confidence < 0.9).mean()),
    }


def fit_temperature(log_probs: np.ndarray, gold: np.ndarray) -> float:
    """The single temperature with the lowest development loss (Guo et al., 2017)."""
    kept = gold >= 0
    log_probs, gold = log_probs[kept], gold[kept]
    rows = np.arange(len(gold))
    losses = [-soften(log_probs, t)[rows, gold].mean() for t in TEMPERATURES]
    return float(TEMPERATURES[int(np.argmin(losses))])


def label_predictions(task: str, arrays: list[np.ndarray]) -> list[dict]:
    labels = HEADS[TASKS[task].head]
    return [
        {
            "labels": decode_bio(a, labels)
            if TASKS[task].kind == "ner"
            else [labels[i] for i in a.argmax(-1)]
        }
        for a in arrays
    ]


def compare(root: Path, device: str = "auto") -> dict:
    """Development scores and calibration, plus sharpness on the training records."""
    config = json.loads((root / CONFIG).read_text("utf-8"))
    tokenizer = experiment.tokenizer_for(root)
    pools = experiment.load_config(root, Path("configs/multitask/experiments-v1.json"))
    training = pools["arms"]["joint"]["train"]
    result = {}
    for task, names in config["candidates"].items():
        kind = TASKS[task].kind
        dev = experiment.records(root, task, "dev")
        train = experiment.records(
            root, task, "train", limit=training[task].get("limit")
        )
        gold = {
            "development": gold_index(dev, task),
            "training": gold_index(train, task),
        }
        counts, entries = {}, {}
        for name in names:
            arm, seed = split_run(name)
            model, settings, target, directory = experiment.load_run(
                root, arm, seed, device
            )
            run = json.loads((directory / "run.json").read_text("utf-8"))
            options = {"device": target, "max_subwords": settings["max_subwords"]}
            arrays = {
                "development": word_log_probs(model, tokenizer, dev, task, **options),
                "training": word_log_probs(model, tokenizer, train, task, **options),
            }
            del model
            counts[name] = sentence_counts(
                kind, dev, label_predictions(task, arrays["development"])
            )
            flat = {k: np.concatenate(v).astype(np.float64) for k, v in arrays.items()}
            temperature = fit_temperature(flat["development"], gold["development"])
            entries[name] = {
                "model_sha256": run["model_sha256"],
                "headline": float(headline(kind, counts[name].sum(0))),
                "temperature": temperature,
                "development": reliability(flat["development"], gold["development"]),
                "development_calibrated": reliability(
                    soften(flat["development"], temperature), gold["development"]
                ),
                "training": reliability(flat["training"], gold["training"]),
            }
            shown = {k: round(entries[name][k], 4) for k in ("headline", "temperature")}
            print(task, name, json.dumps(shown), flush=True)
        best = max(names, key=lambda n: entries[n]["headline"])
        for name in names:
            entries[name]["difference_to_best"] = (
                None
                if name == best
                else paired_difference(kind, [counts[name]], [counts[best]])
            )
        tied = [
            n
            for n in names
            if n == best or entries[n]["difference_to_best"]["high"] >= 0
        ]
        chosen = min(tied, key=lambda n: entries[n]["development_calibrated"]["loss"])
        result[task] = {
            "candidates": entries,
            "best": best,
            "tied": tied,
            "chosen": chosen,
        }
    output = root / REPORT
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(encoded(result))
    return result


def freeze(root: Path) -> dict:
    """Pin the chosen teachers by weight hash. Written once."""
    if (root / LOCK).exists():
        raise FileExistsError("The teacher lock already exists")
    report = json.loads((root / REPORT).read_text("utf-8"))
    encoder = experiment.base_encoder(root)
    teachers = {}
    for task, value in report.items():
        name = value["chosen"]
        entry = value["candidates"][name]
        directory = root / experiment.RUNS / name
        if sha256(directory / "model.safetensors") != entry["model_sha256"]:
            raise ValueError(f"{name}: weights differ from the comparison")
        run = json.loads((directory / "run.json").read_text("utf-8"))
        labels = HEADS[TASKS[task].head]
        teachers[task] = {
            "run": name,
            "model_sha256": entry["model_sha256"],
            "head": TASKS[task].head,
            "labels": list(labels),
            "labels_sha256": hashlib.sha256("\n".join(labels).encode()).hexdigest(),
            "temperature": entry["temperature"],
            "development_headline": round(entry["headline"], 6),
            "training_pools": run["identity"]["config"]["train"],
            "passes": run["identity"]["config"]["epochs"],
            "max_subwords": run["identity"]["config"]["max_subwords"],
        }
    value = {
        "format": 1,
        "config_sha256": sha256(root / CONFIG),
        "tokenizer_sha256": sha256(encoder / "tokenizer.json"),
        "encoder_config_sha256": sha256(encoder / "config.json"),
        "teachers": teachers,
    }
    (root / LOCK).write_bytes(encoded(value))
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("compare", "freeze"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if args.command == "freeze":
        print(json.dumps(freeze(args.root), indent=1, ensure_ascii=False))
        return
    for task, value in compare(args.root, args.device).items():
        print(task, "chosen:", value["chosen"], "tied:", value["tied"])


if __name__ == "__main__":
    main()
