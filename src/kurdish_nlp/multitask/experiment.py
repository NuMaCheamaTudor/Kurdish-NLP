"""Configured runs, development evaluation and a one-way gate to the test sets."""

from __future__ import annotations

import gc
import json
import shutil
from pathlib import Path

import numpy as np

from kurdish_nlp.corpora.releases import encoded
from kurdish_nlp.ner.dataset import sha256

from .tasks import HEADS, TASKS, records

CODE = ("encoding.py", "model.py", "tasks.py", "training.py")
RUNS = Path("artifacts/multitask/runs")
LOCK = Path("configs/multitask/selection-v1.lock.json")


def load_config(root: Path, path: Path) -> dict:
    config = json.loads((root / path).read_text("utf-8"))
    for name, arm in config["arms"].items():
        unknown = set(arm["train"]) - set(TASKS)
        if unknown or set(arm.get("evaluate", ())) - set(TASKS):
            raise ValueError(f"Arm {name} names unknown tasks: {sorted(unknown)}")
    return config


def resolve(config: dict, arm: str, seed: int) -> dict:
    spec = config["arms"][arm]
    settings = {**config["defaults"], **spec.get("settings", {}), "seed": seed}
    return {
        "arm": arm,
        "encoder": spec.get("encoder", "base"),
        "train": spec["train"],
        "evaluate": spec.get("evaluate", sorted(spec["train"])),
        **settings,
    }


def run_directory(root: Path, arm: str, seed: int) -> Path:
    return root / RUNS / f"{arm}-s{seed}"


def base_encoder(root: Path) -> Path:
    from kurdish_nlp.ner.training import validate_encoder

    path = Path((root / "data/ner/cache/encoder-path.txt").read_text().strip())
    validate_encoder(path)
    return path


def ner_v2_encoder_state(root: Path) -> dict:
    """Fine-tuned XLM-R weights inside the validated Sorani NER v2 release."""
    from kurdish_nlp.ner.deployment import load_pipeline

    nlp = load_pipeline(root / "models/ner/sorani-ner-v2")
    network = nlp.get_pipe("transformer").model.transformer
    state = {
        k: v.detach().cpu().clone()
        for k, v in network.state_dict().items()
        if not k.startswith("pooler.")
    }
    del nlp, network
    gc.collect()
    return state


def training_rows(root: Path, spec: dict) -> dict[str, list[dict]]:
    """Load each task's pool. ``repeat`` oversamples a very small pool."""
    rows = {}
    for task, options in spec.items():
        pool = records(
            root,
            task,
            "train",
            limit=options.get("limit"),
            latin=options.get("latin", False),
        )
        if options.get("add_ud_train"):
            # Declared refit: the 20 official UD *train* sentences, never test.
            pool = pool + [
                r
                for r in records(root, task, "dev")
                if r["id"].startswith("ud-kmr-train-")
            ]
        rows[task] = pool * options.get("repeat", 1)
    return rows


def code_identity() -> dict:
    here = Path(__file__).parent
    names = {name: sha256(here / name) for name in CODE}
    names["translit.py"] = sha256(here.parent / "corpora/translit.py")
    return names


def build_model(root: Path, config: dict):
    import torch

    from .model import MultitaskModel, load_encoder

    torch.manual_seed(config["seed"])  # Head initialization.
    state = ner_v2_encoder_state(root) if config["encoder"] == "ner-v2" else None
    torch.manual_seed(config["seed"])
    encoder = load_encoder(base_encoder(root), state)
    if config.get("gradient_checkpointing"):
        encoder.gradient_checkpointing_enable({"use_reentrant": False})
    return MultitaskModel(
        encoder,
        list(config["train"]),
        dropout=config["dropout"],
        freeze_embeddings=config["freeze_embeddings"],
    )


def tokenizer_for(root: Path):
    from transformers import AutoTokenizer
    from transformers.utils import logging

    logging.set_verbosity_error()
    return AutoTokenizer.from_pretrained(
        base_encoder(root), local_files_only=True, use_fast=True
    )


def run(root: Path, config_path: Path, arm: str, seed: int, *, device="auto") -> dict:
    from safetensors.torch import save_file

    from .encoding import encode
    from .training import pick_device, train

    config = resolve(load_config(root, config_path), arm, seed)
    directory = run_directory(root, arm, seed)
    if (directory / "run.json").is_file():
        raise FileExistsError(f"{directory.name} is already complete")
    directory.mkdir(parents=True, exist_ok=True)
    target = pick_device(device)
    rows = training_rows(root, config["train"])
    identity = {
        "config": config,
        "code": code_identity(),
        "records": {t: len(r) for t, r in rows.items()},
        "device": target.type,
    }
    tokenizer = tokenizer_for(root)
    datasets = {
        t: encode(tokenizer, r, t, config["max_subwords"]) for t, r in rows.items()
    }
    model = build_model(root, config)
    summary = train(
        model, tokenizer, datasets, config, directory, device=target, identity=identity
    )
    weights = directory / "model.safetensors"
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
        weights,
    )
    development = evaluate(root, model, tokenizer, config, "dev", target, directory)
    result = {
        "identity": identity,
        "training": summary,
        "model_sha256": sha256(weights),
        "model_bytes": weights.stat().st_size,
        "development": development,
    }
    (directory / "run.json").write_bytes(encoded(result))
    # The finished weights are published above; the resumable state is redundant.
    shutil.rmtree(directory / "state", ignore_errors=True)
    del model
    gc.collect()
    return result


def seen_vocabulary(root: Path, config: dict, task: str) -> set | None:
    """Training vocabulary of the evaluated task itself, before any romanization."""
    from .evaluation import entity_vocabulary, vocabulary

    options = config["train"].get(task)
    if options is None or TASKS[task].kind == "lid":
        return None
    rows = training_rows(root, {task: {**options, "latin": False}})[task]
    return entity_vocabulary(rows) if TASKS[task].kind == "ner" else vocabulary(rows)


def evaluate(root, model, tokenizer, config, split, device, directory) -> dict:
    from .evaluation import predict, report

    results = {}
    for task in config["evaluate"]:
        rows = records(root, task, split)
        predictions = predict(
            model,
            tokenizer,
            rows,
            task,
            device=device,
            max_subwords=config["max_subwords"],
        )
        results[task] = report(
            task, rows, predictions, seen=seen_vocabulary(root, config, task)
        )
        if task == "kmr-pos":
            # Two very different varieties; never hide one behind the other.
            for prefix, name in (("ud-kmr-", "ud"), ("bezeyni-", "bezeyni")):
                part = [i for i, r in enumerate(rows) if r["id"].startswith(prefix)]
                results[f"kmr-pos@{name}"] = report(
                    task, [rows[i] for i in part], [predictions[i] for i in part]
                )
        with (directory / f"predictions-{split}-{task}.jsonl").open("w") as stream:
            for row, prediction in zip(rows, predictions):
                stream.write(json.dumps({"id": row["id"], **prediction}) + "\n")
    return results


def load_run(root: Path, arm: str, seed: int, device: str = "auto"):
    """Restore a finished run after checking its weights against run.json."""
    return restore(root, run_directory(root, arm, seed), device)


def restore(root: Path, directory: Path, device: str = "auto"):
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel

    from .model import MultitaskModel
    from .training import pick_device

    result = json.loads((directory / "run.json").read_text("utf-8"))
    if sha256(directory / "model.safetensors") != result["model_sha256"]:
        raise ValueError(f"{directory.name}: weights changed since training")
    config = result["identity"]["config"]
    encoder = AutoModel.from_config(
        AutoConfig.from_pretrained(base_encoder(root), local_files_only=True),
        add_pooling_layer=False,
    )
    model = MultitaskModel(encoder, list(config["train"]), dropout=config["dropout"])
    model.load_state_dict(load_file(directory / "model.safetensors"), strict=True)
    target = pick_device(device)
    return model.to(target).eval(), config, target, directory


def lock(root: Path, config_path: Path, runs: list[tuple[str, int]]) -> dict:
    """Freeze which trained models may see the test sets. Written once."""
    path = root / LOCK
    if path.exists():
        raise FileExistsError("The selection lock already exists")
    entries = {}
    for arm, seed in runs:
        result = json.loads(
            (run_directory(root, arm, seed) / "run.json").read_text("utf-8")
        )
        entries[f"{arm}-s{seed}"] = {
            "arm": arm,
            "seed": seed,
            "model_sha256": result["model_sha256"],
            "development": {
                t: round(r["headline"], 6) for t, r in result["development"].items()
            },
        }
    value = {
        "format": 1,
        "config_sha256": sha256(root / config_path),
        "protocol_sha256": sha256(root / "docs/research/evaluation-protocol.md"),
        "runs": entries,
        "test_evaluated_before_lock": False,
    }
    path.write_bytes(encoded(value))
    return value


def test(root: Path, arm: str, seed: int, *, device="auto") -> dict:
    """One evaluation per locked run. An existing result is never replaced."""
    frozen = json.loads((root / LOCK).read_text("utf-8"))
    entry = frozen["runs"].get(f"{arm}-s{seed}")
    if entry is None:
        raise ValueError("This run is not in the selection lock; test access refused")
    directory = run_directory(root, arm, seed)
    output = directory / "test.json"
    if output.exists():
        raise FileExistsError("The test result of this run already exists")
    model, config, target, directory = load_run(root, arm, seed, device)
    result = json.loads((directory / "run.json").read_text("utf-8"))
    if result["model_sha256"] != entry["model_sha256"]:
        raise ValueError("Weights differ from the selection lock")
    value = evaluate(
        root, model, tokenizer_for(root), config, "test", target, directory
    )
    output.write_bytes(encoded(value))
    return value


def counts_for(root: Path, arm: str, seed: int, task: str, split: str) -> np.ndarray:
    """Per-sentence statistics recomputed from saved predictions."""
    from .evaluation import sentence_counts

    path = run_directory(root, arm, seed) / f"predictions-{split}-{task}.jsonl"
    predictions = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    rows = records(root, task, split)
    if [r["id"] for r in rows] != [p["id"] for p in predictions]:
        raise ValueError("Saved predictions do not match the frozen partition")
    return sentence_counts(TASKS[task].kind, rows, predictions)


__all__ = ["HEADS", "lock", "run", "test"]
