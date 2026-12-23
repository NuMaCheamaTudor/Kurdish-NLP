"""Draft, fail-closed T4 runner. Current corpus/config are explicitly NO-GO.

No training occurs on import, preparation or plan. Full-state resume is supported
only for this runner's own verified Trainer checkpoints on an identical runtime.
Its GPU behavior remains to be validated in a later authorized Colab experiment.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import re
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

from kurdish_nlp.ner.colab_artifacts import atomic_json
from kurdish_nlp.ner.dataset import sha256

from .conllu import UPOS, words
from .dataset import load_partition, tree_hashes, verify, write_json
from .evaluation import metrics


def training_gate(snapshot: Path, config: dict) -> dict:
    manifest = verify(snapshot)
    if manifest["readiness"]["decision"] != "REVIEW_REQUIRED":
        raise ValueError(
            "NO-GO: insufficient independent train/dev data; no training or GPU work started"
        )
    if config.get("approved_for_training") is not True:
        raise ValueError("NO-GO: the draft experiment has not passed scientific review")
    if manifest["content_sha256"] != config["dataset_content_sha256"]:
        raise ValueError("NO-GO: dataset identity differs from the reviewed experiment")
    if config["model_mode"] not in {"frozen", "partial", "full"}:
        raise ValueError("Unsupported encoder adaptation mode")
    if config["model_mode"] == "full":
        stats = manifest["splits"]["train"]
        floors = manifest["policy"]["full_finetuning_floor"]
        if (
            stats["sentences"] < floors["min_train_sentences"]
            or stats["syntactic_words"] < floors["min_train_words"]
        ):
            raise ValueError(
                "NO-GO: full fine-tuning is not justified by the training volume"
            )
    arguments = config["training_arguments"]
    if (
        arguments["save_steps"] != arguments["eval_steps"]
        or arguments["save_only_model"]
        or arguments["ignore_data_skip"]
        or arguments["load_best_model_at_end"]
        or arguments.get("metric_for_best_model") is not None
        or arguments.get("save_total_limit") is not None
    ):
        raise ValueError(
            "Checkpoint/evaluation settings violate the full-state selection policy"
        )
    if set(UPOS) != set(manifest["labels"]):
        raise ValueError("Use the fixed UD v2 inventory")
    return manifest


def disk_space(local: Path, backup: Path, required: int) -> dict:
    result = {}
    for name, path in (("local", local), ("backup", backup)):
        parent = path
        while not parent.exists():
            parent = parent.parent
        free = shutil.disk_usage(parent).free
        if free < required:
            raise OSError(
                f"Insufficient {name} checkpoint space; previous complete generations remain intact"
            )
        result[name + "_free_bytes"] = free
    return result


def environment() -> dict:
    # Shares the existing pinned T4/Python/CuPy checks, never its NER trainer.
    from kurdish_nlp.ner.colab import gpu_environment

    if importlib.metadata.version("accelerate") != "1.4.0":
        raise ValueError("POS T4 runner requires accelerate==1.4.0")
    result = gpu_environment()
    result["python_patch"] = list(sys.version_info[:3])
    result["packages"] = {
        n: importlib.metadata.version(n)
        for n in (
            "torch",
            "transformers",
            "accelerate",
            "numpy",
            "tokenizers",
            "safetensors",
        )
    }
    return result


def checkpoint_state(path: Path, *, fp16: bool) -> dict:
    required = {
        "config.json",
        "model.safetensors",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "trainer_state.json",
        "training_args.bin",
        "tokenizer.json",
        "tokenizer_config.json",
    }
    if fp16:
        required.add("scaler.pt")
    if not all((path / name).is_file() for name in required):
        raise ValueError(
            "Checkpoint is incomplete/weights-only; true resume is unavailable"
        )
    state = json.loads((path / "trainer_state.json").read_text())
    if not isinstance(state["global_step"], int) or state["global_step"] <= 0:
        raise ValueError("Checkpoint is not at a completed optimizer-update boundary")
    if state.get("best_model_checkpoint") is not None:
        raise ValueError(
            "Unsupported external best-model pointer; this runner selects sealed dev checkpoints"
        )
    return state


def publish_checkpoint(
    source: Path, backup: Path, identity: dict, *, fp16: bool
) -> Path:
    if source.resolve().is_relative_to(
        backup.resolve()
    ) or backup.resolve().is_relative_to(source.resolve()):
        raise ValueError("Checkpoint source and backup directories must not overlap")
    state = checkpoint_state(source, fp16=fp16)
    source_hashes = tree_hashes(source)
    amount = sum(p.stat().st_size for p in source.rglob("*") if p.is_file())
    disk_space(source, backup, max(2 * amount, 1024**3))
    backup.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".pos-checkpoint-", dir=backup
    ) as temporary:
        stage = Path(temporary) / "generation"
        shutil.copytree(source, stage / "checkpoint")
        if tree_hashes(stage / "checkpoint") != source_hashes:
            raise ValueError("Checkpoint copy did not preserve complete state")
        evaluations = [
            entry
            for entry in state.get("log_history", [])
            if entry.get("step") == state["global_step"] and "eval_macro_f1" in entry
        ]
        score = evaluations[-1]["eval_macro_f1"] if evaluations else None
        if score is not None and (not math.isfinite(score) or not 0 <= score <= 1):
            raise ValueError("Invalid development F1 fraction")
        marker = {
            "format": 1,
            "identity": identity,
            "step": state["global_step"],
            "fp16": fp16,
            "dev_macro_f1": score,
            "files": tree_hashes(stage),
        }
        write_json(stage / "COMPLETE.json", marker)
        validate_checkpoint(stage, identity)
        published = backup / f"step-{state['global_step']:08d}-{uuid.uuid4().hex[:12]}"
        os.rename(stage, published)
    atomic_json(
        backup / "latest.json",
        {
            "generation": published.name,
            "complete_sha256": sha256(published / "COMPLETE.json"),
        },
    )
    return published


def validate_checkpoint(generation: Path, identity: dict) -> dict:
    marker = json.loads((generation / "COMPLETE.json").read_text())
    if marker["format"] != 1 or marker["identity"] != identity:
        raise ValueError("Checkpoint data/config/run/runtime identity differs")
    actual = tree_hashes(generation)
    actual.pop("COMPLETE.json")
    if actual != marker["files"]:
        raise ValueError("Checkpoint integrity mismatch")
    state = checkpoint_state(generation / "checkpoint", fp16=marker["fp16"])
    if state["global_step"] != marker["step"]:
        raise ValueError("Checkpoint cursor differs from its complete marker")
    return marker


def select_development_checkpoint(backup: Path, identity: dict) -> dict:
    candidates = []
    for path in sorted(backup.glob("step-*")):
        marker = validate_checkpoint(path, identity)
        if marker["dev_macro_f1"] is not None:
            candidates.append((marker["dev_macro_f1"], -marker["step"], path))
    if not candidates:
        raise ValueError("No complete development-evaluated checkpoint")
    score, negative_step, path = max(candidates)
    return {
        "generation": path.name,
        "complete_sha256": sha256(path / "COMPLETE.json"),
        "dev_macro_f1": score,
        "step": -negative_step,
        "test_predictions_made": False,
    }


def encode_records(tokenizer, records: list[dict], maximum: int) -> list[dict]:
    rows = []
    for record in records:
        source = words(record)
        item = tokenizer(
            [r[1] for r in source], is_split_into_words=True, truncation=False
        )
        ids = item.word_ids()
        observed = [i for i in ids if i is not None]
        if (
            len(item["input_ids"]) > maximum
            or set(observed) != set(range(len(source)))
            or observed != sorted(observed)
        ):
            raise ValueError(
                "Subword limit/alignment failure; never truncate or drop labeled words"
            )
        previous, labels = None, []
        for word_id in ids:
            labels.append(
                UPOS.index(source[word_id][3])
                if word_id is not None and word_id != previous
                else -100
            )
            previous = word_id
        rows.append({**item, "labels": labels})
    return rows


def run(args) -> None:
    config = json.loads(args.config.read_text())
    manifest = training_gate(
        args.snapshot, config
    )  # Always before CUDA/model/output access.
    if not re.fullmatch(r"kurmanji-pos-v2-[A-Za-z0-9_-]+", args.run.name):
        raise ValueError("Use a new descriptive kurmanji-pos-v2- run id")
    if args.run.exists():
        raise FileExistsError(
            "Local run outputs are immutable; resume into a fresh recovery parent with the same run id"
        )
    for protected in (args.snapshot, args.encoder, args.backup):
        if args.run.resolve().is_relative_to(
            protected.resolve()
        ) or protected.resolve().is_relative_to(args.run.resolve()):
            raise ValueError("Run output overlaps protected data, encoder or backup")
    for protected in (args.snapshot, args.encoder):
        if args.backup.resolve().is_relative_to(
            protected.resolve()
        ) or protected.resolve().is_relative_to(args.backup.resolve()):
            raise ValueError("Backup overlaps protected data/encoder")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    env = environment()
    from kurdish_nlp.ner.training import validate_encoder

    encoder = validate_encoder(args.encoder)
    space = disk_space(args.run, args.backup, config["min_free_disk_gib"] * 1024**3)
    if args.command == "preflight":
        print(
            json.dumps(
                {
                    "environment": env,
                    "disk": space,
                    "encoder": encoder,
                    "training_started": False,
                },
                indent=2,
            )
        )
        return
    import torch
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        DataCollatorForTokenClassification,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    if torch.cuda.device_count() != 1:
        raise ValueError("Only one CUDA device is supported in the POS T4 runner")

    identity = {
        "run_id": args.run.name,
        "dataset_content_sha256": manifest["content_sha256"],
        "config_sha256": sha256(args.config),
        "encoder": encoder,
        "environment": env,
        "world_size": 1,
        "code": {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")},
    }
    # Resource counters vary at restart; exclude them from compatibility identity.
    identity["environment"] = {
        k: env[k] for k in ("python_patch", "packages", "gpu", "cuda", "torch")
    }
    identity["environment"]["driver"] = env["nvidia_smi"].split(",")[1].strip()
    identity["environment"]["cublas_workspace"] = os.environ["CUBLAS_WORKSPACE_CONFIG"]
    if args.checkpoint is not None:
        validate_checkpoint(args.checkpoint, identity)
    elif args.command == "resume":
        raise ValueError("True resume requires a verified full-state generation")
    set_seed(config["seed"])
    tokenizer = AutoTokenizer.from_pretrained(
        args.encoder, use_fast=True, local_files_only=True
    )
    train_rows = encode_records(
        tokenizer, load_partition(args.snapshot, "train"), config["max_subwords"]
    )
    dev_rows = encode_records(
        tokenizer, load_partition(args.snapshot, "dev"), config["max_subwords"]
    )
    model = AutoModelForTokenClassification.from_pretrained(
        args.encoder,
        local_files_only=True,
        num_labels=len(UPOS),
        id2label=dict(enumerate(UPOS)),
        label2id={label: i for i, label in enumerate(UPOS)},
    )
    mode = config["model_mode"]
    if mode in {"frozen", "partial"}:
        model.base_model.requires_grad_(False)
    if mode == "partial":
        count = config["partial_last_layers"]
        if not 1 <= count <= len(model.base_model.encoder.layer):
            raise ValueError("Invalid number of unfrozen encoder layers")
        for layer in model.base_model.encoder.layer[-count:]:
            layer.requires_grad_(True)
    args.run.mkdir(parents=True)
    args.backup.mkdir(parents=True, exist_ok=True)
    write_json(
        args.run / "run.json",
        {"identity": identity, "config": config, "test_predictions_made": False},
    )
    model_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

    class Checkpoints(TrainerCallback):
        def on_step_begin(self, arguments, state, control, **kwargs):
            disk_space(
                args.run,
                args.backup,
                max(config["min_free_disk_gib"] * 1024**3, 6 * model_bytes),
            )

        def on_save(self, arguments, state, control, **kwargs):
            source = Path(arguments.output_dir) / f"checkpoint-{state.global_step}"
            publish_checkpoint(source, args.backup, identity, fp16=arguments.fp16)

    def compute_metrics(prediction):
        predicted = prediction.predictions.argmax(axis=-1)
        gold, output = [], []
        for expected_row, predicted_row in zip(prediction.label_ids, predicted):
            for expected, observed in zip(expected_row, predicted_row):
                if expected != -100:
                    gold.append(UPOS[int(expected)])
                    output.append(UPOS[int(observed)])
        result = metrics(gold, output)
        return {
            "upos_accuracy": result["upos_accuracy"],
            "macro_f1": result["macro_f1"],
        }

    training = dict(config["training_arguments"])
    if mode == "frozen":
        training["gradient_checkpointing"] = False
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.run / "checkpoints"),
            seed=config["seed"],
            data_seed=config["seed"],
            learning_rate=config["learning_rate_by_mode"][mode],
            **training,
        ),
        train_dataset=train_rows,
        eval_dataset=dev_rows,
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(
            tokenizer, pad_to_multiple_of=8
        ),
        compute_metrics=compute_metrics,
        callbacks=[Checkpoints()],
    )
    resume = None
    if args.checkpoint is not None:
        marker = validate_checkpoint(args.checkpoint, identity)
        resume = args.run / "checkpoints" / f"checkpoint-{marker['step']}"
        shutil.copytree(args.checkpoint / "checkpoint", resume)
    if (
        torch.distributed.is_initialized()
        or int(os.environ.get("WORLD_SIZE", "1")) != 1
    ):
        raise ValueError("Only single-T4 state/resume is supported")
    trainer.train(resume_from_checkpoint=str(resume) if resume is not None else None)
    write_json(
        args.run / "selection.json",
        select_development_checkpoint(args.backup, identity),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "preflight", "train", "resume"))
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/pos/colab-t4-v2.json")
    )
    parser.add_argument("--run", type=Path)
    parser.add_argument("--backup", type=Path)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "plan":
            manifest = verify(args.snapshot)
            print(
                json.dumps(
                    {
                        "readiness": manifest["readiness"],
                        "config": json.loads(args.config.read_text()),
                        "training_started": False,
                    },
                    indent=2,
                )
            )
            return
        if any(value is None for value in (args.run, args.backup, args.encoder)):
            parser.error("--run, --backup and --encoder are required for GPU commands")
        run(args)
    except (
        ValueError,
        OSError,
        KeyError,
        importlib.metadata.PackageNotFoundError,
    ) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
