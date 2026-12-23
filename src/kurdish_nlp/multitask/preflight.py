"""Check a GPU with the real encoder and real batches before a long run.

    python -m kurdish_nlp.multitask.preflight single-kmr-ner

1. The longest batch fits, with its peak memory reported.
2. On CUDA, float16 autocast gives nearly the same loss as float32.
3. A run that is interrupted and resumed continues with the same losses.

Nothing is evaluated, and no result is written outside a temporary folder.
"""

from __future__ import annotations

import argparse
import gc
import json
import tempfile
from pathlib import Path

import torch

from . import experiment
from .encoding import collate, encode
from .model import task_loss
from .training import pick_device, train

LOSS_TOLERANCE = 0.02


def longest(items: list[dict], size: int) -> list[dict]:
    return sorted(items, key=lambda item: -len(item["ids"]))[:size]


def precision_check(model, tokenizer, datasets, size: int, device) -> dict:
    """Forward and backward on each task's longest batch, without dropout."""
    model.to(device).eval()
    result = {}
    for task, items in datasets.items():
        batch = collate(longest(items, size), tokenizer, device)
        losses = {}
        for name in ("float32", "float16") if device.type == "cuda" else ("float32",):
            with torch.autocast("cuda", dtype=torch.float16, enabled=name == "float16"):
                logits = model(
                    task, batch["input_ids"], batch["attention_mask"], batch["starts"]
                )
            loss = task_loss(logits, batch["labels"])
            loss.backward()  # Unscaled: small float16 gradients may flush to zero.
            finite = all(
                torch.isfinite(p.grad).all()
                for p in model.parameters()
                if p.grad is not None
            )
            if not finite or not torch.isfinite(loss):
                raise FloatingPointError(f"{task}: non-finite values in {name}")
            model.zero_grad(set_to_none=True)
            losses[name] = float(loss)
        if len(losses) == 2:
            gap = abs(losses["float16"] - losses["float32"]) / max(
                losses["float32"], 1e-6
            )
            if gap > LOSS_TOLERANCE:
                raise ValueError(f"{task}: float16 loss differs by {gap:.1%}")
            losses["relative_gap"] = round(gap, 6)
        result[task] = {"width": int(batch["input_ids"].shape[1]), **losses}
    return result


def recovery_check(build, tokenizer, datasets, config: dict, device) -> dict:
    """Six updates in one go, and again with a stop after three."""
    config = {**config, "epochs": 1, "save_every": 3, "log_every": 1}
    small = {
        t: longest(d, 6 * config["batch_size"]) for t, d in list(datasets.items())[:1]
    }
    histories, weights = [], []
    for stops in ((None,), (3, None)):
        with tempfile.TemporaryDirectory() as folder:
            lines: list[str] = []
            for stop in stops:
                model = build()  # A new object each time, as after a restart.
                train(model, tokenizer, small, config, Path(folder), device=device,
                      identity={"preflight": 1}, stop_after=stop, log=lines.append)  # fmt: skip
            resumed = any(line.startswith("resumed at update 3") for line in lines)
            if resumed != (len(stops) == 2):
                raise RuntimeError(
                    "The interrupted run did not resume from its saved state"
                )
            rows = (Path(folder) / "train-log.jsonl").read_text().splitlines()
            histories.append([next(iter(json.loads(r)["loss"].values())) for r in rows])
            weights.append({k: v.detach().cpu() for k, v in model.state_dict().items()})
            del model
            gc.collect()
    gap = max(abs(a - b) for a, b in zip(*histories, strict=True))
    drift = max(
        float((weights[0][k].float() - weights[1][k].float()).abs().max())
        for k in weights[0]
    )
    # GPU kernels are not bit-reproducible, so exact equality is not required.
    if gap > LOSS_TOLERANCE * max(histories[0]):
        raise ValueError(f"Losses diverge after resuming: {histories}")
    return {"losses": histories, "largest_weight_difference": drift}


def run(root: Path, config_path: Path, arm: str, device_name: str) -> dict:
    device = pick_device(device_name)
    spec = experiment.load_config(root, config_path)
    config = experiment.resolve(spec, arm, spec["seeds"][0])
    rows = experiment.training_rows(root, config["train"])
    tokenizer = experiment.tokenizer_for(root)
    datasets = {
        t: encode(tokenizer, r, t, config["max_subwords"]) for t, r in rows.items()
    }
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = experiment.build_model(root, config)
    precision = precision_check(
        model, tokenizer, datasets, config["batch_size"], device
    )
    del model
    gc.collect()
    recovery = recovery_check(
        lambda: experiment.build_model(root, config),
        tokenizer,
        datasets,
        config,
        device,
    )
    memory = None
    if device.type == "cuda":
        memory = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    return {
        "arm": arm,
        "device": torch.cuda.get_device_name()
        if device.type == "cuda"
        else device.type,
        "mixed_precision_tested": device.type == "cuda",
        "peak_memory_gib": memory,
        "longest_batches": precision,
        "recovery": recovery,
        "passed": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/multitask/experiments-v1.json")
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.config, args.arm, args.device), indent=2))


if __name__ == "__main__":
    main()
