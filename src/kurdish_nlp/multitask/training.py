"""Deterministic multitask training with verified full-state recovery.

A state generation holds model, optimizer, scheduler, scaler and every RNG.
The batch plan is recomputed from the configuration, so the cursor is one
integer. Generations are staged, hashed, then renamed into place.
"""

from __future__ import annotations

import json
import math
import os
import platform
import random
import shutil
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from kurdish_nlp.corpora.releases import encoded
from kurdish_nlp.ner.dataset import sha256

from .encoding import collate, schedule
from .model import MultitaskModel, parameter_groups, task_loss


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS requested but unavailable")
    return torch.device(name)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # Also seeds CUDA and MPS.


def rng_state(device: torch.device) -> dict:
    state = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    if device.type == "mps":
        state["mps"] = torch.mps.get_rng_state()
    return state


def restore_rng(state: dict, device: torch.device) -> None:
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    if device.type == "mps":
        torch.mps.set_rng_state(state["mps"])


def lr_factor(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    return max(0.0, (total - step) / max(1, total - warmup))


def save_state(directory: Path, step: int, identity: dict, model, parts: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    needed = 3 * sum(p.numel() * p.element_size() for p in model.parameters())
    if shutil.disk_usage(directory).free < 2 * needed:
        raise OSError("Insufficient free space for a complete training state")
    with tempfile.TemporaryDirectory(prefix=".state-", dir=directory) as temporary:
        stage = Path(temporary) / "generation"
        stage.mkdir()
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
            stage / "model.safetensors",
        )
        torch.save(parts, stage / "training.pt")
        marker = {
            "format": 1,
            "step": step,
            "identity": identity,
            "files": {p.name: sha256(p) for p in sorted(stage.iterdir())},
        }
        (stage / "COMPLETE.json").write_bytes(encoded(marker))
        final = directory / f"step-{step:07d}"
        if final.exists():
            raise FileExistsError(f"{final} already exists")
        os.rename(stage, final)
    # Only after a newer generation is complete may this run's older one go.
    for old in sorted(directory.glob("step-*")):
        if old != final:
            shutil.rmtree(old)
    return final


def latest_state(directory: Path, identity: dict) -> tuple[Path, dict] | None:
    generations = sorted(directory.glob("step-*"))
    if not generations:
        return None
    path = generations[-1]
    marker = json.loads((path / "COMPLETE.json").read_text("utf-8"))
    if marker["identity"] != identity:
        raise ValueError(
            "Saved state belongs to a different configuration, data or code"
        )
    for name, digest in marker["files"].items():
        if sha256(path / name) != digest:
            raise ValueError(f"Saved state is corrupt: {name}")
    return path, marker


class Uncertainty(torch.nn.Module):
    """Learned homoscedastic loss weights (Kendall et al., 2018)."""

    def __init__(self, tasks: list[str]):
        super().__init__()
        self.log_variance = torch.nn.ParameterDict(
            {t: torch.nn.Parameter(torch.zeros(())) for t in tasks}
        )

    def forward(self, task, loss):
        s = self.log_variance[task]
        return torch.exp(-s) * loss + s / 2


def train(
    model: MultitaskModel,
    tokenizer,
    datasets: dict[str, list[dict]],
    config: dict,
    run: Path,
    *,
    device: torch.device,
    identity: dict,
    stop_after: int | None = None,
    log=print,
) -> dict:
    """Run (or resume) the full schedule. ``stop_after`` simulates interruption."""
    seed, accumulate = config["seed"], config.get("accumulate", 1)
    plan = schedule(
        datasets,
        epochs=config["epochs"],
        batch_size=config["batch_size"],
        seed=seed,
        sampling=config["sampling"],
    )
    updates = math.ceil(len(plan) / accumulate)
    warmup = max(1, round(config["warmup_fraction"] * updates))
    weights = config.get("loss_weights", {})
    model.to(device).train()
    groups = parameter_groups(
        model, config["encoder_lr"], config["head_lr"], config["weight_decay"]
    )
    balance = None
    if config.get("loss_balancing", "fixed") == "uncertainty":
        balance = Uncertainty(sorted(datasets)).to(device)
        groups.append(
            {
                "params": list(balance.parameters()),
                "lr": config["head_lr"],
                "weight_decay": 0.0,
            }
        )
    optimizer = torch.optim.AdamW(groups, fused=device.type != "cpu")
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_factor(s, updates, warmup)
    )
    amp = bool(config.get("mixed_precision")) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    states, start = run / "state", 0
    seed_everything(seed)
    found = latest_state(states, identity)
    if found is not None:
        path, marker = found
        model.load_state_dict(load_file(path / "model.safetensors"), strict=True)
        saved = torch.load(path / "training.pt", weights_only=True, map_location="cpu")
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        if balance is not None:
            balance.load_state_dict(saved["balance"])
        restore_rng(saved["rng"], device)  # Last: loading must not disturb it.
        start = marker["step"]
        log(f"resumed at update {start}/{updates}")
    every = config.get("save_every") or updates + 1
    sums, counts, clock = defaultdict(float), defaultdict(int), time.monotonic()
    history = run / "train-log.jsonl"
    for update in range(start, updates):
        chunk = plan[update * accumulate : (update + 1) * accumulate]
        for task, indices in chunk:
            batch = collate([datasets[task][i] for i in indices], tokenizer, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(
                    task, batch["input_ids"], batch["attention_mask"], batch["starts"]
                )
            raw = task_loss(logits, batch["labels"])
            loss = raw * weights.get(task, 1.0)
            if balance is not None:
                loss = balance(task, loss)
            scaler.scale(loss / len(chunk)).backward()
            sums[task] += raw.detach()
            counts[task] += 1
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip"])
        if not amp and not torch.isfinite(norm):
            raise FloatingPointError(f"Non-finite gradient at update {update}")
        scaler.step(optimizer)  # With AMP, an overflowed step is skipped here.
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        done = update + 1
        if device.type == "mps" and done % 25 == 0:
            torch.mps.empty_cache()  # Unified memory: do not hoard it.
        if done % config["log_every"] == 0 or done == updates:
            losses = {t: float(sums[t]) / counts[t] for t in sorted(sums)}
            if not all(math.isfinite(v) for v in losses.values()):
                raise FloatingPointError(f"Non-finite loss at update {done}")
            entry = {
                "update": done,
                "of": updates,
                "loss": {t: round(v, 5) for t, v in losses.items()},
                "lr": scheduler.get_last_lr()[-1],
                "seconds": round(time.monotonic() - clock, 1),
            }
            with history.open("a") as stream:
                stream.write(json.dumps(entry) + "\n")
            log(json.dumps(entry))
            sums.clear()
            counts.clear()
        if done % every == 0 and done < updates:
            save_state(
                states,
                done,
                identity,
                model,
                {
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "balance": balance.state_dict() if balance else {},
                    "rng": rng_state(device),
                },
            )
        if stop_after is not None and done >= stop_after:
            return {"completed": False, "updates": done}
    steps = defaultdict(int)
    for task, _ in plan:
        steps[task] += 1
    return {
        "completed": True,
        "updates": updates,
        "batches_per_task": dict(sorted(steps.items())),
        "seconds_this_session": round(time.monotonic() - clock, 1),
        "runtime": {
            "device": device.type,
            "torch": torch.__version__,
            "python": platform.python_version(),
            "machine": platform.platform(),
        },
        "learned_log_variance": {t: float(p) for t, p in balance.log_variance.items()}
        if balance
        else None,
    }
