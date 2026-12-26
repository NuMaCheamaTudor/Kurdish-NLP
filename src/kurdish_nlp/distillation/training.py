"""Student training: the joint model's loop with per-word distillation targets.

The batch plan, optimizer, learning-rate curve, clipping, seeding and saved state
are those of ``multitask.training``. With all distillation weights at zero the
updates are identical to the joint model's; a test checks this bit by bit.
"""

from __future__ import annotations

import json
import math
import platform
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from kurdish_nlp.multitask.encoding import IGNORE, collate, schedule
from kurdish_nlp.multitask.model import parameter_groups
from kurdish_nlp.multitask.tasks import TASKS
from kurdish_nlp.multitask.training import (
    latest_state,
    lr_factor,
    restore_rng,
    rng_state,
    save_state,
    seed_everything,
)

from .losses import (
    cross_entropy,
    distillation,
    generalized_cross_entropy,
    grouped_distillation,
    word_mean,
)

# Per-word arrays that a training record may carry, all aligned with its words:
#   gold      weight of the supervised loss (missing: 1)
#   soft      weight of the loss against the task's own teacher
#   teacher   that teacher's log-probabilities
#   referee   weight of the grouped loss against a second teacher
#   groups    that teacher's probabilities per label group
#   cross     weight of the loss on another task's head
#   other     log-probabilities of that other task's teacher
ARRAYS = ("gold", "soft", "teacher", "referee", "groups", "cross", "other")


def attach(items: list[dict], extras: list[dict[str, np.ndarray]]) -> None:
    """Give every window the slice of its record's arrays that covers its words."""
    for item in items:
        if item.get("pooled"):
            continue
        first, count = item["first_word"], len(item["starts"])
        arrays = extras[item["record"]]
        unknown = set(arrays) - set(ARRAYS)
        if unknown:
            raise ValueError(f"Unknown target arrays: {sorted(unknown)}")
        item["targets"] = {k: v[first : first + count] for k, v in arrays.items()}
        if any(len(v) != count for v in item["targets"].values()):
            raise ValueError("Targets and words are not aligned")


def pad(items: list[dict], name: str, words: int, device, default: float = 0.0):
    """Stack one array of all items; None if no item of the batch has it."""
    present = [i["targets"][name] for i in items if name in i.get("targets", {})]
    if not present:
        return None
    if len(present) != len(items):
        raise ValueError(f"{name!r} is missing for a part of the batch")
    result = np.full((len(items), words, *present[0].shape[1:]), default, np.float32)
    for row, values in zip(result, present, strict=True):
        row[: len(values)] = values
    return torch.from_numpy(result).to(device)


def two_heads(model, task: str, other: str, batch: dict):
    """Logits of the task's head and of another word-level head, one encoder pass."""
    hidden = model.encoder(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
    ).last_hidden_state
    starts = batch["starts"].unsqueeze(-1).expand(-1, -1, hidden.shape[-1])
    words = model.dropout(hidden.gather(1, starts))
    return model.heads[TASKS[task].head](words), model.heads[TASKS[other].head](words)


def student_loss(model, task: str, items: list[dict], batch: dict, settings: dict):
    """(total, parts). ``parts`` holds detached means for the log."""
    labels = batch["labels"]
    words = torch.zeros_like(labels, dtype=torch.bool)
    for row, item in enumerate(items):
        words[row, : len(item["starts"])] = True

    def get(name, default=0.0):
        return pad(items, name, labels.shape[1], labels.device, default)

    cross, other = get("cross"), None
    if cross is None:
        logits = model(
            task, batch["input_ids"], batch["attention_mask"], batch["starts"]
        )
    else:
        logits, other = two_heads(model, task, settings["cross"][task], batch)
    q = settings.get("robust", {}).get(task)
    supervised = (
        cross_entropy(logits, labels)
        if q is None
        else generalized_cross_entropy(logits, labels, q)
    )
    gold = get("gold", 1.0)
    # The mean runs over the words that carry any training signal.
    counted = labels != IGNORE
    total = supervised if gold is None else supervised * gold
    parts = {"supervised": word_mean(supervised.detach(), counted)}
    soft = get("soft")
    if soft is not None:
        counted = words
        value = distillation(logits, get("teacher"), settings["temperature"])
        total = total + soft * value
        parts["teacher"] = word_mean(value.detach(), words)
    referee = get("referee")
    if referee is not None:
        counted = words
        groups = settings["groups"].to(logits.device)
        value = grouped_distillation(logits, get("groups"), groups)
        total = total + referee * value
        parts["referee"] = word_mean(value.detach(), words)
    if cross is not None:
        value = distillation(other, get("other"), settings["temperature"])
        total = total + cross * value
        counted = words
        parts["cross"] = word_mean(value.detach(), words)
    return word_mean(total, counted), parts


def train(
    model,
    tokenizer,
    datasets: dict[str, list[dict]],
    config: dict,
    settings: dict,
    run: Path,
    *,
    device: torch.device,
    identity: dict,
    stop_after: int | None = None,
    log=print,
) -> dict:
    """Run or resume the full schedule. ``stop_after`` simulates an interruption."""
    seed = config["seed"]
    plan = schedule(
        datasets,
        epochs=config["epochs"],
        batch_size=config["batch_size"],
        seed=seed,
        sampling=config["sampling"],
    )
    updates = len(plan)
    warmup = max(1, round(config["warmup_fraction"] * updates))
    model.to(device).train()
    optimizer = torch.optim.AdamW(
        parameter_groups(
            model, config["encoder_lr"], config["head_lr"], config["weight_decay"]
        ),
        fused=device.type != "cpu",
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_factor(s, updates, warmup)
    )
    amp = bool(config.get("mixed_precision")) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    states, start, seconds = run / "state", 0, 0.0
    seed_everything(seed)
    found = latest_state(states, identity)
    if found is not None:
        path, marker = found
        model.load_state_dict(load_file(path / "model.safetensors"), strict=True)
        saved = torch.load(path / "training.pt", weights_only=True, map_location="cpu")
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        restore_rng(saved["rng"], device)  # Last: loading must not disturb it.
        start, seconds = marker["step"], saved["seconds"]
        log(f"resumed at update {start}/{updates}")
    every = config.get("save_every") or updates + 1
    sums, counts, clock = defaultdict(float), defaultdict(int), time.monotonic()
    for update in range(start, updates):
        task, indices = plan[update]
        items = [datasets[task][i] for i in indices]
        batch = collate(items, tokenizer, device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            loss, parts = student_loss(model, task, items, batch, settings)
        scaler.scale(loss).backward()
        for name, value in parts.items():
            sums[f"{task}/{name}"] += value
            counts[f"{task}/{name}"] += 1
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip"])
        if not amp and not torch.isfinite(norm):
            raise FloatingPointError(f"Non-finite gradient at update {update}")
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        done = update + 1
        if device.type == "mps" and done % 25 == 0:
            torch.mps.empty_cache()
        if done % config["log_every"] == 0 or done == updates:
            losses = {k: float(sums[k]) / counts[k] for k in sorted(sums)}
            if not all(math.isfinite(v) for v in losses.values()):
                raise FloatingPointError(f"Non-finite loss at update {done}")
            entry = {
                "update": done,
                "of": updates,
                "loss": {k: round(v, 5) for k, v in losses.items()},
                "lr": scheduler.get_last_lr()[-1],
                "seconds": round(seconds + time.monotonic() - clock, 1),
            }
            with (run / "train-log.jsonl").open("a") as stream:
                stream.write(json.dumps(entry) + "\n")
            log(json.dumps(entry))
            sums.clear()
            counts.clear()
        if done % every == 0 and done < updates:
            state = {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "rng": rng_state(device),
                "seconds": seconds + time.monotonic() - clock,
            }
            save_state(states, done, identity, model, state)
        if stop_after is not None and done >= stop_after:
            return {"completed": False, "updates": done}
    steps = defaultdict(int)
    for task, _ in plan:
        steps[task] += 1
    return {
        "completed": True,
        "updates": updates,
        "batches_per_task": dict(sorted(steps.items())),
        "seconds": round(seconds + time.monotonic() - clock, 1),
        "runtime": {
            "device": device.type,
            "torch": torch.__version__,
            "python": platform.python_version(),
            "machine": platform.platform(),
        },
    }
