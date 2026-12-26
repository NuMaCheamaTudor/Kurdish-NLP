"""Train the parser, freeze it, and open the verified sentences once.

    python -m kurdish_nlp.parsing labels | run | lock | test | results

Encoder, frozen embeddings, optimizer, learning rates, batching and recovery are
those of the earlier studies.
"""

from __future__ import annotations

import gc
import json
import math
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from kurdish_nlp.corpora.releases import encoded
from kurdish_nlp.ner.dataset import sha256

from .data import IGNORE, INVENTORY, build_inventory, encode, inventory, rows
from .evaluation import counts, scores
from .tree import decode

CONFIG = Path("configs/parsing/parser-v1.json")
LOCK = Path("configs/parsing/selection-v1.lock.json")
RUNS = Path("artifacts/parsing/runs")
FROZEN = "encoder.embeddings.word_embeddings.weight"
CODE = ("data.py", "experiment.py", "model.py", "tree.py")
LONGEST = 512  # The encoder's limit; only training leaves longer sentences out.


def resolve(config: dict, arm: str, seed: int) -> dict:
    return {**config["defaults"], **config["arms"][arm], "arm": arm, "seed": seed}


def planned(config: dict) -> list[tuple[str, int]]:
    """Every (arm, seed). The smaller training sets have one seed."""
    return [(a, s) for a, spec in config["arms"].items() for s in spec["seeds"]]


def run_directory(root: Path, arm: str, seed: int) -> Path:
    return root / RUNS / f"{arm}-s{seed}"


def write_inventory(root: Path) -> dict:
    """Label sets come from the training part only and are committed."""
    value = build_inventory(rows(root, "train"))
    (root / INVENTORY).write_bytes(encoded(value))
    return value


def build(root: Path, config: dict, labels: dict):
    import torch

    from kurdish_nlp.multitask.experiment import base_encoder
    from kurdish_nlp.multitask.model import load_encoder

    from .model import Parser

    encoder = load_encoder(base_encoder(root))
    torch.manual_seed(config["seed"])
    return Parser(encoder, {k: len(v) for k, v in labels.items()}, config["dropout"])


def batch_of(items: list[dict], tokenizer, device) -> tuple[dict, dict]:
    """Model input and, for training items, padded targets."""
    import torch

    from kurdish_nlp.multitask.encoding import collate

    batch = collate(items, tokenizer, device)
    width = batch["starts"].shape[1]

    def pad(name, fill):
        table = np.full((len(items), width), fill)
        for row, item in zip(table, items):
            row[: len(item["starts"])] = item[name]
        return torch.from_numpy(table).to(device)

    present = np.zeros((len(items), width), bool)
    for row, item in zip(present, items):
        row[: len(item["starts"])] = True
    gold = {"present": torch.from_numpy(present).to(device)}
    if "heads" in items[0]:
        gold |= {n: pad(n, IGNORE) for n in ("upos", "features", "heads", "relations")}
    return batch, gold


def predict(model, tokenizer, records, labels, *, device, batch_size=32) -> list[dict]:
    """Tags, bundles, a tree and its relations, with the probability of each choice."""
    import torch

    items = encode(tokenizer, records, LONGEST)
    if None in items:
        raise ValueError("A sentence is longer than the encoder allows")
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    results: list = [None] * len(items)
    root_label = labels["relations"].index("root")
    model.eval()
    for start in range(0, len(order), batch_size):
        chosen = order[start : start + batch_size]
        batch, gold = batch_of([items[i] for i in chosen], tokenizer, device)
        with torch.inference_mode():
            nodes = model.words(
                batch["input_ids"], batch["attention_mask"], batch["starts"]
            )
            tags = {
                n: [x.cpu().numpy() for x in v.float().softmax(-1).max(-1)]
                for n, v in model.tags(nodes).items()
            }
            arcs = model.arcs(nodes, gold["present"]).log_softmax(-1).cpu().numpy()
            heads = torch.zeros_like(batch["starts"])
            for row, number in enumerate(chosen):
                size = len(items[number]["starts"])
                if size:
                    tree = decode(arcs[row, :size, : size + 1].astype(float))
                    heads[row, :size] = torch.tensor(tree)
            relations = model.relations(nodes, heads).float()
            # "root" belongs to the word under the root and to no other.
            is_root = torch.arange(relations.shape[-1], device=device) == root_label
            wrong = (heads == 0).unsqueeze(-1) != is_root
            chance, kind = (
                x.cpu().numpy()
                for x in relations.masked_fill(wrong, -1e9).softmax(-1).max(-1)
            )
        heads = heads.cpu().numpy()
        for row, number in enumerate(chosen):
            size = len(items[number]["starts"])
            words = range(size)
            results[number] = {
                "id": records[number]["id"],
                "upos": [labels["upos"][tags["upos"][1][row, w]] for w in words],
                "features": [
                    labels["features"][tags["features"][1][row, w]] for w in words
                ],
                "heads": [int(heads[row, w]) for w in words],
                "relations": [labels["relations"][kind[row, w]] for w in words],
                "confidence": {
                    "upos": [round(float(tags["upos"][0][row, w]), 4) for w in words],
                    "features": [
                        round(float(tags["features"][0][row, w]), 4) for w in words
                    ],
                    "heads": [
                        round(math.exp(arcs[row, w, heads[row, w]]), 4) for w in words
                    ],
                    "relations": [round(float(chance[row, w]), 4) for w in words],
                },
            }
    return results


def code_identity() -> dict[str, str]:
    here = Path(__file__).parent
    files = [here / n for n in CODE]
    files += [here.parent / "corpora/orthography.py"]
    files += [here.parent / f"multitask/{n}.py" for n in ("encoding", "model")]
    files += [here.parent / "multitask/training.py"]
    return {str(p.relative_to(here.parent)): sha256(p) for p in files}


def train(model, tokenizer, items, config, directory, *, device, identity, stop=None):
    """The training loop of the earlier studies with the parser's loss."""
    import torch
    from safetensors.torch import load_file

    from kurdish_nlp.multitask import training as shared
    from kurdish_nlp.multitask.encoding import schedule
    from kurdish_nlp.multitask.model import parameter_groups

    from .model import loss as parser_loss

    plan = [
        batch
        for _, batch in schedule(
            {"parse": items},
            epochs=config["epochs"],
            batch_size=config["batch_size"],
            seed=config["seed"],
        )
    ]
    updates = len(plan)
    warmup = max(1, round(config["warmup_fraction"] * updates))
    model.to(device).train()
    groups = parameter_groups(
        model, config["encoder_lr"], config["head_lr"], config["weight_decay"]
    )
    optimizer = torch.optim.AdamW(groups, fused=device.type != "cpu")
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: shared.lr_factor(s, updates, warmup)
    )
    states, start, before = directory / "state", 0, 0.0
    shared.seed_everything(config["seed"])
    if found := shared.latest_state(states, identity):
        path, marker = found
        model.load_state_dict(load_file(path / "model.safetensors"))
        saved = torch.load(path / "training.pt", weights_only=True, map_location="cpu")
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        shared.restore_rng(saved["rng"], device)  # Last: loading must not disturb it.
        start, before = marker["step"], saved["seconds"]
    sums, since, clock = defaultdict(float), 0, time.monotonic()
    for update in range(start, updates):
        batch, gold = batch_of([items[i] for i in plan[update]], tokenizer, device)
        value, parts = parser_loss(model, batch, gold)
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip"])
        if not torch.isfinite(norm):
            raise FloatingPointError(f"Non-finite gradient at update {update}")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        for name, part in parts.items():
            sums[name] += part
        done, since = update + 1, since + 1
        seconds = before + time.monotonic() - clock
        if device.type == "mps" and done % 25 == 0:
            torch.mps.empty_cache()
        if done % config["log_every"] == 0 or done == updates:
            entry = {
                "update": done,
                "of": updates,
                "loss": {k: round(float(v) / since, 5) for k, v in sums.items()},
                "seconds": round(seconds, 1),
            }
            with (directory / "train-log.jsonl").open("a") as stream:
                stream.write(json.dumps(entry) + "\n")
            print(json.dumps(entry), flush=True)
            sums, since = defaultdict(float), 0
        if done % config["save_every"] == 0 and done < updates:
            state = {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng": shared.rng_state(device),
                "seconds": seconds,
            }
            shared.save_state(states, done, identity, model, state)
        if done == stop:
            return {"completed": False, "updates": done}
    seconds = round(before + time.monotonic() - clock, 1)
    return {"completed": True, "updates": updates, "seconds": seconds}


def write_predictions(path: Path, predictions: list[dict]) -> None:
    with path.open("w") as stream:
        for row in predictions:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_predictions(path: Path) -> list[dict]:
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def summary(records: list[dict], predictions: list[dict]) -> dict:
    return {
        "all_words": scores(counts(records, predictions)),
        "without_punctuation": scores(counts(records, predictions, punctuation=False)),
    }


def run(root: Path, arm: str, seed: int, *, device="auto") -> dict:
    from safetensors.torch import save_file

    from kurdish_nlp.multitask.experiment import tokenizer_for
    from kurdish_nlp.multitask.training import pick_device

    config = resolve(json.loads((root / CONFIG).read_text("utf-8")), arm, seed)
    directory = run_directory(root, arm, seed)
    if (directory / "run.json").is_file():
        raise FileExistsError(f"{directory.name} is already complete")
    directory.mkdir(parents=True, exist_ok=True)
    labels, tokenizer, target = (
        inventory(root),
        tokenizer_for(root),
        pick_device(device),
    )
    records = rows(root, "train", config["sentences"])
    every = encode(tokenizer, records, config["max_subwords"], labels)
    items = [i for i in every if i is not None]
    identity = {
        "config": config,
        "code": code_identity(),
        "labels_sha256": sha256(root / INVENTORY),
        "sentences": len(items),
        "too_long": len(every) - len(items),
        "device": target.type,
    }
    model = build(root, config, labels)
    trained = train(
        model, tokenizer, items, config, directory, device=target, identity=identity
    )
    weights = directory / "model.safetensors"
    save_file(
        {
            k: v.detach().cpu().contiguous()
            for k, v in model.state_dict().items()
            if k != FROZEN
        },
        weights,
    )
    development = rows(root, "dev")
    found = predict(model, tokenizer, development, labels, device=target)
    write_predictions(directory / "predictions-dev.jsonl", found)
    result = {
        "identity": identity,
        "training": trained,
        "model_sha256": sha256(weights),
        "development": summary(development, found),
    }
    (directory / "run.json").write_bytes(encoded(result))
    shutil.rmtree(directory / "state", ignore_errors=True)  # Now redundant.
    del model
    gc.collect()
    return result


def restore(root: Path, directory: Path, device="auto"):
    """(model, device) after checking the weights against run.json."""
    from safetensors.torch import load_file

    from kurdish_nlp.multitask.training import pick_device

    result = json.loads((directory / "run.json").read_text("utf-8"))
    if sha256(directory / "model.safetensors") != result["model_sha256"]:
        raise ValueError(f"{directory.name}: weights changed since training")
    model = build(root, result["identity"]["config"], inventory(root))
    missing, unexpected = model.load_state_dict(
        load_file(directory / "model.safetensors"), strict=False
    )
    if missing != [FROZEN] or unexpected:
        raise ValueError(f"{directory.name}: weights do not fit the model")
    target = pick_device(device)
    return model.to(target).eval(), target


def lock(root: Path) -> dict:
    """Freeze all planned runs. Written once, before the verified part is read."""
    if (root / LOCK).exists():
        raise FileExistsError("The parser lock already exists")
    config, entries = json.loads((root / CONFIG).read_text("utf-8")), {}
    for arm, seed in planned(config):
        directory = run_directory(root, arm, seed)
        result = json.loads((directory / "run.json").read_text("utf-8"))
        if result["identity"]["config"] != resolve(config, arm, seed):
            raise ValueError(f"{directory.name} differs from its configuration")
        if sha256(directory / "model.safetensors") != result["model_sha256"]:
            raise ValueError(f"{directory.name}: weights changed")
        entries[directory.name] = {
            "arm": arm,
            "seed": seed,
            "model_sha256": result["model_sha256"],
        }
    value = {
        "format": 1,
        "config_sha256": sha256(root / CONFIG),
        "labels_sha256": sha256(root / INVENTORY),
        "runs": entries,
        "test_evaluated_before_lock": False,
    }
    (root / LOCK).write_bytes(encoded(value))
    return value


def test(root: Path, name: str, *, device="auto") -> dict:
    """One prediction per locked run on the 500 verified sentences."""
    from kurdish_nlp.multitask.experiment import tokenizer_for

    entry = json.loads((root / LOCK).read_text("utf-8"))["runs"].get(name)
    if entry is None:
        raise ValueError("This run is not in the parser lock; test access refused")
    directory = root / RUNS / name
    if (directory / "test.json").exists():
        raise FileExistsError("The test result of this run already exists")
    if sha256(directory / "model.safetensors") != entry["model_sha256"]:
        raise ValueError("Weights differ from the parser lock")
    model, target = restore(root, directory, device)
    # Only the words are passed on, never the verified analyses.
    shown = [{k: r[k] for k in ("id", "tokens")} for r in rows(root, "test")]
    found = predict(model, tokenizer_for(root), shown, inventory(root), device=target)
    path = directory / "predictions-test.jsonl"
    write_predictions(path, found)
    result = {
        "model_sha256": entry["model_sha256"],
        "records": len(found),
        "predictions_sha256": sha256(path),
    }
    (directory / "test.json").write_bytes(encoded(result))
    return result
