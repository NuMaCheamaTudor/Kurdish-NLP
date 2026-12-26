"""Package a locked and tested run of this study for the Studio.

    python -m kurdish_nlp.datacentric.export unified-all 1729 models/multitask/kurdish-unified-v2

Runs store only the weights they trained. The bundle adds the frozen word
embeddings of the base encoder, so that it needs nothing else.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from kurdish_nlp.corpora.releases import encoded
from kurdish_nlp.multitask.inference import (
    TOKENIZER_FILES,
    BundleError,
    manifest_digest,
)
from kurdish_nlp.ner.dataset import sha256

from . import experiment, gate, results
from .tasks import HEADS, RESPELLED, TASKS

REGISTRY = Path("configs/datacentric/deployment-v1.lock.json")
# Training-only heads and pools are of no use in a bundle.
SERVED = ("ckb-ner-v3", "kmr-ner", "ckb-pos", "kmr-pos", "lid")
METRIC = {"ner": "micro entity F1", "pos": "accuracy", "lid": "accuracy"}
NAMES = {"karim": "ckb-ner-v3"}  # Board of the results -> name in a manifest.


def held_out_scores(root: Path, arm: str, seed: int) -> dict:
    """The scores of exactly this run, read from the published results."""
    report = json.loads((root / results.OUTPUT / "test.json").read_text("utf-8"))
    found = {}
    for board, table in report["scores"].items():
        value = table.get(f"datacentric/{arm}", {}).get("seeds", {}).get(str(seed))
        if value is None:
            continue
        metric = METRIC[results.kind_of(board)]
        if board in ("agackner", "karim3"):
            metric += " (PER, LOC, ORG)"
        name = results.BOARDS[board][0]
        size = len(gate.held_out(root, name)[0])
        if "@" in board:
            size = len(experiment.parts_of(name, gate.held_out(root, name)[0])[board])
        found[NAMES.get(board, board)] = {
            "headline": value,
            "headline_metric": metric,
            "records": size,
        }
    return found


def export(root: Path, arm: str, seed: int, destination: Path) -> dict:
    """An existing bundle is never replaced."""
    from safetensors.torch import load_file, save_file

    if destination.exists():
        raise FileExistsError(f"{destination} already exists")
    entry = json.loads((root / gate.LOCK).read_text("utf-8"))["runs"].get(
        f"{arm}-s{seed}"
    )
    source = experiment.run_directory(root, arm, seed)
    if entry is None or not (source / "test.json").is_file():
        raise ValueError("Only a locked and tested run can be exported")
    if sha256(source / "model.safetensors") != entry["model_sha256"]:
        raise BundleError("Weights differ from the selection lock")
    model, config, _ = experiment.restore(root, source, "cpu")
    tasks = [t for t in SERVED if t in config["train"]]
    heads = {TASKS[t].head for t in tasks}
    state = {
        k: v.detach().cpu().contiguous()
        for k, v in model.state_dict().items()
        if not k.startswith("heads.") or k.split(".")[1] in heads
    }
    encoder = experiment.study.base_encoder(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".export-", dir=destination.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        save_file(state, stage / "model.safetensors")
        written = load_file(stage / "model.safetensors")
        if any(not v.equal(written[k]) for k, v in state.items()):
            raise BundleError("The written weights differ from the run")
        shutil.copyfile(encoder / "config.json", stage / "encoder.json")
        for name in TOKENIZER_FILES:
            shutil.copyfile(encoder / name, stage / name)
        manifest = {
            "format": 1,
            "bundle_id": destination.name,
            "arm": arm,
            "seed": seed,
            "run_sha256": entry["model_sha256"],
            "tasks": {t: list(HEADS[TASKS[t].head]) for t in tasks},
            "respelled": [t for t in tasks if t in RESPELLED],
            "trained_without_punctuation": [t for t in tasks if t == "ckb-ner-v3"],
            "training_releases": {t: TASKS[t].release for t in tasks},
            "training_pools": sorted(TASKS[t].release for t in config["train"]),
            "max_subwords": config["max_subwords"],
            "test": held_out_scores(root, arm, seed),
            "files": {p.name: sha256(p) for p in sorted(stage.iterdir())},
        }
        (stage / "bundle.json").write_bytes(encoded(manifest))
        os.rename(stage, destination)
    return manifest


def register(root: Path, manifest: dict) -> None:
    path = root / REGISTRY
    known = json.loads(path.read_text("utf-8")) if path.is_file() else {}
    if manifest["bundle_id"] in known:
        raise FileExistsError("This bundle is already registered")
    known[manifest["bundle_id"]] = manifest_digest(manifest)
    path.write_bytes(encoded(known))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("seed", type=int)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    manifest = export(args.root, args.arm, args.seed, args.destination)
    register(args.root, manifest)
    print(
        json.dumps({k: manifest[k] for k in ("bundle_id", "tasks", "test")}, indent=1)
    )


if __name__ == "__main__":
    main()
