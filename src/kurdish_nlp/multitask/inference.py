"""Export a locked run as a self-contained bundle and use it on raw text.

    python -m kurdish_nlp.multitask.inference export joint 1729 models/multitask/kurdish-joint-v1
    python -m kurdish_nlp.multitask.inference tag models/multitask/kurdish-joint-v1 kmr-ner "..."

A bundle holds weights, tokenizer, encoder config, label sets and test metrics.
Every file is hashed; the manifest hash is pinned in a tracked lock file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from kurdish_nlp.corpora.orthography import normalize_sorani
from kurdish_nlp.corpora.releases import encoded
from kurdish_nlp.ner.dataset import sha256, spans

from . import experiment
from .punctuation import UNSEEN, trim
from .tasks import HEADS, TASKS
from .tokenizer import segment

# One registry per study. A released registry is never edited.
BUNDLES = (
    Path("configs/multitask/deployment-v1.lock.json"),
    Path("configs/distillation/deployment-v1.lock.json"),
    Path("configs/datacentric/deployment-v1.lock.json"),
)
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "sentencepiece.bpe.model")


def known_heads() -> dict[str, tuple[str, ...]]:
    """Labels of every task that a bundle of any study may contain."""
    import kurdish_nlp.datacentric.tasks  # noqa: F401  # Registers the newer tasks.

    return {name: HEADS[task.head] for name, task in TASKS.items()}


class BundleError(ValueError):
    """A bundle is missing, altered or unusable in this runtime."""


def manifest_digest(manifest: dict) -> str:
    return hashlib.sha256(encoded(manifest)).hexdigest()


def export(root: Path, arm: str, seed: int, destination: Path) -> dict:
    """Package one locked and tested run of the completed study."""
    frozen = json.loads((root / experiment.LOCK).read_text("utf-8"))["runs"]
    source = experiment.run_directory(root, arm, seed)
    digest = frozen[source.name]["model_sha256"]
    return package(root, source, arm, seed, digest, destination)


def package(
    root: Path, source: Path, arm: str, seed: int, digest: str, destination: Path
) -> dict:
    """Bundle a run whose locked weight hash is ``digest``.

    An existing bundle is never replaced.
    """
    if destination.exists():
        raise FileExistsError(f"{destination} already exists")
    weights = source / "model.safetensors"
    if sha256(weights) != digest:
        raise BundleError("Weights differ from the selection lock")
    run = json.loads((source / "run.json").read_text("utf-8"))
    test = json.loads((source / "test.json").read_text("utf-8"))
    config = run["identity"]["config"]
    tasks = sorted(config["train"])
    encoder = experiment.base_encoder(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".export-", dir=destination.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        shutil.copyfile(weights, stage / "model.safetensors")
        shutil.copyfile(encoder / "config.json", stage / "encoder.json")
        for name in TOKENIZER_FILES:
            shutil.copyfile(encoder / name, stage / name)
        manifest = {
            "format": 1,
            "bundle_id": destination.name,
            "arm": arm,
            "seed": seed,
            "tasks": {t: list(HEADS[TASKS[t].head]) for t in tasks},
            "training_releases": {t: TASKS[t].release for t in tasks},
            "max_subwords": config["max_subwords"],
            "test": {
                t: {k: r[k] for k in ("headline", "headline_metric", "records")}
                for t, r in test.items()
            },
            "files": {p.name: sha256(p) for p in sorted(stage.iterdir())},
        }
        (stage / "bundle.json").write_bytes(encoded(manifest))
        os.rename(stage, destination)
    return manifest


def inspect(directory: Path, *, verify_files: bool = False, pinned: str | None = None):
    """Validate a bundle. The cheap form checks presence, not weight hashes."""
    try:
        manifest = json.loads((directory / "bundle.json").read_text("utf-8"))
        files = manifest["files"]
        # Finder writes .DS_Store when somebody opens the folder. No loader reads it.
        ignored = {"bundle.json", ".DS_Store"}
        present = {p.name for p in directory.iterdir()} - ignored
    except (OSError, ValueError, KeyError) as error:
        raise BundleError("Model bundle is not installed.") from error
    if pinned is not None and manifest_digest(manifest) != pinned:
        raise BundleError("Model bundle differs from the released version.")
    if any(p.is_symlink() for p in directory.iterdir()) or present != set(files):
        raise BundleError("Model bundle files are missing or unexpected.")
    heads = known_heads()
    for task, labels in manifest["tasks"].items():
        if heads.get(task) != tuple(labels):
            raise BundleError("Model bundle labels do not match this code version.")
    if verify_files:
        for name, digest in files.items():
            if sha256(directory / name) != digest:
                raise BundleError(f"{name} failed its SHA-256 check.")
    return manifest


class Tagger:
    """All tasks of one bundle behind raw-text input with code point offsets."""

    def __init__(self, model, tokenizer, manifest: dict, device):
        self.model, self.tokenizer = model, tokenizer
        self.manifest, self.device = manifest, device
        self.tasks = tuple(manifest["tasks"])

    @classmethod
    def load(cls, directory: Path, *, device="cpu", pinned: str | None = None):
        from safetensors.torch import load_file
        from transformers import (
            AutoModel,
            XLMRobertaConfig,
            XLMRobertaTokenizerFast,
        )

        from .model import MultitaskModel
        from .training import pick_device

        manifest = inspect(directory, verify_files=True, pinned=pinned)
        settings = json.loads((directory / "encoder.json").read_text("utf-8"))
        encoder = AutoModel.from_config(
            XLMRobertaConfig(**settings), add_pooling_layer=False
        )
        model = MultitaskModel(encoder, list(manifest["tasks"]))
        model.load_state_dict(load_file(directory / "model.safetensors"), strict=True)
        # The bundle names no model type, so AutoTokenizer cannot choose a class.
        tokenizer = XLMRobertaTokenizerFast.from_pretrained(
            directory, local_files_only=True
        )
        target = pick_device(device)
        return cls(model.to(target).eval(), tokenizer, manifest, target)

    def _predict(self, tokens: list[str], task: str) -> dict:
        from .evaluation import predict

        if task not in self.tasks:
            raise BundleError(f"This model has no {task!r} head.")
        if task in self.manifest.get("respelled", ()):  # As in its training.
            tokens = [normalize_sorani(t) for t in tokens]
        is_lid = TASKS[task].kind == "lid"
        labels = HEADS["lid"][0] if is_lid else [None] * len(tokens)  # Never scored.
        return predict(
            self.model,
            self.tokenizer,
            [{"id": "input", "tokens": tokens, "labels": labels}],
            task,
            device=self.device,
            max_subwords=self.manifest["max_subwords"],
        )[0]

    def tokens(self, text: str, task: str) -> list[dict]:
        """One entry per word: offsets, label and the probability of that label."""
        offsets = segment(text)
        if not offsets:
            return []
        result = self._predict([text[a:b] for a, b in offsets], task)
        rows = zip(offsets, result["labels"], result["confidence"], strict=True)
        return [
            {"text": text[a:b], "start": a, "end": b, "label": label, "confidence": c}
            for (a, b), label, c in rows
        ]

    def entities(self, text: str, task: str) -> list[dict]:
        """Entity spans. Confidence is the lowest word probability in the span.

        A head that never saw punctuation in training labels it at random, so for
        such a task punctuation at the edge of a span is dropped.
        """
        words, found = self.tokens(text, task), []
        unseen = UNSEEN | set(self.manifest.get("trained_without_punctuation", ()))
        for first, stop, kind in spans([w["label"] for w in words]):
            if task in unseen:
                first, stop = trim([w["text"] for w in words], first, stop)
                if first == stop:
                    continue
            start, end = words[first]["start"], words[stop - 1]["end"]
            found.append(
                {
                    "text": text[start:end],
                    "label": kind,
                    "start": start,
                    "end": end,
                    "confidence": min(w["confidence"] for w in words[first:stop]),
                }
            )
        return found


def pinned_digest(root: Path, bundle_id: str) -> str | None:
    for path in BUNDLES:
        if (root / path).is_file():
            digest = json.loads((root / path).read_text("utf-8")).get(bundle_id)
            if digest is not None:
                return digest
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    packing = commands.add_parser("export")
    packing.add_argument("arm")
    packing.add_argument("seed", type=int)
    packing.add_argument("destination", type=Path)
    packing.add_argument("--root", type=Path, default=Path.cwd())
    tagging = commands.add_parser("tag")
    tagging.add_argument("bundle", type=Path)
    known_heads()
    tagging.add_argument("task", choices=[t for t in TASKS if TASKS[t].kind != "lid"])
    tagging.add_argument("text")
    tagging.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.command == "export":
        manifest = export(args.root, args.arm, args.seed, args.destination)
        print(json.dumps({manifest["bundle_id"]: manifest_digest(manifest)}, indent=2))
        return
    tagger = Tagger.load(args.bundle, device=args.device)
    kind = TASKS[args.task].kind
    output = getattr(tagger, "entities" if kind == "ner" else "tokens")
    print(json.dumps(output(args.text, args.task), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
