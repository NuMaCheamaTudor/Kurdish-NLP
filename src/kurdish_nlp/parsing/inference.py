"""Package a locked and tested parser and use it on raw text.

    python -m kurdish_nlp.parsing.inference export parser 1729 models/parsing/sorani-parser-v1
    python -m kurdish_nlp.parsing.inference parse models/parsing/sorani-parser-v1 "..."

The manifest hash of a bundle is pinned in a tracked registry, as for the taggers.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from kurdish_nlp.corpora.orthography import normalize_sorani
from kurdish_nlp.corpora.releases import encoded, load
from kurdish_nlp.multitask.inference import (
    TOKENIZER_FILES,
    BundleError,
    inspect,
    manifest_digest,
)
from kurdish_nlp.multitask.tokenizer import segment
from kurdish_nlp.ner.dataset import sha256

from . import experiment
from .data import INVENTORY, RELEASE

REGISTRY = Path("configs/parsing/deployment-v1.lock.json")
SCORED = {
    "upos": "UPOS accuracy",
    "ufeats": "UFeats accuracy",
    "uas": "UAS",
    "las": "LAS",
}
LICENSE = "CC BY-NC 4.0, from the training data: non-commercial use only"
ENDS, CLOSING = frozenset(".!?؟…"), frozenset("\"'»”’)]")


def sentences(text: str) -> list[list[tuple[int, int]]]:
    """Word offsets per sentence. A point after a single letter is an abbreviation."""
    result, current, words = [], [], segment(text)
    for i, (start, end) in enumerate(words):
        current.append((start, end))
        following = words[i + 1] if i + 1 < len(words) else None
        if following is None:
            break
        broken = "\n" in text[end : following[0]]
        mark, j = text[start:end], i
        while mark in CLOSING and j > 0 and len(current) > i - j + 1:
            j -= 1
            mark = text[slice(*words[j])]
        ended = bool(mark) and set(mark) <= ENDS
        if ended and mark == "." and j > 0:
            before = words[j - 1]
            ended = not (before[1] - before[0] == 1 and text[before[0]].isalpha())
        if text[following[0] : following[1]] in CLOSING:
            ended = False  # The quotation mark still belongs to this sentence.
        if broken or ended:
            result.append(current)
            current = []
    return [*result, current] if current else result


def morphology(bundle: str) -> dict[str, str]:
    return {} if bundle == "_" else dict(p.split("=", 1) for p in bundle.split("|"))


class SoraniParser:
    """A verified bundle behind raw-text input with code point offsets."""

    def __init__(self, model, tokenizer, manifest: dict, labels: dict, device):
        self.model, self.tokenizer, self.device = model, tokenizer, device
        self.manifest, self.labels = manifest, labels

    @classmethod
    def load(cls, directory: Path, *, device="cpu", pinned: str | None = None):
        from safetensors.torch import load_file
        from transformers import AutoModel, XLMRobertaConfig, XLMRobertaTokenizerFast

        from kurdish_nlp.multitask.training import pick_device

        from .model import Parser

        manifest = inspect(directory, verify_files=True, pinned=pinned)
        settings = json.loads((directory / "encoder.json").read_text("utf-8"))
        labels = json.loads((directory / "labels.json").read_text("utf-8"))
        encoder = AutoModel.from_config(
            XLMRobertaConfig(**settings), add_pooling_layer=False
        )
        model = Parser(encoder, {k: len(v) for k, v in labels.items()})
        model.load_state_dict(load_file(directory / "model.safetensors"), strict=True)
        tokenizer = XLMRobertaTokenizerFast.from_pretrained(
            directory, local_files_only=True
        )
        target = pick_device(device)
        return cls(model.to(target).eval(), tokenizer, manifest, labels, target)

    def parse(self, text: str) -> dict:
        """Sentences and words. ``head`` is a word index; the root is its own head."""
        found = sentences(text)
        rows = [
            {"id": str(n), "tokens": [normalize_sorani(text[a:b]) for a, b in words]}
            for n, words in enumerate(found)
        ]
        try:
            results = experiment.predict(
                self.model, self.tokenizer, rows, self.labels, device=self.device
            )
        except ValueError as error:
            raise BundleError(str(error)) from error
        tokens = []
        for words, result in zip(found, results, strict=True):
            first = len(tokens)
            for i, (start, end) in enumerate(words):
                head = result["heads"][i]
                tokens.append(
                    {
                        "text": text[start:end],
                        "start": start,
                        "end": end,
                        "pos": result["upos"][i],
                        "morph": morphology(result["features"][i]),
                        "dep": result["relations"][i],
                        "head": first + (head - 1 if head else i),
                        "confidence": result["confidence"]["upos"][i],
                    }
                )
        limits = [{"start": w[0][0], "end": w[-1][1]} for w in found]
        return {"sentences": limits, "tokens": tokens}


def export(root: Path, arm: str, seed: int, destination: Path) -> dict:
    """An existing bundle is never replaced."""
    from safetensors.torch import load_file, save_file

    from kurdish_nlp.multitask.experiment import base_encoder

    if destination.exists():
        raise FileExistsError(f"{destination} already exists")
    name = f"{arm}-s{seed}"
    entry = json.loads((root / experiment.LOCK).read_text("utf-8"))["runs"].get(name)
    source = root / experiment.RUNS / name
    if entry is None or not (source / "test.json").is_file():
        raise ValueError("Only a locked and tested run can be exported")
    if sha256(source / "model.safetensors") != entry["model_sha256"]:
        raise BundleError("Weights differ from the parser lock")
    gold = load(root, RELEASE, "test")
    found = experiment.read_predictions(source / "predictions-test.jsonl")
    scores = experiment.summary(gold, found)["all_words"]
    model, _ = experiment.restore(root, source, "cpu")
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".export-", dir=destination.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        save_file(state, stage / "model.safetensors")
        written = load_file(stage / "model.safetensors")
        if any(not v.equal(written[k]) for k, v in state.items()):
            raise BundleError("The written weights differ from the run")
        encoder = base_encoder(root)
        shutil.copyfile(encoder / "config.json", stage / "encoder.json")
        shutil.copyfile(root / INVENTORY, stage / "labels.json")
        for file in TOKENIZER_FILES:
            shutil.copyfile(encoder / file, stage / file)
        manifest = {
            "format": 1,
            "bundle_id": destination.name,
            "arm": arm,
            "seed": seed,
            "run_sha256": entry["model_sha256"],
            "tasks": {},  # It has no head of the shared models.
            "training_release": RELEASE,
            "license": LICENSE,
            "test": {
                k: {
                    "headline": scores[k],
                    "headline_metric": metric,
                    "records": len(gold),
                }
                for k, metric in SCORED.items()
            },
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


def pinned_digest(root: Path, bundle_id: str) -> str | None:
    path = root / REGISTRY
    if not path.is_file():
        return None
    return json.loads(path.read_text("utf-8")).get(bundle_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    packing = commands.add_parser("export")
    packing.add_argument("arm")
    packing.add_argument("seed", type=int)
    packing.add_argument("destination", type=Path)
    packing.add_argument("--root", type=Path, default=Path.cwd())
    parsing = commands.add_parser("parse")
    parsing.add_argument("bundle", type=Path)
    parsing.add_argument("text")
    args = parser.parse_args()
    if args.command == "export":
        manifest = export(args.root, args.arm, args.seed, args.destination)
        register(args.root, manifest)
        print(json.dumps(manifest["test"], indent=1))
        return
    found = SoraniParser.load(args.bundle).parse(args.text)
    print(json.dumps(found, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
