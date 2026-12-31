"""Verified, offline inference bundles for the released Sorani NER v2 model.

The spaCy transformer serialization contains the tokenizer, encoder config and
fine-tuned weights. Loading restores those bytes; it must never initialize a
new encoder from the training machine's path or from the Hugging Face Hub.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import stat
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from .dataset import sha256

MODEL_ID = "sorani-ner-v2"
VERSION = "2.0.0"
ARCHIVE_SHA256 = "69559e3ec773a2fdde2b932957a36456f03a96595b09944c06b7365e4b01d85a"
PROVENANCE_SHA256 = "3adb13e33f015620d6bf0c0df7d1d61ef5fe0346da108063c646c8f52e67d4dc"
ENCODER = {
    "repo_id": "FacebookAI/xlm-roberta-base",
    "revision": "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089",
    "source": "embedded in model/transformer/model",
}
LABELS = sorted(
    [
        "COUNTRY",
        "CURRENCY",
        "DAY",
        "EQUIPMENT",
        "EVENT",
        "LOC",
        "MISC",
        "MONTH",
        "ORG",
        "PER",
        "POLITICAL_PARTY",
        "POSITION",
        "RELIGION",
        "SEASON",
        "SPORT",
    ]
)
RUNTIME = {
    "spacy": "3.8.7",
    "spacy-transformers": "1.3.9",
    "transformers": "4.49.0",
    "torch": "2.6.0",
    "thinc": "8.3.11",
    "numpy": "2.2.6",
    "tokenizers": "0.21.1",
    "safetensors": "0.5.3",
}
SMOKE_TEXT = "ئەمڕۆ لە هەولێر و عێراق کۆبوونەوەیەک بەڕێوەچوو."


class DeploymentError(ValueError):
    """An installation, integrity or inference-runtime prerequisite failed."""


def _safe_name(name: str) -> str:
    path = PurePosixPath(name)
    if (
        not name
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in name
        or str(path) != name
    ):
        raise DeploymentError("Unsafe model archive member.")
    return name


def _provenance(path: Path) -> dict:
    if not path.is_file() or path.is_symlink() or sha256(path) != PROVENANCE_SHA256:
        raise DeploymentError("Model provenance failed its pinned SHA-256 check.")
    value = json.loads(path.read_text())
    if value["archive_sha256"] != ARCHIVE_SHA256:
        raise DeploymentError("Model archive identity differs from the released model.")
    return value


def _receipt() -> dict:
    return {
        "format": 1,
        "model_id": MODEL_ID,
        "version": VERSION,
        "archive_sha256": ARCHIVE_SHA256,
        "provenance_sha256": PROVENANCE_SHA256,
        "encoder": ENCODER,
        "loading": "restore serialized trained weights; inference config overrides only",
    }


def inspect_installation(directory: Path, *, verify_files: bool = False) -> dict:
    """Check installation metadata; hash all weights before deserializing them.

    Discovery uses the cheap existence check and reports 'installed', not
    'ready'. The first inference performs full verification before loading.
    """
    if not directory.is_dir():
        raise DeploymentError(
            "Sorani NER v2 is not installed. Run python -m kurdish_nlp.ner.deployment install."
        )
    if directory.is_symlink() or any(p.is_symlink() for p in directory.rglob("*")):
        raise DeploymentError(
            "Deployment bundle must contain regular files, not symlinks."
        )
    try:
        if json.loads((directory / "deployment.json").read_text()) != _receipt():
            raise DeploymentError("Deployment receipt differs from the released model.")
        provenance = _provenance(directory / "provenance.json")
        expected = provenance["model_files"]
        model = directory / "model"
        actual = {
            p.relative_to(model).as_posix()
            for p in model.rglob("*")
            # Finder writes .DS_Store when somebody opens the folder. No loader reads it.
            if p.is_file() and p.name != ".DS_Store"
        }
        if actual != set(expected):
            raise DeploymentError("Deployment model files are missing or unexpected.")
        if verify_files:
            for name, digest in expected.items():
                if sha256(model / _safe_name(name)) != digest:
                    raise DeploymentError(
                        "Model file failed its provenance SHA-256 check."
                    )
        return provenance
    except (OSError, KeyError, json.JSONDecodeError) as error:
        raise DeploymentError("Deployment bundle is incomplete or invalid.") from error


def install(archive: Path, manifest: Path, destination: Path) -> dict:
    """Publish a new verified copy atomically; never overwrite an installation."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(
            "Use a new deployment directory; existing installations are immutable."
        )
    provenance = _provenance(manifest)
    if sha256(archive) != ARCHIVE_SHA256:
        raise DeploymentError("Export ZIP failed its pinned SHA-256 check.")
    # Do not install over, inside or around the source artifacts.
    for source in (archive, manifest):
        if source.resolve().is_relative_to(destination.resolve()):
            raise DeploymentError(
                "Deployment output must not contain the source artifacts."
            )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".ner-install-", dir=destination.parent
    ) as temporary:
        stage = Path(temporary) / "bundle"
        stage.mkdir()
        prefix = provenance["model_name"] + "/"
        expected = {
            prefix + _safe_name(n): d for n, d in provenance["model_files"].items()
        }
        with zipfile.ZipFile(archive) as stream:
            members = stream.infolist()
            if len(members) != len(expected) or {m.filename for m in members} != set(
                expected
            ):
                raise DeploymentError(
                    "Export ZIP has missing, duplicate or unexpected members."
                )
            for member in members:
                _safe_name(member.filename)
                if stat.S_ISLNK(member.external_attr >> 16) or member.is_dir():
                    raise DeploymentError(
                        "Export ZIP must contain regular model files."
                    )
                target = stage / "model" / member.filename.removeprefix(prefix)
                target.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                with stream.open(member) as source, target.open("xb") as output:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(block)
                        output.write(block)
                if digest.hexdigest() != expected[member.filename]:
                    raise DeploymentError(
                        "Export model file failed its manifest SHA-256 check."
                    )
        shutil.copyfile(manifest, stage / "provenance.json")
        (stage / "deployment.json").write_text(json.dumps(_receipt(), indent=2) + "\n")
        inspect_installation(stage, verify_files=True)
        if destination.exists():
            raise FileExistsError(
                "Deployment destination appeared during installation."
            )
        os.rename(stage, destination)
    return _receipt()


def check_runtime() -> None:
    if sys.version_info[:2] != (3, 12):
        raise DeploymentError("Sorani NER v2 inference requires Python 3.12.")
    for package, expected in RUNTIME.items():
        try:
            actual = importlib.metadata.version(package).split("+")[0]
        except importlib.metadata.PackageNotFoundError as error:
            raise DeploymentError(
                "NER inference dependencies are missing; install the pinned runtime."
            ) from error
        if actual != expected:
            raise DeploymentError(f"NER inference requires {package}=={expected}.")


def load_pipeline(directory: Path, *, device: str = "cpu"):
    """Load an already trained model, offline. Never call initialize/resume_training."""
    provenance = inspect_installation(directory, verify_files=True)
    check_runtime()
    import spacy
    import torch

    if device == "cpu":
        spacy.require_cpu()
    elif device == "mps":
        if platform.system() != "Darwin" or not torch.backends.mps.is_available():
            raise DeploymentError(
                "MPS is unavailable in this runtime; select the CPU device."
            )
        spacy.require_gpu()
    elif device == "cuda":
        if platform.system() != "Linux" or not torch.cuda.is_available():
            raise DeploymentError(
                "CUDA inference requires a Linux CUDA runtime; select CPU on Mac."
            )
        from thinc.api import set_gpu_allocator

        from .colab_dlpack import install_cupy_dlpack_compatibility

        spacy.require_gpu(0)
        set_gpu_allocator("pytorch")
        install_cupy_dlpack_compatibility()
    else:
        raise DeploymentError("NER device must be cpu, mps or cuda.")
    # The symbolic name cannot resolve to a local training path or remote base
    # weights. HFShim.from_bytes restores the embedded tokenizer/config/state.
    overrides = {
        "components.transformer.model.name": f"embedded://{ENCODER['repo_id']}@{ENCODER['revision']}",
        "components.transformer.model.mixed_precision": False,
        "components.transformer.model.tokenizer_config.local_files_only": True,
        "components.transformer.model.transformer_config.local_files_only": True,
        "paths.train": None,
        "paths.dev": None,
        "system.gpu_allocator": None,
        "training.gpu_allocator": None,
        "training.logger": {"@loggers": "spacy.ConsoleLogger.v1"},
    }
    nlp = spacy.load(directory / "model", config=overrides)
    if (
        nlp.pipe_names != ["transformer", "ner"]
        or sorted(nlp.get_pipe("ner").labels) != LABELS
    ):
        raise DeploymentError(
            "Loaded NER pipeline or labels differ from the released model."
        )
    transformer = nlp.get_pipe("transformer").model.transformer
    if transformer.config.model_type != "xlm-roberta":
        raise DeploymentError("Loaded encoder is not XLM-RoBERTa.")
    if next(transformer.parameters()).device.type != device:
        raise DeploymentError("Loaded encoder is on the wrong inference device.")
    nlp.meta["deployment"] = {
        "archive_sha256": ARCHIVE_SHA256,
        "run_id": provenance["run_id"],
        "best_update": provenance["best_update"],
        "training_finished_at_update": provenance["training_finished_at_update"],
        "dev_entity_f1": provenance["dev_entity_f1"],
        "test_entity_f1": provenance["test_entity_f1"],
        "encoder_revision": ENCODER["revision"],
        "device": device,
        "offset_unit": "unicode_code_points",
    }
    return nlp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    installer = commands.add_parser("install")
    installer.add_argument("--archive", type=Path, required=True)
    installer.add_argument("--manifest", type=Path, required=True)
    installer.add_argument("--destination", type=Path, required=True)
    for command in ("verify", "smoke"):
        child = commands.add_parser(command)
        child.add_argument("--model", type=Path, required=True)
        if command == "smoke":
            child.add_argument(
                "--device", choices=("cpu", "mps", "cuda"), default="cpu"
            )
    args = parser.parse_args()
    if args.command == "install":
        result = install(args.archive, args.manifest, args.destination)
    elif args.command == "verify":
        result = inspect_installation(args.model, verify_files=True)
    else:
        from .contract import entities_payload

        nlp = load_pipeline(args.model, device=args.device)
        result = entities_payload(nlp(SMOKE_TEXT), MODEL_ID, VERSION, LABELS)
        if not {("هەولێر", "LOC"), ("عێراق", "COUNTRY")} <= {
            (e["text"], e["label"]) for e in result["entities"]
        }:
            raise DeploymentError("The supplied inference smoke example did not match.")
        result["metadata"] = nlp.meta["deployment"]
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
