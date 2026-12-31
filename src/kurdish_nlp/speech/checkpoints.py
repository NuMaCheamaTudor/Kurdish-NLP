"""External checkpoints: where they come from, their license and their hashes.

    python -m kurdish_nlp.speech.checkpoints fetch [name ...]
    python -m kurdish_nlp.speech.checkpoints convert
    python -m kurdish_nlp.speech.checkpoints verify

Only files named in ``configs/speech/checkpoints.lock.json`` are downloaded. A file
is checked before it gets its final name, and an existing file is never replaced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

LOCK = Path("configs/speech/checkpoints.lock.json")
FOLDER = Path("models/speech")
REPO_ROOT = Path(__file__).resolve().parents[3]


class CheckpointError(ValueError):
    """A missing, changed or unregistered checkpoint. The message is safe to show."""


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_lock(root: Path = REPO_ROOT) -> dict:
    return json.loads((root / LOCK).read_text("utf-8"))


def entry(name: str, root: Path = REPO_ROOT, lock: dict | None = None) -> dict:
    lock = lock or load_lock(root)
    found = lock["checkpoints"].get(name) or lock["derived"].get(name)
    if found is None:
        raise CheckpointError(f"{name} is not a registered checkpoint.")
    return found


def directory(name: str, root: Path = REPO_ROOT) -> Path:
    return root / FOLDER / name


def missing(name: str, root: Path = REPO_ROOT, lock: dict | None = None) -> list[str]:
    """Files that are absent or have the wrong size. Cheap enough for a status page."""
    return [
        file
        for file, spec in entry(name, root, lock)["files"].items()
        if not (path := directory(name, root) / file).is_file()
        or path.stat().st_size != spec["bytes"]
    ]


def verify(name: str, root: Path = REPO_ROOT, lock: dict | None = None) -> Path:
    """The folder of a checkpoint after every byte was compared with the lock."""
    files = entry(name, root, lock)["files"]
    folder = directory(name, root)
    if absent := missing(name, root, lock):
        raise CheckpointError(
            f"{name} is not installed completely ({', '.join(absent)})."
        )
    for file, spec in files.items():
        if sha256(folder / file) != spec["sha256"]:
            raise CheckpointError(f"{name}: {file} differs from its registered hash.")
    return folder


def fetch(name: str, root: Path = REPO_ROOT, opener=urllib.request.urlopen) -> dict:
    lock = load_lock(root)
    if name not in lock["checkpoints"]:
        raise CheckpointError(f"{name} is not a registered download.")
    folder = directory(name, root)
    folder.mkdir(parents=True, exist_ok=True)
    result = {"checkpoint": name, "downloaded": [], "already_present": []}
    for file, spec in lock["checkpoints"][name]["files"].items():
        path = folder / file
        if path.is_file():
            if sha256(path) != spec["sha256"]:
                raise CheckpointError(f"Refusing to replace the changed file {path}")
            result["already_present"].append(file)
            continue
        if not spec["url"].startswith("https://"):
            raise CheckpointError("Checkpoints must be fetched over HTTPS")
        with tempfile.TemporaryDirectory(prefix=".fetch-", dir=folder) as stage:
            temporary = Path(stage) / "download"
            request = urllib.request.Request(
                spec["url"], headers={"User-Agent": "python-urllib"}
            )
            with (
                opener(request, timeout=120) as response,
                temporary.open("wb") as out,
            ):
                shutil.copyfileobj(response, out, 1 << 20)
            if sha256(temporary) != spec["sha256"]:
                raise CheckpointError(f"{name}: {file} does not match its pinned hash")
            temporary.rename(path)
        result["downloaded"].append(file)
    return result


def renamed(name: str) -> str | None:
    """A weight's name in ``nllb.Network``. Tied copies are left out."""
    if name.endswith("embed_tokens.weight") or name == "lm_head.weight":
        return None
    return name.removeprefix("model.")


def convert(name: str, root: Path = REPO_ROOT, *, pin: bool = False) -> dict:
    """Rewrite NLLB for ``nllb.py``. The same input and versions give the same bytes."""
    import mlx.core as mx
    import torch
    from mlx import nn
    from mlx.utils import tree_flatten

    from .nllb import Network, quantized

    lock = load_lock(root)
    recipe = lock["derived"][name]
    how = recipe["converter"]
    if mx.__version__ != how["version"]:
        raise CheckpointError(f"Convert with mlx {how['version']}")
    source = verify(recipe["derived_from"], root, lock)
    if sha256(root / how["outputs"]["file"]) != how["outputs"]["sha256"]:
        raise CheckpointError("The list of output subwords has changed")
    listed = json.loads((root / how["outputs"]["file"]).read_text("utf-8"))
    folder = directory(name, root)
    if folder.exists():
        raise CheckpointError(f"{folder} exists; delete it to convert again")
    state = torch.load(
        source / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True
    )
    original = json.loads((source / "config.json").read_text("utf-8"))
    # NLLB numbers its subwords one higher than SentencePiece and puts </s> at 2.
    kept = [2, *(piece + 1 for piece in listed["pieces"])]
    config = {
        "size": original["d_model"],
        "heads": original["encoder_attention_heads"],
        "inner": original["encoder_ffn_dim"],
        "layers": original["encoder_layers"],
        "inputs": original["vocab_size"],
        "outputs": len(kept),
        "bits": how["bits"],
    }
    half = {
        new: mx.array(value.to(torch.float16).numpy())
        for old, value in state.items()
        if (new := renamed(old))
    }
    half["kept"] = mx.array(kept, mx.int32)
    half["output.weight"] = half["shared.weight"][half["kept"]]
    network = Network(config)
    network.load_weights(list(half.items()))
    if config["bits"]:
        nn.quantize(
            network, group_size=64, bits=config["bits"], class_predicate=quantized
        )
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".convert-", dir=folder.parent) as stage:
        output = Path(stage) / "model"
        output.mkdir()
        weights = dict(sorted(tree_flatten(network.parameters())))
        mx.save_safetensors(str(output / "model.safetensors"), weights)
        (output / "config.json").write_text(
            json.dumps(config, indent=1) + "\n", "utf-8"
        )
        shutil.copy(source / "sentencepiece.bpe.model", output)
        files = {
            p.name: {"sha256": sha256(p), "bytes": p.stat().st_size}
            for p in sorted(output.iterdir())
        }
        if pin and not recipe["files"]:
            recipe["files"] = files
            text = json.dumps(lock, ensure_ascii=False, indent=2) + "\n"
            (root / LOCK).write_text(text, "utf-8")
        elif files != recipe["files"]:
            raise CheckpointError(f"{name}: the conversion gave other files")
        os.rename(output, folder)
    return {"checkpoint": name, "files": files}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch", "convert", "verify"))
    parser.add_argument("names", nargs="*", help="default: what the Studio needs")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--all", action="store_true", help="also benchmark variants")
    parser.add_argument("--pin", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    lock = load_lock(args.root)
    group = lock["derived"] if args.command == "convert" else lock["checkpoints"]
    if args.command == "verify":
        group = group | lock["derived"]
    names = args.names or [n for n, s in group.items() if args.all or s.get("studio")]
    for name in names:
        if args.command == "fetch":
            result = fetch(name, args.root)
        elif args.command == "convert":
            result = convert(name, args.root, pin=args.pin)
        else:
            result = {"checkpoint": name, "verified": str(verify(name, args.root))}
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    try:
        main()
    except (CheckpointError, OSError) as error:
        raise SystemExit(f"{type(error).__name__}: {error}") from error
