"""Hash manifests for finished research artifacts that Git does not store.

    python -m kurdish_nlp.integrity build  configs/integrity/completed-study-v1.json
    python -m kurdish_nlp.integrity verify configs/integrity/completed-study-v1.json [--hash]

A manifest is written once and never replaced. ``verify`` compares sizes, which
takes a second; with ``--hash`` it reads every byte again.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from kurdish_nlp.corpora.releases import encoded
from kurdish_nlp.ner.dataset import sha256

# Weights, predictions, results and the exact inputs of the completed study.
FROZEN = (
    "models",
    "artifacts/langid",
    "artifacts/models",
    "artifacts/multitask",
    "artifacts/ner",
    "data/corpora/releases",
    "data/langid/builds",
    "data/ner/builds",
    "data/ner/raw",
    "data/pos/external",
)
SKIP = {".DS_Store"}


def listing(root: Path, folders) -> list[Path]:
    return sorted(
        p
        for folder in folders
        for p in (root / folder).rglob("*")
        if p.is_file() and not p.is_symlink() and p.name not in SKIP
    )


def describe(root: Path, paths: list[Path], threads: int = 6) -> dict:
    with ThreadPoolExecutor(threads) as pool:
        digests = pool.map(sha256, paths)
        return {
            p.relative_to(root).as_posix(): {"bytes": p.stat().st_size, "sha256": d}
            for p, d in zip(paths, digests, strict=True)
        }


def build(root: Path, output: Path, folders=FROZEN) -> dict:
    if (root / output).exists():
        raise FileExistsError(f"{output} exists. A manifest is never replaced")
    files = describe(root, listing(root, folders))
    value = {
        "format": 1,
        "folders": list(folders),
        "total_files": len(files),
        "total_bytes": sum(f["bytes"] for f in files.values()),
        "files": files,
    }
    (root / output).parent.mkdir(parents=True, exist_ok=True)
    (root / output).write_bytes(encoded(value))
    return value


def verify(root: Path, manifest: Path, *, hashes: bool = False) -> dict:
    """Missing, changed and unlisted files. New files are reported, not refused."""
    frozen = json.loads((root / manifest).read_text("utf-8"))
    recorded = frozen["files"]
    present = {
        p.relative_to(root).as_posix(): p for p in listing(root, frozen["folders"])
    }
    known = sorted(set(recorded) & set(present))
    changed = [n for n in known if present[n].stat().st_size != recorded[n]["bytes"]]
    if hashes:
        actual = describe(root, [present[n] for n in known])
        changed = [n for n in known if actual[n] != recorded[n]]
    missing = sorted(set(recorded) - set(present))
    return {
        "files_checked": len(known),
        "content_hashed": hashes,
        "missing": missing,
        "changed": changed,
        "unlisted": sorted(set(present) - set(recorded)),
        "intact": not missing and not changed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--hash", action="store_true", help="read every byte again")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if args.command == "build":
        value = build(args.root, args.manifest)
        print(f"{value['total_files']} files, {value['total_bytes'] / 1e9:.1f} GB")
        return
    result = verify(args.root, args.manifest, hashes=args.hash)
    print(json.dumps(result, indent=1))
    raise SystemExit(0 if result["intact"] else 1)


if __name__ == "__main__":
    main()
