"""Frozen evaluation data: FLEURS recordings and FLORES-200 translations.

    python -m kurdish_nlp.corpora fetch fleurs-en fleurs-ro flores-200
    python -m kurdish_nlp.speech.data build

FLEURS speakers read sentences of FLORES, so a recording also has a human Sorani and
Kurmanji translation. Every sentence of the FLEURS dev and test parts lies in FLORES
*devtest*. The Kurdish side of devtest is therefore opened only after the lock.

Nothing here is training data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
import tempfile
import unicodedata
from pathlib import Path

from kurdish_nlp.corpora.acquire import load_lock, source_path, verify_source
from kurdish_nlp.corpora.releases import encoded, release_dir, verify

from .audio import read_wav
from .segmenter import SAMPLE_RATE

SPEECH = "speech-fleurs-v1.0"
PARALLEL = "translation-flores200-v1.0"
AUDIO = Path("data/speech/audio")
CODES = {"en": "eng_Latn", "ro": "ron_Latn", "ckb": "ckb_Arab", "kmr": "kmr_Latn"}
PARTS = {"dev": "dev", "test": "devtest"}  # Our split names and those of FLORES.


def comparable(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold()
    return "".join(c for c in folded if c.isalnum())


def read_flores(archive: Path) -> dict[str, list[dict]]:
    """Aligned sentences in the published order; the line number is the identity."""
    result = {}
    with tarfile.open(archive) as tar:
        for split, part in PARTS.items():
            columns = {}
            for language, code in CODES.items():
                member = tar.extractfile(f"./flores200_dataset/{part}/{code}.{part}")
                assert member is not None
                columns[language] = member.read().decode("utf-8").splitlines()
            if len({len(c) for c in columns.values()}) != 1:
                raise ValueError(f"FLORES {part}: the languages are not aligned")
            result[split] = [
                {
                    "id": f"flores-{part}-{i}",
                    "line": i,
                    **dict(zip(columns, row, strict=True)),
                }
                for i, row in enumerate(zip(*columns.values(), strict=True))
            ]
    return result


def read_fleurs(
    folder: Path, language: str, split: str, lines: dict[str, int], audio: Path
) -> list[dict]:
    """Records of one part. Recordings are unpacked to ``audio`` and hashed."""
    table = {}
    for row in (folder / f"{split}.tsv").read_text("utf-8").split("\n"):
        if row:
            # Quotation marks belong to the text; this is not quoted CSV.
            number, file, raw, _, _, samples, gender = row.split("\t")
            table[file] = (int(number), raw, int(samples), gender.lower())
    audio.mkdir(parents=True, exist_ok=True)
    records = []
    with tarfile.open(folder / f"{split}.tar.gz") as tar:
        for member in tar:
            name = Path(member.name).name
            if not member.isfile() or name not in table:
                continue  # Only listed recordings, and only under their plain name.
            stream = tar.extractfile(member)
            assert stream is not None
            data = stream.read()
            number, raw, samples, gender = table.pop(name)
            if len(read_wav(data)) != samples:
                raise ValueError(f"{name}: length differs from the published table")
            (audio / name).write_bytes(data)
            records.append(
                {
                    "id": f"fleurs-{language}-{split}-{name.removesuffix('.wav')}",
                    "language": language,
                    "sentence": number,
                    "flores_line": lines[comparable(raw)],
                    "text": raw,
                    "samples": samples,
                    "gender": gender,
                    "audio": name,
                    "audio_sha256": hashlib.sha256(data).hexdigest(),
                }
            )
    if table:
        raise ValueError(f"{language} {split}: {len(table)} recordings are missing")
    return sorted(records, key=lambda r: r["id"])


def publish(
    root: Path, name: str, splits: dict, sources: list[str], notes: dict
) -> dict:
    """Same manifest and checks as the text releases in ``corpora/releases.py``."""
    output, lock = release_dir(root, name), load_lock(root)
    if output.exists():
        raise FileExistsError(f"{output} is immutable; publish a new version instead")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".build-", dir=output.parent) as temporary:
        stage = Path(temporary) / "release"
        stage.mkdir()
        for split, records in splits.items():
            lines = (json.dumps(r, ensure_ascii=False, sort_keys=True) for r in records)
            (stage / f"{split}.jsonl").write_text(
                "".join(f"{x}\n" for x in lines), "utf-8"
            )
        manifest = {
            "format": 1,
            "release": name,
            "notes": notes,
            "sources": {
                s: {k: v for k, v in lock["sources"][s].items() if k != "files"}
                | {
                    "files": {
                        n: f["sha256"] for n, f in lock["sources"][s]["files"].items()
                    }
                }
                for s in sources
            },
            "splits": {s: {"records": len(r)} for s, r in splits.items()},
            "files": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(stage.iterdir())
            },
        }
        manifest["content_sha256"] = hashlib.sha256(encoded(manifest)).hexdigest()
        (stage / "manifest.json").write_bytes(encoded(manifest))
        os.rename(stage, output)
    return manifest


def build(root: Path) -> dict[str, dict]:
    lock = load_lock(root)
    for source in ("flores-200", "fleurs-en", "fleurs-ro"):
        verify_source(root, source, lock)
    flores = read_flores(
        source_path(root, lock["sources"]["flores-200"], "flores200_dataset.tar.gz")
    )
    speech: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    seconds = {}
    for language in ("en", "ro"):
        lines = {comparable(r[language]): r["line"] for r in flores["test"]}
        folder = root / lock["sources"][f"fleurs-{language}"]["directory"]
        for split in ("dev", "test"):
            found = read_fleurs(
                folder, language, split, lines, root / AUDIO / language / split
            )
            speech[split] += found
            total = sum(r["samples"] for r in found) / SAMPLE_RATE
            seconds[f"{language}-{split}"] = {
                "recordings": len(found),
                "sentences": len({r["flores_line"] for r in found}),
                "seconds": round(total, 1),
                "female": sum(r["gender"] == "female" for r in found),
            }
    result = {}
    if not release_dir(root, PARALLEL).exists():
        notes = {
            "test": "FLORES devtest. Its Kurdish side is read only after the lock."
        }
        result[PARALLEL] = publish(
            root, PARALLEL, {"train": [], **flores}, ["flores-200"], notes
        )
    if not release_dir(root, SPEECH).exists():
        notes = {
            "parts": seconds,
            "flores_line": "Line of the sentence in FLORES devtest, for dev and test.",
        }
        result[SPEECH] = publish(
            root, SPEECH, speech, ["fleurs-en", "fleurs-ro"], notes
        )
    return result


def rows(root: Path, release: str, split: str) -> list[dict]:
    verify(root, release)
    text = (release_dir(root, release) / f"{split}.jsonl").read_text("utf-8")
    return [json.loads(line) for line in text.split("\n") if line]


def speech(root: Path, language: str, split: str) -> list[dict]:
    return [r for r in rows(root, SPEECH, split) if r["language"] == language]


def recording(root: Path, record: dict):
    """The samples of one record, after comparing the file with its registered hash."""
    split = record["id"].split("-")[2]
    path = root / AUDIO / record["language"] / split / record["audio"]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != record["audio_sha256"]:
        raise ValueError(f"{path} differs from the release")
    return read_wav(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if args.command == "build":
        done = build(args.root)
        print(json.dumps({n: m["content_sha256"] for n, m in done.items()}, indent=1))
        return
    for name in (SPEECH, PARALLEL):
        print(name, verify(args.root, name)["content_sha256"])
    for split in ("dev", "test"):
        for record in rows(args.root, SPEECH, split):
            recording(args.root, record)
    print("all recordings match")


if __name__ == "__main__":
    main()
