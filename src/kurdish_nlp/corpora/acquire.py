"""Fetch public corpora at pinned revisions and authenticate every byte.

Only files named in ``configs/corpora/sources.lock.json`` are ever downloaded.
Existing files are verified, never overwritten.

A source can state its ``access``: ``manual`` (its site asks for a browser, which
this project does not work around), ``restricted`` (its owners grant access on
request) or ``large`` (fetched only when it is named).
"""

from __future__ import annotations

import json
import shutil
import tempfile
import urllib.request
from pathlib import Path

from kurdish_nlp.ner.dataset import sha256


def load_lock(root: Path) -> dict:
    return json.loads((root / "configs/corpora/sources.lock.json").read_text("utf-8"))


def source_path(root: Path, source: dict, name: str) -> Path:
    path = root / source["directory"] / name
    if not path.resolve().is_relative_to((root / "data").resolve()):
        raise ValueError("Corpora must stay inside the ignored data directory")
    return path


def verify_source(root: Path, source_id: str, lock: dict | None = None) -> dict:
    source = (lock or load_lock(root))["sources"][source_id]
    for name, spec in source["files"].items():
        path = source_path(root, source, name)
        if not path.is_file():
            advice = (
                f"download it by hand from {spec['url']}"
                if source.get("access") == "manual"
                else f"run 'python -m kurdish_nlp.corpora fetch {source_id}'"
            )
            raise FileNotFoundError(f"{source_id}: missing {path}; {advice}")
        if sha256(path) != spec["sha256"]:
            raise ValueError(f"{source_id}: SHA-256 mismatch for {name}")
    return source


def defaults(lock: dict) -> list[str]:
    """Sources that a plain ``fetch`` can complete without anybody's help."""
    return [name for name, s in lock["sources"].items() if "access" not in s]


def fetch(root: Path, source_id: str, lock: dict | None = None, opener=None) -> dict:
    source = (lock or load_lock(root))["sources"][source_id]
    opener = opener or urllib.request.urlopen
    access = source.get("access")
    if access == "restricted":
        raise ValueError(f"{source_id}: request access at {source['citation']}")
    downloaded, present, missing = [], [], []
    for name, spec in source["files"].items():
        path = source_path(root, source, name)
        if path.is_file():
            if sha256(path) != spec["sha256"]:
                raise ValueError(f"Refusing to overwrite modified source file {path}")
            present.append(name)
            continue
        if access == "manual":
            missing.append(f"{path} from {spec['url']}")
            continue
        if not spec["url"].startswith("https://"):
            raise ValueError("Sources must be fetched over HTTPS")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".fetch-", dir=path.parent) as stage:
            temporary = Path(stage) / "download"
            with (
                opener(spec["url"], timeout=120) as response,
                temporary.open("wb") as stream,
            ):
                shutil.copyfileobj(response, stream, 1 << 20)
            if sha256(temporary) != spec["sha256"]:
                raise ValueError(f"Downloaded {name} does not match its pinned SHA-256")
            temporary.rename(path)
        downloaded.append(name)
    result = {"source": source_id, "downloaded": downloaded, "already_present": present}
    return result | ({"download_by_hand": missing} if missing else {})
