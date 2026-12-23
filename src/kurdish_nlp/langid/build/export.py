"""Deterministic output writing, provenance extension and release locking."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

from kurdish_nlp.langid.acquisition.provenance import ProvenanceRecord, Transformation
from kurdish_nlp.langid.build.config import canonical_json
from kurdish_nlp.langid.build.sources import file_sha256
from kurdish_nlp.langid.dataset import DatasetRecord

BUILD_TRANSFORMATION = "dataset_build"
BUILD_TRANSFORMATION_VERSION = "1"
SPLIT_FILES = ("train.jsonl", "dev.jsonl", "test.jsonl")
# Files whose bytes must be identical across rebuilds from identical inputs.
REPRODUCIBLE_FILES = (
    *SPLIT_FILES,
    "dataset.jsonl",
    "provenance.jsonl",
    "duplicates.jsonl",
    "near_duplicates.jsonl",
    "quarantined.jsonl",
    "ambiguous.jsonl",
    "review_queue.jsonl",
    "audit.json",
    "audit.txt",
)
# Run metadata (timestamps, runtime, memory) is deliberately kept apart.
RUN_FILE = "build_run.json"
MANIFEST_FILE = "manifest.json"


def json_line(value: Any) -> str:
    return canonical_json(value) + "\n"


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json_line(row))
            count += 1
    return count


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


def output_record(
    source: DatasetRecord, *, label: str, group_id: str, split: str
) -> DatasetRecord:
    """The canonical eight-field record with build-level group, split and label."""

    return DatasetRecord.from_mapping(
        {
            **source.to_dict(),
            "label": label,
            "document_id": group_id,
            "split": split,
        }
    )


def output_provenance(
    original: ProvenanceRecord,
    *,
    record: DatasetRecord,
    source_document_id: str,
    source_snapshot: str | None,
    text_sha256: str,
    parameters: dict[str, Any],
    input_reference: str,
    output_reference: str,
) -> ProvenanceRecord:
    """Extend a source sidecar with the build step; original lineage is kept.

    ``alignment_group_id`` must equal the exported ``document_id`` (the global
    group), so the source export's group is preserved in
    ``original_document_id`` when the source left it empty and, always, in the
    build transformation parameters.
    """

    enriched: list[str] = []
    original_document_id = original.original_document_id
    if original_document_id is None:
        original_document_id = source_document_id
        enriched.append("original_document_id")
    normalized = original.normalized_text_sha256
    if normalized is None:
        normalized = text_sha256
        enriched.append("normalized_text_sha256")
    snapshot = original.source_snapshot
    if snapshot is None and source_snapshot is not None:
        snapshot = source_snapshot
        enriched.append("source_snapshot")
    step = Transformation(
        BUILD_TRANSFORMATION,
        BUILD_TRANSFORMATION_VERSION,
        parameters={**parameters, "enriched_fields": enriched},
        input_reference=input_reference,
        output_reference=output_reference,
    )
    return replace(
        original,
        alignment_group_id=record.document_id,
        original_document_id=original_document_id,
        normalized_text_sha256=normalized,
        source_snapshot=snapshot,
        transformations=(*original.transformations, step),
    )


def hash_outputs(directory: Path, names: Iterable[str]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for name in names:
        path = directory / name
        lines = 0
        if name.endswith(".jsonl"):
            with path.open("rb") as source:
                lines = sum(1 for _ in source)
        result[name] = {
            "sha256": file_sha256(path),
            "bytes": path.stat().st_size,
            **({"records": lines} if name.endswith(".jsonl") else {}),
        }
    return result


def compare_lock(
    lock: dict[str, Any], outputs: dict[str, str], config_sha256: str
) -> list[str]:
    """Differences between a frozen lock and this build's ``name -> sha256`` map."""

    problems: list[str] = []
    if lock.get("config_sha256") != config_sha256:
        problems.append("config_sha256 differs from the frozen lock")
    frozen = lock.get("outputs", {})
    for name in sorted(set(frozen) | set(outputs)):
        if name not in frozen:
            problems.append(f"{name}: not present in the frozen lock")
        elif name not in outputs:
            problems.append(f"{name}: missing from this build")
        elif frozen[name] != outputs[name]:
            problems.append(f"{name}: sha256 differs from the frozen lock")
    return problems


def replace_directory(staging: Path, final: Path) -> None:
    """Swap a fully written staging directory into place."""

    final.parent.mkdir(parents=True, exist_ok=True)
    backup: Path | None = None
    if final.exists():
        backup = final.with_name(f".{final.name}.previous-{os.getpid()}")
        os.replace(final, backup)
    os.replace(staging, final)
    if backup is not None:
        shutil.rmtree(backup)
