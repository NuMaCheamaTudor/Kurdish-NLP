"""Verification and streaming ingestion of validated source exports.

Before any record is read, each configured source is checked end to end:

1. reviewed manifests load and pass the importer's own identity checks;
2. the central licensing policy allows every required dataset role;
3. no manifest, artifact or record is on the benchmark deny-lists;
4. the acquisition receipt or pinned archive verifies offline;
5. canonical, provenance and importer-audit files match their pinned SHA-256,
   and the importer audit attests the same export hashes and snapshot.

Records are then streamed line by line from the canonical file and its aligned
provenance sidecar, with schema, linkage, source-snapshot, label and
normalization checks on every pair. Full provenance schema validation runs in
parallel worker processes over byte ranges of the sidecar file.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from kurdish_nlp.langid.acquisition.importers import parme, tatoeba, wikimedia
from kurdish_nlp.langid.acquisition.importers.wikimedia_acquire import verify_receipt
from kurdish_nlp.langid.acquisition.licenses import LicenseId, LicenseSpec
from kurdish_nlp.langid.acquisition.manifests import SourceManifest, load_manifest
from kurdish_nlp.langid.acquisition.policy import evaluate
from kurdish_nlp.langid.acquisition.provenance import ProvenanceRecord
from kurdish_nlp.langid.acquisition.schemas import strict_json_loads
from kurdish_nlp.langid.build.config import BuildConfig, SourceConfig
from kurdish_nlp.langid.build.textkeys import sha256_hex
from kurdish_nlp.langid.dataset import DatasetRecord
from kurdish_nlp.langid.normalization import normalize_text


class SourceVerificationError(ValueError):
    """Raised when a source fails a required verification step."""


_TATOEBA_LICENSES = frozenset(item.value for item in tatoeba.LICENSE_URLS)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def is_denied_path(path: str, prefixes: tuple[str, ...]) -> bool:
    normalized = path.rstrip("/") + "/"
    return any(normalized.startswith(prefix.rstrip("/") + "/") for prefix in prefixes)


@dataclass(slots=True)
class VerifiedSource:
    config: SourceConfig
    manifests: dict[str, SourceManifest]
    manifest_paths: dict[str, str]
    canonical_path: Path
    provenance_path: Path
    importer_audit: dict[str, Any]
    expected_source: dict[str, str]
    expected_labels: dict[str, frozenset[str]]
    acquisition: dict[str, Any]
    policy: dict[str, dict[str, Any]]
    license_cache: dict[tuple[str, str], tuple[str, ...]] = field(default_factory=dict)

    @property
    def family(self) -> str:
        return self.config.family

    def record_license_reasons(
        self, source_id: str, license_id: str, config: BuildConfig
    ) -> tuple[str, ...]:
        """Blocking policy reason codes for one record-level license (empty if allowed).

        A record may carry its source manifest's license. Tatoeba resolves
        licenses per sentence, so its reviewed per-sentence license presets are
        evaluated by substituting them into the source manifest, exactly as the
        importer does. Any other undeclared record license is blocked.
        """

        key = (source_id, license_id)
        if key in self.license_cache:
            return self.license_cache[key]
        manifest = self.manifests[source_id]
        spec: LicenseSpec | None = None
        if license_id == manifest.license.identifier.value:
            spec = manifest.license
        elif self.family == "tatoeba" and license_id in _TATOEBA_LICENSES:
            identifier = LicenseId(license_id)
            spec = LicenseSpec.for_identifier(
                identifier, tatoeba.LICENSE_URLS[identifier]
            )
        if spec is None:
            reasons: tuple[str, ...] = ("record_license_not_declared",)
        else:
            candidate = replace(manifest, license=spec)
            reasons = tuple(
                sorted(
                    {
                        f"license_{finding.code}"
                        for role in config.required_roles
                        for finding in evaluate(
                            candidate, role=role, profile=config.profile
                        ).reasons
                    }
                )
            )
        self.license_cache[key] = reasons
        return reasons


def _policy(manifest: SourceManifest, config: BuildConfig) -> dict[str, Any]:
    decisions = {
        role.value: evaluate(manifest, role=role, profile=config.profile)
        for role in config.required_roles
    }
    blocked = {
        role: [finding.code for finding in decision.reasons]
        for role, decision in decisions.items()
        if not decision.allowed
    }
    if blocked:
        raise SourceVerificationError(
            f"source {manifest.source_id} is not eligible under the "
            f"{config.profile.value} policy: {blocked}"
        )
    return {role: decision.to_dict() for role, decision in sorted(decisions.items())}


def _verify_artifact(base: Path, path: str, expected: str, what: str) -> Path:
    resolved = base / path
    if not resolved.is_file():
        raise SourceVerificationError(f"{what} not found: {path}")
    actual = file_sha256(resolved)
    if actual != expected:
        raise SourceVerificationError(
            f"{what} checksum mismatch for {path}: {actual} != {expected}"
        )
    return resolved


def _parme_acquisition(
    manifests: dict[str, SourceManifest], audit: dict[str, Any], raw_dir: Path
) -> tuple[dict[str, str], dict[str, frozenset[str]], dict[str, Any]]:
    if set(manifests) != {"parme"}:
        raise SourceVerificationError(
            "PARME source must use exactly the parme manifest"
        )
    manifest = manifests["parme"]
    archive = parme.archive_path(manifest, raw_dir)
    digest = parme.verify_archive(manifest, archive)
    if (
        audit.get("source_sha256") != digest
        or audit.get("source_version") != manifest.source_version
    ):
        raise SourceVerificationError(
            "PARME importer audit does not attest the pinned archive"
        )
    return (
        {"parme": f"parme:{manifest.source_version}"},
        {"parme": frozenset({"sdh"})},
        {
            "parme": {
                "type": "pinned_archive",
                "archive": archive.name,
                "archive_sha256": digest,
                "source_version": manifest.source_version,
                "retrieved_at": manifest.retrieved_at,
            }
        },
    )


def _tatoeba_acquisition(
    manifests: dict[str, SourceManifest], audit: dict[str, Any], raw_dir: Path
) -> tuple[dict[str, str], dict[str, frozenset[str]], dict[str, Any]]:
    if set(manifests) != {"tatoeba"}:
        raise SourceVerificationError(
            "Tatoeba source must use exactly the tatoeba manifest"
        )
    manifest = manifests["tatoeba"]
    tatoeba._check_manifest(manifest)
    receipt = tatoeba._receipt(raw_dir)
    if receipt.get("manifest_version") not in (None, manifest.manifest_version):
        raise SourceVerificationError(
            "Tatoeba receipt was created with another manifest version"
        )
    checksums = {name: receipt["files"][name]["sha256"] for name in tatoeba.FILES}
    if (
        audit.get("snapshot_id") != receipt["snapshot_id"]
        or audit.get("source_checksums") != checksums
    ):
        raise SourceVerificationError(
            "Tatoeba importer audit does not attest the receipted snapshot"
        )
    return (
        {"tatoeba": f"tatoeba:{receipt['snapshot_id']}"},
        {"tatoeba": frozenset(tatoeba.TARGETS)},
        {
            "tatoeba": {
                "type": "snapshot_receipt",
                "snapshot_id": receipt["snapshot_id"],
                "acquired_at": receipt.get("acquired_at"),
                "files": checksums,
            }
        },
    )


def _wikimedia_acquisition(
    manifests: dict[str, SourceManifest], audit: dict[str, Any], raw_dir: Path
) -> tuple[dict[str, str], dict[str, frozenset[str]], dict[str, Any]]:
    expected: dict[str, str] = {}
    labels: dict[str, frozenset[str]] = {}
    summary: dict[str, Any] = {}
    for source_id, manifest in sorted(manifests.items()):
        label = source_id.removeprefix("wikimedia-")
        if source_id == label or label not in wikimedia.PROJECTS:
            raise SourceVerificationError(f"unexpected Wikimedia manifest {source_id}")
        wikimedia._check_manifest(manifest, label)
        project = wikimedia.PROJECTS[label][0]
        receipt = verify_receipt(manifest, project, raw_dir)
        attested = audit.get("receipts", {}).get(label, {})
        if (
            attested.get("snapshot_id") != receipt["snapshot_id"]
            or attested.get("pages_sha256") != receipt["pages_sha256"]
        ):
            raise SourceVerificationError(
                f"Wikimedia importer audit does not attest the {project} receipt"
            )
        expected[source_id] = f"{source_id}:{receipt['snapshot_id']}"
        labels[source_id] = frozenset({label})
        summary[source_id] = {
            "type": "page_revision_receipt",
            "project": project,
            "method": receipt["method"],
            "snapshot_id": receipt["snapshot_id"],
            "pages_sha256": receipt["pages_sha256"],
            "pages": len(receipt["pages"]),
        }
    return expected, labels, summary


_ACQUISITION = {
    "parme": _parme_acquisition,
    "tatoeba": _tatoeba_acquisition,
    "wikimedia": _wikimedia_acquisition,
}


def verify_source(
    source: SourceConfig, config: BuildConfig, base: Path
) -> VerifiedSource:
    """Run every pre-build verification for one configured source family."""

    for path in (
        *source.manifests,
        source.canonical.path,
        source.provenance.path,
        source.importer_audit.path,
        source.raw_dir,
    ):
        if is_denied_path(path, config.denied_path_prefixes):
            raise SourceVerificationError(
                f"benchmark path cannot be a training source: {path}"
            )
    manifests: dict[str, SourceManifest] = {}
    manifest_paths: dict[str, str] = {}
    policy: dict[str, dict[str, Any]] = {}
    for reference in source.manifests:
        path = base / reference
        if not path.is_file():
            raise SourceVerificationError(f"source manifest not found: {reference}")
        manifest = load_manifest(path)
        if manifest.source_id in config.denied_source_ids:
            raise SourceVerificationError(
                f"protected benchmark source {manifest.source_id} cannot be a training source"
            )
        if manifest.source_id in manifests:
            raise SourceVerificationError(f"duplicate manifest {manifest.source_id}")
        if manifest.sidecar_reference not in (None, source.provenance.path):
            raise SourceVerificationError(
                f"{manifest.source_id} sidecar_reference does not match the configured provenance"
            )
        policy[manifest.source_id] = _policy(manifest, config)
        manifests[manifest.source_id] = manifest
        manifest_paths[manifest.source_id] = reference
    canonical = _verify_artifact(
        base, source.canonical.path, source.canonical.sha256, "canonical export"
    )
    provenance = _verify_artifact(
        base, source.provenance.path, source.provenance.sha256, "provenance sidecar"
    )
    audit_path = _verify_artifact(
        base, source.importer_audit.path, source.importer_audit.sha256, "importer audit"
    )
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if (
        audit.get("canonical_sha256") != source.canonical.sha256
        or audit.get("provenance_sha256") != source.provenance.sha256
    ):
        raise SourceVerificationError(
            f"{source.family} importer audit does not attest the pinned export hashes"
        )
    raw_dir = base / source.raw_dir
    if not raw_dir.is_dir():
        raise SourceVerificationError(
            f"acquisition directory not found: {source.raw_dir}"
        )
    expected, labels, acquisition = _ACQUISITION[source.family](
        manifests, audit, raw_dir
    )
    return VerifiedSource(
        config=source,
        manifests=manifests,
        manifest_paths=manifest_paths,
        canonical_path=canonical,
        provenance_path=provenance,
        importer_audit=audit,
        expected_source=expected,
        expected_labels=labels,
        acquisition=acquisition,
        policy=policy,
    )


@dataclass(frozen=True, slots=True)
class SourceRecord:
    record: DatasetRecord
    sidecar: dict[str, Any]
    canonical_offset: int
    provenance_offset: int


def iter_source_records(
    source: VerifiedSource, config: BuildConfig
) -> Iterator[SourceRecord]:
    """Stream linked record pairs, verifying every pair and both file hashes."""

    canonical_digest = hashlib.sha256()
    provenance_digest = hashlib.sha256()
    line_number = 0
    with (
        source.canonical_path.open("rb") as canonical,
        source.provenance_path.open("rb") as provenance,
    ):
        while True:
            canonical_offset = canonical.tell()
            provenance_offset = provenance.tell()
            canonical_line = canonical.readline()
            provenance_line = provenance.readline()
            if not canonical_line and not provenance_line:
                break
            line_number += 1
            if not canonical_line or not provenance_line:
                raise SourceVerificationError(
                    f"{source.family}: canonical/provenance length mismatch at line {line_number}"
                )
            canonical_digest.update(canonical_line)
            provenance_digest.update(provenance_line)
            where = f"{source.family} line {line_number}"
            try:
                record = DatasetRecord.from_mapping(
                    strict_json_loads(canonical_line.decode("utf-8"))
                )
                sidecar = json.loads(provenance_line)
            except (TypeError, ValueError) as error:
                raise SourceVerificationError(
                    f"{where}: invalid record: {error}"
                ) from error
            _check_pair(source, config, record, sidecar, where)
            yield SourceRecord(record, sidecar, canonical_offset, provenance_offset)
    if canonical_digest.hexdigest() != source.config.canonical.sha256:
        raise SourceVerificationError(
            f"{source.family} canonical export changed during the build"
        )
    if provenance_digest.hexdigest() != source.config.provenance.sha256:
        raise SourceVerificationError(
            f"{source.family} provenance sidecar changed during the build"
        )
    if line_number == 0:
        raise SourceVerificationError(f"{source.family} export is empty")


def _check_pair(
    source: VerifiedSource,
    config: BuildConfig,
    record: DatasetRecord,
    sidecar: Any,
    where: str,
) -> None:
    if not isinstance(sidecar, dict) or sidecar.get("canonical_record_id") != record.id:
        raise SourceVerificationError(
            f"{where}: provenance ID does not match {record.id}"
        )
    if any(record.id.startswith(prefix) for prefix in config.denied_record_id_prefixes):
        raise SourceVerificationError(
            f"{where}: benchmark record ID {record.id} in a training source"
        )
    source_id = sidecar.get("source_id")
    if source_id not in source.manifests:
        raise SourceVerificationError(
            f"{where}: source_id {source_id!r} has no verified manifest"
        )
    if (
        sidecar.get("acquisition_manifest_version")
        != source.manifests[source_id].manifest_version
    ):
        raise SourceVerificationError(f"{where}: acquisition manifest version mismatch")
    group = sidecar.get("alignment_group_id")
    if group is not None and group != record.document_id:
        raise SourceVerificationError(
            f"{where}: provenance group does not match document_id"
        )
    if record.source != source.expected_source[source_id]:
        raise SourceVerificationError(
            f"{where}: record source does not match the verified acquisition"
        )
    snapshot = sidecar.get("source_snapshot")
    if snapshot is not None and record.source != f"{source_id}:{snapshot}":
        raise SourceVerificationError(
            f"{where}: provenance snapshot does not match source"
        )
    if record.label.value not in source.expected_labels[source_id]:
        raise SourceVerificationError(
            f"{where}: label {record.label.value} not produced by {source_id}"
        )
    if normalize_text(record.text) != record.text:
        raise SourceVerificationError(f"{where}: canonical text is not normalized")
    expected_hash = sidecar.get("normalized_text_sha256")
    if expected_hash is not None and expected_hash != sha256_hex(record.text):
        raise SourceVerificationError(f"{where}: provenance text hash mismatch")


def _validate_sidecar_range(arguments: tuple[str, int, int]) -> tuple[int, str | None]:
    path, start, end = arguments
    count = 0
    with open(path, "rb") as source:
        if start:
            source.seek(start - 1)
            source.readline()
        while source.tell() < end:
            line = source.readline()
            if not line:
                break
            count += 1
            try:
                ProvenanceRecord.from_mapping(strict_json_loads(line.decode("utf-8")))
            except (TypeError, ValueError) as error:
                return count, f"byte range {start}-{end}, record {count}: {error}"
    return count, None


def validate_sidecar_schema(path: Path, *, workers: int) -> int:
    """Strictly validate every provenance row; return the number of rows."""

    size = path.stat().st_size
    chunks = max(1, min(64, size // (8 * 1024 * 1024) + 1))
    bounds = [size * index // chunks for index in range(chunks + 1)]
    tasks = [(str(path), bounds[index], bounds[index + 1]) for index in range(chunks)]
    if workers <= 1 or chunks == 1:
        results = [_validate_sidecar_range(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, chunks)) as pool:
            results = list(pool.map(_validate_sidecar_range, tasks))
    errors = [error for _, error in results if error]
    if errors:
        raise SourceVerificationError(
            f"invalid provenance sidecar {path.name}: {errors[0]}"
        )
    return sum(count for count, _ in results)


def default_workers() -> int:
    return max(1, min(6, (os.cpu_count() or 2) - 1))
