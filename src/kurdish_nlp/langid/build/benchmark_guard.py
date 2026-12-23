"""External-benchmark protection: deny-lists plus text-overlap quarantine.

Every candidate record from every source is checked against the *full* protected
benchmark (not only its strict slice) before any deduplication or sampling, so
the protection does not depend on which records happen to be sampled.

Matching layers, in order:

* ``exact_normalized`` - equal :func:`normalize_text` form;
* ``loose_normalized`` - equal NFKC/casefold/punctuation-insensitive form;
* ``contained_sentence`` / ``contained_in_benchmark`` - one sentence of at
  least ``min_sentence_tokens`` tokens in a multi-sentence text equals the
  other text (loose form);
* ``near_jaccard`` - character n-gram Jaccard similarity >= threshold;
* ``near_containment`` - at least a threshold share of a benchmark sentence's
  character n-grams occur in the candidate (benchmark sentences with enough
  n-grams only, to avoid matching short common phrases).

The near-duplicate layers are an exact computation of the stated similarity
definitions, not a guarantee against paraphrase, transliteration or other
semantic duplication.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Any

from kurdish_nlp.langid.acquisition.benchmark import (
    ExternalBenchmarkRecord,
    validate_benchmark,
)
from kurdish_nlp.langid.acquisition.manifests import load_manifest
from kurdish_nlp.langid.acquisition.policy import evaluate
from kurdish_nlp.langid.build.config import BenchmarkConfig, BuildConfig, MatchingConfig
from kurdish_nlp.langid.build.sources import file_sha256
from kurdish_nlp.langid.build.textkeys import (
    exact_key,
    loose_key,
    loose_text,
    sentence_loose_forms,
    shingles,
)


class BenchmarkProtectionError(ValueError):
    """Raised when benchmark inputs or deny-lists cannot be verified."""


@dataclass(frozen=True, slots=True)
class BenchmarkEntry:
    benchmark_id: str
    record_id: str
    expected_language: str
    strict_external: bool
    exact: bytes
    loose: bytes | None
    sentence_keys: tuple[bytes, ...]
    shingles: frozenset[str]


@dataclass(frozen=True, slots=True)
class BenchmarkMatch:
    benchmark_id: str
    benchmark_record_id: str
    match_type: str
    score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "benchmark_record_id": self.benchmark_record_id,
            "match_type": self.match_type,
            "score": self.score,
        }


def _verified(base: Path, path: str, expected: str, what: str) -> Path:
    resolved = base / path
    if not resolved.is_file():
        raise BenchmarkProtectionError(f"{what} not found: {path}")
    actual = file_sha256(resolved)
    if actual != expected:
        raise BenchmarkProtectionError(
            f"{what} checksum mismatch for {path}: {actual} != {expected}"
        )
    return resolved


def load_benchmark(
    benchmark: BenchmarkConfig, config: BuildConfig, base: Path
) -> tuple[list[ExternalBenchmarkRecord], dict[str, Any]]:
    """Verify one protected benchmark and return its complete record set."""

    records_path = _verified(
        base, benchmark.records.path, benchmark.records.sha256, "benchmark records"
    )
    provenance_path = _verified(
        base,
        benchmark.provenance.path,
        benchmark.provenance.sha256,
        "benchmark provenance",
    )
    manifest_path = _verified(
        base,
        benchmark.benchmark_manifest.path,
        benchmark.benchmark_manifest.sha256,
        "benchmark manifest",
    )
    counts = validate_benchmark(records_path, provenance_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output_hashes = manifest.get("output_hashes", {})
    for path, digest in (
        (records_path, benchmark.records.sha256),
        (provenance_path, benchmark.provenance.sha256),
    ):
        if output_hashes.get(path.name) != digest:
            raise BenchmarkProtectionError(
                f"benchmark manifest does not attest {path.name} with the pinned hash"
            )
    if manifest.get("record_count") != counts["records"]:
        raise BenchmarkProtectionError("benchmark manifest record count mismatch")
    if manifest.get("benchmark") != benchmark.benchmark_id:
        raise BenchmarkProtectionError("benchmark manifest identity mismatch")

    source_ids = []
    for reference in benchmark.manifests:
        source_manifest = load_manifest(base / reference)
        source_ids.append(source_manifest.source_id)
        if source_manifest.source_id not in config.denied_source_ids:
            raise BenchmarkProtectionError(
                f"benchmark source {source_manifest.source_id} is not deny-listed"
            )
        for role in config.required_roles:
            if evaluate(source_manifest, role=role, profile=config.profile).allowed:
                raise BenchmarkProtectionError(
                    f"benchmark source {source_manifest.source_id} must not permit {role.value}"
                )

    records: list[ExternalBenchmarkRecord] = []
    with records_path.open(encoding="utf-8") as source:
        for line in source:
            records.append(ExternalBenchmarkRecord.from_mapping(json.loads(line)))
    summary = {
        "benchmark_id": benchmark.benchmark_id,
        "records": len(records),
        "strict_external": counts["strict_external"],
        "by_language": dict(
            sorted(Counter(r.expected_language for r in records).items())
        ),
        "source_ids": sorted(source_ids),
        "records_sha256": benchmark.records.sha256,
        "provenance_sha256": benchmark.provenance.sha256,
        "benchmark_manifest_sha256": benchmark.benchmark_manifest.sha256,
    }
    return records, summary


class BenchmarkGuard:
    """In-memory index of protected benchmark text; checks one candidate at a time."""

    def __init__(
        self,
        records: list[tuple[str, ExternalBenchmarkRecord]],
        matching: MatchingConfig,
    ) -> None:
        self.matching = matching
        self.entries: list[BenchmarkEntry] = []
        self.exact: dict[bytes, list[int]] = defaultdict(list)
        self.loose: dict[bytes, list[int]] = defaultdict(list)
        self.sentences: dict[bytes, list[int]] = defaultdict(list)
        self.postings: dict[str, list[int]] = defaultdict(list)
        for benchmark_id, record in records:
            folded = loose_text(record.text)
            entry = BenchmarkEntry(
                benchmark_id=benchmark_id,
                record_id=record.id,
                expected_language=record.expected_language,
                strict_external=record.strict_external,
                exact=exact_key(record.text),
                loose=loose_key(record.text),
                sentence_keys=tuple(
                    key
                    for key, tokens in sentence_loose_forms(record.text)
                    if tokens >= matching.min_sentence_tokens
                ),
                shingles=shingles(folded, matching.shingle_size),
            )
            index = len(self.entries)
            self.entries.append(entry)
            self.exact[entry.exact].append(index)
            if entry.loose is not None:
                self.loose[entry.loose].append(index)
            for key in entry.sentence_keys:
                self.sentences[key].append(index)
            for item in entry.shingles:
                self.postings[item].append(index)
        self.union = frozenset(self.postings)
        threshold = matching.containment_threshold
        self._containment_floor = ceil(threshold * matching.min_containment_shingles)

    def __len__(self) -> int:
        return len(self.entries)

    def check(
        self,
        *,
        exact: bytes,
        loose: bytes | None,
        folded: str,
        sentence_forms: tuple[tuple[bytes, int], ...] = (),
        candidate_shingles: frozenset[str] | None = None,
    ) -> tuple[BenchmarkMatch, ...]:
        """All benchmark records matched by one candidate, in benchmark order.

        ``sentence_forms`` are the candidate's ``(loose key, token count)``
        sentences; containment evidence only counts sentences with at least
        ``min_sentence_tokens`` tokens, so interjections such as "Aha!" cannot
        link unrelated texts. Whole-text equality is length-independent.
        """
        found: dict[int, BenchmarkMatch] = {}

        def add(indices: list[int], kind: str, score: float | None = None) -> None:
            for index in indices:
                if index not in found:
                    entry = self.entries[index]
                    found[index] = BenchmarkMatch(
                        entry.benchmark_id, entry.record_id, kind, score
                    )

        add(self.exact.get(exact, []), "exact_normalized")
        if loose is not None:
            add(self.loose.get(loose, []), "loose_normalized")
            if self.matching.sentence_containment:
                add(self.sentences.get(loose, []), "contained_in_benchmark")
        if self.matching.sentence_containment:
            for key, tokens in sentence_forms:
                if tokens >= self.matching.min_sentence_tokens:
                    add(self.loose.get(key, []), "contained_sentence")
        own = (
            candidate_shingles
            if candidate_shingles is not None
            else shingles(folded, self.matching.shingle_size)
        )
        if own:
            shared = own & self.union
            jaccard = self.matching.jaccard_threshold
            needed = min(ceil(jaccard * len(own)), self._containment_floor)
            if shared and len(shared) >= needed:
                overlaps: Counter[int] = Counter()
                for item in shared:
                    overlaps.update(self.postings[item])
                containment = self.matching.containment_threshold
                for index, overlap in sorted(overlaps.items()):
                    if index in found:
                        continue
                    size = len(self.entries[index].shingles)
                    union = len(own) + size - overlap
                    if overlap * jaccard.denominator >= jaccard.numerator * union:
                        add([index], "near_jaccard", round(overlap / union, 6))
                    elif (
                        size >= self.matching.min_containment_shingles
                        and overlap * containment.denominator
                        >= containment.numerator * size
                    ):
                        add([index], "near_containment", round(overlap / size, 6))
        return tuple(found[index] for index in sorted(found))
