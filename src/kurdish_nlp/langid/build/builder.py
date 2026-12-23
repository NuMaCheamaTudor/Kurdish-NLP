"""End-to-end orchestration of a versioned, reproducible dataset build.

Data flow::

    verify sources, licenses, receipts, hashes, benchmark and review sidecars
      -> stream every source record (linkage-checked) into a SQLite work store,
         screening each one against the full protected benchmark
      -> global exact/loose duplicate clusters and sentence containment
      -> union-find global groups (source documents + duplicate links)
      -> giant-group detection
      -> group-slice sampling (scarce labels kept whole; caps elsewhere)
      -> near-duplicate similarity join over the sampled pool (grouped, flagged)
      -> greedy group-stratified train/dev/test assignment
      -> export canonical JSONL + extended provenance + audit sidecars
      -> independent output validation, manifest, lock comparison, atomic swap
"""

from __future__ import annotations

import json
import os
import platform
import resource
import shutil
import sqlite3
import sys
import tempfile
import time
from array import array
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import kurdish_nlp
from kurdish_nlp.langid.acquisition.importers.wikimedia_extract import script_flags
from kurdish_nlp.langid.acquisition.provenance import (
    ProvenanceRecord,
    validate_parallel_jsonl_linkage,
)
from kurdish_nlp.langid.acquisition.schemas import strict_json_loads
from kurdish_nlp.langid.build import audit as audit_module
from kurdish_nlp.langid.build.benchmark_guard import BenchmarkGuard, load_benchmark
from kurdish_nlp.langid.build.config import SPLIT_ORDER, BuildConfig, load_config
from kurdish_nlp.langid.build.deduplicate import (
    ClusterMember,
    decide_cluster,
    similarity_join,
)
from kurdish_nlp.langid.build.export import (
    MANIFEST_FILE,
    REPRODUCIBLE_FILES,
    RUN_FILE,
    compare_lock,
    hash_outputs,
    json_line,
    output_provenance,
    output_record,
    replace_directory,
    write_json,
    write_jsonl,
)
from kurdish_nlp.langid.build.grouping import (
    UnionFind,
    global_group_id,
    mix_key,
    stable_key,
)
from kurdish_nlp.langid.build.review import ReviewDecision, load_reviews, review_summary
from kurdish_nlp.langid.build.sampling import (
    Slice,
    rate_matched_count,
    select_slices,
    water_fill,
)
from kurdish_nlp.langid.build.sources import (
    SourceVerificationError,
    VerifiedSource,
    default_workers,
    file_sha256,
    is_denied_path,
    iter_source_records,
    validate_sidecar_schema,
    verify_source,
)
from kurdish_nlp.langid.build.splitting import SplitGroup, assign_splits
from kurdish_nlp.langid.build.store import WorkStore
from kurdish_nlp.langid.build.textkeys import (
    LOOSE_KEY_VERSION,
    loose_text,
    script_class,
    sentence_loose_forms,
    sha256_bytes,
    sha256_hex,
    shingles,
)
from kurdish_nlp.langid.dataset import DatasetRecord, validate_jsonl
from kurdish_nlp.langid.normalization import lexical_letter_count

ELIGIBLE, EXCLUDED, DUPLICATE = 0, 1, 2


class BuildError(ValueError):
    """Raised when a build cannot proceed or fails output validation."""


@dataclass(slots=True)
class BuildOptions:
    base_dir: Path = Path(".")
    dry_run: bool = False
    output_dir: str | None = None
    work_dir: str | None = None
    keep_work: bool = False
    write_lock: bool = False
    workers: int | None = None
    progress: Callable[[str], None] | None = None


def _peak_rss_bytes(who: int) -> int:
    value = resource.getrusage(who).ru_maxrss
    # Linux reports KiB, macOS reports bytes.
    return value if sys.platform == "darwin" else value * 1024


def _directory_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


class DatasetBuilder:
    def __init__(self, config_path: Path, options: BuildOptions) -> None:
        self.options = options
        self.base = options.base_dir.resolve()
        self.config_path = (
            config_path if config_path.is_absolute() else self.base / config_path
        )
        if not self.config_path.is_file():
            raise BuildError(f"build configuration not found: {config_path}")
        self.config: BuildConfig = load_config(self.config_path)
        self.config_file_sha256 = file_sha256(self.config_path)
        self.workers = options.workers or default_workers()
        self.timings: dict[str, float] = {}
        self.started = time.perf_counter()
        self.sources: list[VerifiedSource] = []
        self.guard: BenchmarkGuard | None = None
        self.benchmark_summaries: list[dict[str, Any]] = []
        self.reviews: dict[str, Any] = {}
        self.stats: dict[str, Any] = {}
        self.work_dir: Path | None = None
        self.store: WorkStore | None = None
        self.peak_work_bytes = 0

    # ------------------------------------------------------------------ utils
    def log(self, message: str) -> None:
        if self.options.progress is not None:
            elapsed = time.perf_counter() - self.started
            self.options.progress(f"[{elapsed:7.1f}s] {message}")

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        self.log(f"{name}: start")
        start = time.perf_counter()
        yield
        self.timings[name] = round(time.perf_counter() - start, 3)
        if self.store is not None:
            self.peak_work_bytes = max(self.peak_work_bytes, self.store.size_bytes())
        self.log(f"{name}: done in {self.timings[name]:.1f}s")

    def _resolve(self, path: str) -> Path:
        candidate = Path(path)
        return candidate if candidate.is_absolute() else self.base / candidate

    @property
    def output_dir(self) -> Path:
        return self._resolve(self.options.output_dir or self.config.output_directory)

    # ----------------------------------------------------------- verification
    def verify(self) -> dict[str, Any]:
        config = self.config
        with self.phase("verify"):
            self.sources = [
                verify_source(source, config, self.base) for source in config.sources
            ]
            records = []
            for benchmark in config.benchmarks:
                for reference in (
                    benchmark.records,
                    benchmark.provenance,
                    benchmark.benchmark_manifest,
                ):
                    if not is_denied_path(reference.path, config.denied_path_prefixes):
                        raise BuildError(
                            f"benchmark artifact {reference.path} is outside the deny-listed paths"
                        )
                loaded, summary = load_benchmark(benchmark, config, self.base)
                records.extend((benchmark.benchmark_id, record) for record in loaded)
                self.benchmark_summaries.append(summary)
            self.guard = BenchmarkGuard(records, config.benchmark_matching)
            review_paths = []
            for reference in config.review_sidecars:
                path = self._resolve(reference.path)
                if not path.is_file() or file_sha256(path) != reference.sha256:
                    raise BuildError(
                        f"review sidecar missing or changed: {reference.path}"
                    )
                review_paths.append(path)
            self.reviews = load_reviews(review_paths)
            output = self.output_dir.resolve()
            for source in self.sources:
                for path in (source.canonical_path, source.provenance_path):
                    if (
                        path.resolve().is_relative_to(output)
                        or output == path.resolve().parent
                    ):
                        raise BuildError(
                            "output directory must not contain or replace source exports"
                        )
            lock = self._read_lock()
            if (
                lock is not None
                and lock.get("config_sha256") != config.sha256
                and not self.options.write_lock
            ):
                raise BuildError(
                    "the configuration differs from the frozen lock for "
                    f"{config.dataset_name} {config.dataset_version}; bump dataset_version "
                    "and use a new lock file instead of silently changing a frozen release"
                )
        return {
            "dataset": config.dataset_name,
            "dataset_version": config.dataset_version,
            "config": self._relative(self.config_path),
            "config_sha256": config.sha256,
            "config_file_sha256": self.config_file_sha256,
            "profile": config.profile.value,
            "required_roles": [role.value for role in config.required_roles],
            "sources": [
                {
                    "family": source.family,
                    "manifests": source.manifest_paths,
                    "canonical": source.config.canonical.path,
                    "canonical_sha256": source.config.canonical.sha256,
                    "provenance": source.config.provenance.path,
                    "provenance_sha256": source.config.provenance.sha256,
                    "acquisition": source.acquisition,
                    "policy_allowed": {
                        source_id: {
                            role: item["allowed"] for role, item in roles.items()
                        }
                        for source_id, roles in source.policy.items()
                    },
                }
                for source in self.sources
            ],
            "protected_benchmarks": self.benchmark_summaries,
            "review_sidecars": len(self.reviews),
            "output_directory": self._relative(self.output_dir),
            "lock_file": self.config.lock_file,
            "lock_present": self._read_lock() is not None,
            "verification": "passed",
        }

    def _relative(self, path: Path) -> str:
        try:
            return str(path.resolve().relative_to(self.base))
        except ValueError:
            return str(path)

    def _read_lock(self) -> dict[str, Any] | None:
        path = self._resolve(self.config.lock_file)
        if not path.is_file():
            return None
        return strict_json_loads(path.read_text(encoding="utf-8"))

    # --------------------------------------------------------------- ingestion
    def ingest(self) -> None:
        config = self.config
        guard = self.guard
        assert guard is not None
        work_root = self._resolve(self.options.work_dir or config.work_directory)
        work_root.mkdir(parents=True, exist_ok=True)
        self.work_dir = Path(tempfile.mkdtemp(prefix="build-", dir=work_root))
        self.store = store = WorkStore(self.work_dir / "work.sqlite")
        store.connection.create_function("mix_key", 2, mix_key, deterministic=True)
        with self.phase("ingest"), ThreadPoolExecutor(max_workers=1) as background:
            schema_check = background.submit(
                lambda: [
                    validate_sidecar_schema(
                        source.provenance_path, workers=self.workers
                    )
                    for source in self.sources
                ]
            )
            line_counts: list[int] = []
            reviewed: set[str] = set()
            seed = config.seed
            matching = config.benchmark_matching
            min_tokens = config.sentence_containment_min_tokens
            for file_index, source in enumerate(self.sources):
                rows: list[tuple[Any, ...]] = []
                match_rows: list[tuple[Any, ...]] = []
                sentence_rows: list[tuple[str, bytes]] = []
                field = source.config.contributor_field
                count = 0
                for item in iter_source_records(source, config):
                    count += 1
                    record, sidecar = item.record, item.sidecar
                    source_id = sidecar["source_id"]
                    source_label = record.label.value
                    label = source_label
                    review = self.reviews.get(record.id)
                    reasons: list[str] = []
                    if review is not None:
                        reviewed.add(record.id)
                        if review.decision is ReviewDecision.RELABEL:
                            label = review.corrected_label
                        excluded = review.excluded_reason()
                        if excluded:
                            reasons.append(excluded)
                    text = record.text
                    folded = loose_text(text)
                    exact = sha256_bytes(text)
                    loose = sha256_bytes(folded) if folded else None
                    forms = sentence_loose_forms(text)
                    matches = guard.check(
                        exact=exact,
                        loose=loose,
                        folded=folded,
                        sentence_forms=forms,
                        candidate_shingles=shingles(folded, matching.shingle_size),
                    )
                    if matches:
                        reasons.append("benchmark_overlap")
                        match_rows.extend(
                            (
                                record.id,
                                m.benchmark_id,
                                m.benchmark_record_id,
                                m.match_type,
                                m.score,
                            )
                            for m in matches
                        )
                    reasons.extend(
                        source.record_license_reasons(source_id, record.license, config)
                    )
                    letters = lexical_letter_count(text)
                    if letters < config.min_letters:
                        reasons.append("below_min_letters")
                    if len(text) > config.max_characters:
                        reasons.append("above_max_characters")
                    variety = sidecar.get("language_variety")
                    admitted = config.admitted_varieties.get(label)
                    if (
                        admitted is not None
                        and variety is not None
                        and variety not in admitted
                    ):
                        reasons.append("variety_not_admitted")
                    if config.sentence_containment:
                        sentence_rows.extend(
                            (record.id, key)
                            for key, tokens in forms
                            if tokens >= min_tokens
                        )
                    rows.append(
                        (
                            record.id,
                            source.family,
                            source_id,
                            label,
                            source_label,
                            record.domain,
                            record.license,
                            record.document_id,
                            record.split,
                            sidecar.get("original_split"),
                            sidecar.get(field) if field else None,
                            variety,
                            script_class(text),
                            ",".join(script_flags(text, label)),
                            len(text),
                            len(text.split()),
                            letters,
                            exact,
                            loose,
                            folded.count(" ") + 1 if folded else 0,
                            file_index,
                            item.canonical_offset,
                            item.provenance_offset,
                            stable_key(seed, "record", record.id),
                            ",".join(dict.fromkeys(reasons)) or None,
                            review.status if review is not None else "unreviewed",
                        )
                    )
                    if len(rows) >= 20_000:
                        store.insert(rows)
                        rows.clear()
                        if match_rows:
                            store.insert_matches(match_rows)
                            match_rows.clear()
                        if sentence_rows:
                            store.insert_sentences(sentence_rows)
                            sentence_rows.clear()
                        if count % 200_000 == 0:
                            self.log(f"ingest: {source.family} {count} records")
                store.insert(rows)
                store.insert_matches(match_rows)
                store.insert_sentences(sentence_rows)
                line_counts.append(count)
                self.log(f"ingest: {source.family} complete with {count} records")
            schema_counts = schema_check.result()
            for source, lines, validated in zip(
                self.sources, line_counts, schema_counts, strict=True
            ):
                if lines != validated:
                    raise SourceVerificationError(
                        f"{source.family}: {validated} strictly valid sidecars for {lines} records"
                    )
            self.stats["review"] = review_summary(self.reviews, reviewed)
            self.stats["input_line_counts"] = {
                source.family: lines
                for source, lines in zip(self.sources, line_counts, strict=True)
            }
            self.n = store.finalize()

    # ------------------------------------------------- deduplication / grouping
    def deduplicate_and_group(self) -> None:
        config = self.config
        store = self.store
        assert store is not None
        n = self.n
        with self.phase("deduplicate_and_group"):
            status = bytearray(n)
            reasons: dict[int, tuple[str, ...]] = {}
            for ord_, value in store.query(
                "SELECT ord, ingest_reasons FROM records WHERE ingest_reasons IS NOT NULL"
            ):
                status[ord_] = EXCLUDED
                reasons[ord_] = tuple(value.split(","))
            uf = UnionFind(n)
            edge_unions: Counter[str] = Counter()
            previous_doc: str | None = None
            previous_ord = -1
            for ord_, doc in store.query(
                "SELECT ord, doc FROM records ORDER BY doc, ord"
            ):
                if doc == previous_doc and uf.union(previous_ord, ord_):
                    edge_unions["source_document"] += 1
                previous_doc, previous_ord = doc, ord_

            duplicate_of: dict[int, int] = {}
            clusters: list[dict[str, Any]] = []
            ambiguous_clusters: list[dict[str, Any]] = []
            cluster_stats: Counter[str] = Counter()
            members: list[tuple[Any, ...]] = []
            previous_key: bytes | None = None

            def finish(rows: list[tuple[Any, ...]]) -> None:
                if len(rows) < 2:
                    return
                for row in rows[1:]:
                    if uf.union(rows[0][0], row[0]):
                        edge_unions["duplicate_cluster"] += 1
                cluster_members = [
                    ClusterMember(
                        ord=row[0],
                        record_id=row[1],
                        family=row[2],
                        source_id=row[3],
                        label=row[4],
                        license=row[5],
                        exact=row[6],
                        eligible=status[row[0]] == ELIGIBLE,
                    )
                    for row in rows
                ]
                decision = decide_cluster(
                    cluster_members,
                    source_priority=config.canonical_source_priority,
                    license_priority=config.canonical_license_priority,
                )
                canonical_exact = next(
                    (row[6] for row in rows if row[0] == decision.canonical), None
                )
                for duplicate in decision.duplicates:
                    status[duplicate] = DUPLICATE
                    duplicate_of[duplicate] = decision.canonical  # type: ignore[assignment]
                for ambiguous in decision.ambiguous:
                    status[ambiguous] = EXCLUDED
                    reasons[ambiguous] = ("cross_label_ambiguous",)
                families = sorted({row[2] for row in rows})
                cluster_stats[f"clusters:{decision.kind}"] += 1
                cluster_stats[f"records:{decision.kind}"] += len(rows)
                if len(families) > 1:
                    cluster_stats[f"cross_source_clusters:{decision.kind}"] += 1
                for duplicate in decision.duplicates:
                    row = next(item for item in rows if item[0] == duplicate)
                    cluster_stats[
                        "duplicate_exact_normalized"
                        if row[6] == canonical_exact
                        else "duplicate_loose_variant"
                    ] += 1
                decisions = {}
                for row in rows:
                    if row[0] == decision.canonical and decision.kind == "same_label":
                        decisions[row[0]] = "canonical"
                    elif row[0] in duplicate_of:
                        decisions[row[0]] = "duplicate_of_canonical"
                    elif row[0] in decision.ambiguous:
                        decisions[row[0]] = "excluded_cross_label_ambiguous"
                    elif status[row[0]] == EXCLUDED:
                        decisions[row[0]] = "excluded_before_deduplication:" + ",".join(
                            reasons[row[0]]
                        )
                    else:
                        decisions[row[0]] = "sole_eligible_member"
                summary = {
                    "cluster_key": rows[0][7].hex(),
                    "kind": decision.kind,
                    "labels": sorted({row[4] for row in rows}),
                    "families": families,
                    "canonical_ord": decision.canonical
                    if decision.kind == "same_label"
                    else None,
                    "members": [
                        {
                            "ord": row[0],
                            "record_id": row[1],
                            "source_id": row[3],
                            "label": row[4],
                            "license": row[5],
                            "exact_sha256": row[6].hex(),
                            "source_split": row[8],
                            "source_document_id": row[9],
                            "decision": decisions[row[0]],
                        }
                        for row in rows
                    ],
                }
                clusters.append(summary)
                if decision.kind == "cross_label":
                    ambiguous_clusters.append(summary)

            for row in store.query(
                "SELECT ord, record_id, family, source_id, label, license, exact, loose,"
                " source_split, doc FROM records WHERE loose IS NOT NULL ORDER BY loose, ord"
            ):
                if row[7] != previous_key:
                    finish(members)
                    members = []
                    previous_key = row[7]
                members.append(row)
            finish(members)

            containment: list[tuple[int, int]] = []
            containment_stats: Counter[str] = Counter()
            if config.sentence_containment:
                for (
                    container,
                    contained,
                    left_label,
                    right_label,
                    left_family,
                    right_family,
                ) in store.query(
                    "SELECT c.ord, r.ord, c.label, r.label, c.family, r.family FROM sentences s"
                    " JOIN records c ON c.record_id = s.record_id"
                    " JOIN records r ON r.loose = s.sentence_key WHERE r.ord != c.ord"
                ):
                    containment.append((container, contained))
                    if uf.union(container, contained):
                        edge_unions["contained_sentence"] += 1
                    containment_stats["edges"] += 1
                    containment_stats["cross_label_edges"] += left_label != right_label
                    containment_stats["cross_source_edges"] += (
                        left_family != right_family
                    )
            self.base_roots = uf.roots()
            counts = array("I", bytes(4 * n))
            for ord_ in range(n):
                if status[ord_] == ELIGIBLE:
                    counts[self.base_roots[ord_]] += 1
            giant = sorted(
                root
                for root in range(n)
                if counts[root] >= config.giant_group_min_records
            )
            store.connection.execute(
                "CREATE TABLE base_groups (ord INTEGER PRIMARY KEY, root INTEGER NOT NULL, status INTEGER NOT NULL)"
            )
            store.connection.execute("BEGIN")
            store.connection.executemany(
                "INSERT INTO base_groups VALUES (?,?,?)",
                ((ord_, self.base_roots[ord_], status[ord_]) for ord_ in range(n)),
            )
            store.connection.execute("COMMIT")
            store.connection.execute(
                "CREATE INDEX base_groups_root ON base_groups(root)"
            )
            store.connection.execute("CREATE TABLE giant (root INTEGER PRIMARY KEY)")
            store.connection.executemany(
                "INSERT INTO giant VALUES (?)", ((root,) for root in giant)
            )
            self.status = status
            self.reasons = reasons
            self.duplicate_of = duplicate_of
            self.clusters = clusters
            self.ambiguous_clusters = ambiguous_clusters
            self.containment = containment
            self.uf = uf
            self.giant_roots = set(giant)
            self.eligible_group_sizes = counts
            self.stats["deduplication"] = dict(sorted(cluster_stats.items()))
            self.stats["containment"] = dict(sorted(containment_stats.items()))
            self.stats["base_union_edges"] = dict(sorted(edge_unions.items()))

    # ---------------------------------------------------------------- sampling
    def sample(self) -> None:
        config = self.config
        store = self.store
        assert store is not None
        with self.phase("sample"):
            selected = bytearray(self.n)
            method: dict[int, str] = {}
            report: dict[str, Any] = {}
            availability: dict[str, Counter[str]] = defaultdict(Counter)
            for label, source_id, count in store.query(
                "SELECT r.label, r.source_id, COUNT(*) FROM records r JOIN base_groups g ON g.ord = r.ord"
                " WHERE g.status = 0 GROUP BY r.label, r.source_id"
            ):
                availability[label][source_id] = count
            contributor_field = {
                source_id: source.config.contributor_field
                for source in self.sources
                for source_id in source.manifests
            }

            def mark(ords: list[int], how: str) -> None:
                for ord_ in ords:
                    selected[ord_] = 1
                    method[ord_] = how

            for label in config.labels:
                pool = availability.get(label, Counter())
                total = sum(pool.values())
                cap = config.per_label_cap[label]
                entry: dict[str, Any] = {
                    "eligible_by_source": dict(sorted(pool.items())),
                    "eligible_total": total,
                    "cap": cap,
                }
                if cap is None or total <= cap:
                    ords = [
                        row[0]
                        for row in store.query(
                            "SELECT r.ord FROM records r JOIN base_groups g ON g.ord = r.ord"
                            " WHERE r.label = ? AND g.status = 0 ORDER BY r.ord",
                            (label,),
                        )
                    ]
                    mark(ords, "all_eligible")
                    entry.update(
                        {
                            "mode": "keep_all_eligible",
                            "allocation": dict(sorted(pool.items())),
                            "selected_by_source": dict(sorted(pool.items())),
                            "selected_total": len(ords),
                        }
                    )
                    report[label] = entry
                    continue
                allocation = water_fill(cap, pool)
                entry.update(
                    {"mode": "capped", "allocation": allocation, "sources": {}}
                )
                salt = stable_key(config.seed, "group-order", label)
                for source_id in sorted(pool):
                    quota, available = allocation[source_id], pool[source_id]
                    source_entry: dict[str, Any] = {
                        "quota": quota,
                        "available": available,
                    }
                    if quota >= available:
                        ords = [
                            row[0]
                            for row in store.query(
                                "SELECT r.ord FROM records r JOIN base_groups g ON g.ord = r.ord"
                                " WHERE r.label = ? AND r.source_id = ? AND g.status = 0 ORDER BY r.ord",
                                (label, source_id),
                            )
                        ]
                        mark(ords, "all_eligible_source")
                        source_entry.update({"mode": "keep_all", "selected": len(ords)})
                        entry["sources"][source_id] = source_entry
                        continue
                    giant_taken: list[int] = []
                    giant_detail = []
                    for root, in_slice in list(
                        store.query(
                            "SELECT g.root, COUNT(*) FROM records r JOIN base_groups g ON g.ord = r.ord"
                            " WHERE r.label = ? AND r.source_id = ? AND g.status = 0"
                            " AND g.root IN (SELECT root FROM giant) GROUP BY g.root ORDER BY g.root",
                            (label, source_id),
                        )
                    ):
                        take = rate_matched_count(in_slice, quota, available)
                        members = [
                            row[0]
                            for row in store.query(
                                "SELECT r.ord FROM records r JOIN base_groups g ON g.ord = r.ord"
                                " WHERE r.label = ? AND r.source_id = ? AND g.status = 0 AND g.root = ?"
                                " ORDER BY r.rkey, r.ord LIMIT ?",
                                (label, source_id, root, take),
                            )
                        ]
                        giant_taken.extend(members)
                        giant_detail.append(
                            {
                                "root_ord": root,
                                "eligible_in_slice": in_slice,
                                "selected": len(members),
                            }
                        )
                    mark(giant_taken, "giant_rate_matched")
                    initial: Counter[str] = Counter()
                    if contributor_field.get(source_id) and giant_taken:
                        initial.update(
                            name
                            for (name,) in store.rows_for(
                                giant_taken, ("contributor",)
                            ).values()
                            if name is not None
                        )
                    share = config.max_contributor_share
                    contributor_cap = (
                        max(1, int(share * quota))
                        if share is not None and contributor_field.get(source_id)
                        else None
                    )

                    def slices(
                        label: str = label, source_id: str = source_id, salt: int = salt
                    ) -> Iterator[Slice]:
                        current: tuple[int, int] | None = None
                        ords: list[int] = []
                        names: list[str | None] = []
                        for ord_, root, name, key in store.query(
                            "SELECT r.ord, g.root, r.contributor, mix_key(root_record.rkey, ?) AS slice_key"
                            " FROM records r JOIN base_groups g ON g.ord = r.ord"
                            " JOIN records root_record ON root_record.ord = g.root"
                            " WHERE r.label = ? AND r.source_id = ? AND g.status = 0"
                            " AND g.root NOT IN (SELECT root FROM giant)"
                            " ORDER BY slice_key, g.root, r.rkey, r.ord",
                            (salt, label, source_id),
                        ):
                            if (key, root) != current:
                                if current is not None:
                                    yield Slice(current, tuple(ords), tuple(names))
                                current, ords, names = (key, root), [], []
                            ords.append(ord_)
                            names.append(name)
                        if current is not None:
                            yield Slice(current, tuple(ords), tuple(names))

                    selection = select_slices(
                        slices,
                        quota - len(giant_taken),
                        contributor_cap=contributor_cap,
                        initial_contributors=initial,
                    )
                    first_pass = set(selection.selected[: selection.pass1_records])
                    for ord_ in selection.selected:
                        selected[ord_] = 1
                        method[ord_] = (
                            "group_hash_order"
                            if ord_ in first_pass
                            else "group_hash_order_after_contributor_cap"
                        )
                    source_entry.update(
                        {
                            "mode": "group_slice_sample",
                            "rate": round(quota / available, 6),
                            "giant_groups": giant_detail,
                            "contributor_cap_records": contributor_cap,
                            "selected": len(giant_taken) + len(selection.selected),
                            **selection.to_dict(),
                        }
                    )
                    entry["sources"][source_id] = source_entry
                entry["selected_by_source"] = {
                    source_id: entry["sources"][source_id]["selected"]
                    for source_id in sorted(pool)
                }
                entry["selected_total"] = sum(entry["selected_by_source"].values())
                report[label] = entry
            self.selected = selected
            self.selection_method = method
            self.stats["sampling"] = report

    # ---------------------------------------------------------- near duplicates
    def _read_texts(self, ords: list[int]) -> dict[int, str]:
        store = self.store
        assert store is not None
        located = store.rows_for(ords, ("file_index", "canon_offset", "record_id"))
        texts: dict[int, str] = {}
        by_file: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
        for ord_, (file_index, offset, record_id) in located.items():
            by_file[file_index].append((offset, ord_, record_id))
        for file_index, items in by_file.items():
            with self.sources[file_index].canonical_path.open("rb") as handle:
                for offset, ord_, record_id in sorted(items):
                    handle.seek(offset)
                    value = json.loads(handle.readline())
                    if value["id"] != record_id:
                        raise BuildError(f"canonical offset mismatch for {record_id}")
                    texts[ord_] = value["text"]
        return texts

    def near_duplicates(self) -> None:
        config = self.config
        store = self.store
        assert store is not None
        with self.phase("near_duplicates"):
            pool = [ord_ for ord_ in range(self.n) if self.selected[ord_]]
            texts = self._read_texts(pool)
            pairs, join_stats = similarity_join(
                (
                    (ord_, shingles(loose_text(texts[ord_]), config.near_shingle_size))
                    for ord_ in pool
                ),
                config.near_jaccard_threshold,
            )
            attributes = store.rows_for(
                pool, ("record_id", "label", "source_id", "family")
            )
            edges: list[dict[str, Any]] = []
            flags: dict[int, set[str]] = defaultdict(set)
            counts: Counter[str] = Counter()
            containment = [
                (container, contained)
                for container, contained in self.containment
                if self.selected[container] and self.selected[contained]
            ]
            candidates = [
                (pair.left, pair.right, "char_ngram_jaccard", pair.jaccard)
                for pair in pairs
            ] + [
                (min(a, b), max(a, b), "contained_sentence", None)
                for a, b in sorted(set(containment))
            ]
            for left, right, kind, score in candidates:
                same_before = self.uf.find(left) == self.uf.find(right)
                self.uf.union(left, right)
                left_attr, right_attr = attributes[left], attributes[right]
                cross_label = left_attr[1] != right_attr[1]
                cross_source = left_attr[3] != right_attr[3]
                counts[f"{kind}:pairs"] += 1
                counts[f"{kind}:cross_label"] += cross_label
                counts[f"{kind}:cross_source"] += cross_source
                counts[f"{kind}:already_same_group"] += same_before
                if cross_label:
                    flags[left].add(f"cross_label_{kind}")
                    flags[right].add(f"cross_label_{kind}")
                edges.append(
                    {
                        "left_id": left_attr[0],
                        "right_id": right_attr[0],
                        "left_ord": left,
                        "right_ord": right,
                        "kind": kind,
                        "jaccard": score,
                        "labels": [left_attr[1], right_attr[1]],
                        "source_ids": [left_attr[2], right_attr[2]],
                        "cross_label": cross_label,
                        "cross_source": cross_source,
                        "already_same_group": same_before,
                        "action": "grouped_and_flagged" if cross_label else "grouped",
                    }
                )
            self.texts = texts
            self.near_edges = edges
            self.review_flags = flags
            self.stats["near_duplicates"] = {
                "method": "char_ngram_jaccard_prefix_filter_v1",
                "shingle_size": config.near_shingle_size,
                "jaccard_threshold": float(config.near_jaccard_threshold),
                "scope": "selected_records",
                "pool_records": len(pool),
                "join": join_stats,
                "counts": dict(sorted(counts.items())),
            }

    # ------------------------------------------------------------------ splits
    def assign(self) -> None:
        config = self.config
        store = self.store
        assert store is not None
        with self.phase("split"):
            pool = [ord_ for ord_ in range(self.n) if self.selected[ord_]]
            attributes = store.rows_for(
                pool,
                (
                    "record_id",
                    "label",
                    "source_id",
                    "variety",
                    "family",
                    "domain",
                    "license",
                    "doc",
                    "source_split",
                    "contributor",
                    "script",
                    "n_chars",
                    "n_tokens",
                    "flags",
                    "file_index",
                    "canon_offset",
                    "prov_offset",
                    "review",
                    "source_label",
                    "original_split",
                ),
            )
            members: dict[int, list[int]] = defaultdict(list)
            for ord_ in pool:
                members[self.uf.find(ord_)].append(ord_)
            root_ids = store.rows_for(members, ("record_id",))
            group_ids = {
                root: global_group_id(config.dataset_name, root_ids[root][0])
                for root in members
            }
            if len(set(group_ids.values())) != len(group_ids):
                raise BuildError("global group ID collision")
            column = {"label": 1, "source_id": 2, "variety": 3}
            groups: list[SplitGroup] = []
            forced: set[int] = set()
            for root, ords in members.items():
                strata = Counter(
                    tuple(
                        attributes[ord_][column[name]] or "-" for name in config.strata
                    )
                    for ord_ in ords
                )
                giant = any(self.base_roots[ord_] in self.giant_roots for ord_ in ords)
                if giant:
                    forced.add(root)
                groups.append(
                    SplitGroup(
                        group_ids[root],
                        tuple(sorted(strata.items())),
                        "train" if giant else None,
                    )
                )
            assignment, split_stats = assign_splits(
                groups, config.split_ratios, config.seed
            )
            self.attributes = attributes
            self.group_members = members
            self.group_ids = group_ids
            self.root_record_ids = {root: root_ids[root][0] for root in members}
            self.forced_roots = forced
            self.split_of = {
                ord_: assignment[group_ids[root]]
                for root, ords in members.items()
                for ord_ in ords
            }
            self.stats["splits"] = split_stats

    # ------------------------------------------------------------------ export
    def export(self) -> Path:
        config = self.config
        store = self.store
        assert store is not None
        output = self.output_dir
        staging = output.with_name(f".{output.name}.staging-{os.getpid()}")
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        self.staging = staging
        with self.phase("export"):
            by_split: dict[str, list[int]] = {split: [] for split in SPLIT_ORDER}
            for ord_ in sorted(self.split_of):
                by_split[self.split_of[ord_]].append(ord_)
            handles = {
                index: (
                    source.canonical_path.open("rb"),
                    source.provenance_path.open("rb"),
                )
                for index, source in enumerate(self.sources)
            }
            dropped = defaultdict(list)
            for duplicate, canonical in self.duplicate_of.items():
                dropped[canonical].append(duplicate)
            dropped_ids = store.rows_for(self.duplicate_of, ("record_id",))
            snapshot_for = {
                source_id: source.manifests[source_id].source_version
                if source.family == "parme"
                else None
                for source in self.sources
                for source_id in source.manifests
            }
            input_refs = {
                index: source.config.canonical.path
                for index, source in enumerate(self.sources)
            }
            canonical_sha = {
                index: source.config.canonical.sha256
                for index, source in enumerate(self.sources)
            }
            benchmark_ids = sorted(
                summary["benchmark_id"] for summary in self.benchmark_summaries
            )
            try:
                with (
                    (staging / "dataset.jsonl").open(
                        "w", encoding="utf-8", newline="\n"
                    ) as combined,
                    (staging / "provenance.jsonl").open(
                        "w", encoding="utf-8", newline="\n"
                    ) as provenance,
                ):
                    for split in SPLIT_ORDER:
                        with (staging / f"{split}.jsonl").open(
                            "w", encoding="utf-8", newline="\n"
                        ) as target:
                            for ord_ in by_split[split]:
                                attr = self.attributes[ord_]
                                canonical_handle, provenance_handle = handles[attr[14]]
                                canonical_handle.seek(attr[15])
                                source_record = DatasetRecord.from_mapping(
                                    strict_json_loads(
                                        canonical_handle.readline().decode("utf-8")
                                    )
                                )
                                provenance_handle.seek(attr[16])
                                original = ProvenanceRecord.from_mapping(
                                    strict_json_loads(
                                        provenance_handle.readline().decode("utf-8")
                                    )
                                )
                                if (
                                    source_record.id != attr[0]
                                    or original.canonical_record_id != attr[0]
                                ):
                                    raise BuildError(
                                        f"offset mismatch while exporting {attr[0]}"
                                    )
                                root = self.uf.find(ord_)
                                group_id = self.group_ids[root]
                                record = output_record(
                                    source_record,
                                    label=attr[1],
                                    group_id=group_id,
                                    split=split,
                                )
                                merged = sorted(
                                    dropped_ids[item][0]
                                    for item in dropped.get(ord_, ())
                                )
                                review = self.reviews.get(attr[0])
                                parameters = {
                                    "dataset": f"{config.dataset_name}@{config.dataset_version}",
                                    "config_sha256": config.sha256,
                                    "source_export": {
                                        "path": input_refs[attr[14]],
                                        "sha256": canonical_sha[attr[14]],
                                        "document_id": attr[7],
                                        "split": attr[8],
                                        "label": attr[18],
                                    },
                                    "review": review.to_dict()
                                    if review is not None
                                    else {"status": "unreviewed"},
                                    "deduplication": {
                                        "loose_key": LOOSE_KEY_VERSION,
                                        "role": "canonical" if merged else "unique",
                                        "merged_duplicate_record_ids": merged,
                                    },
                                    "grouping": {
                                        "global_group_id": group_id,
                                        "group_root_record_id": self.root_record_ids[
                                            root
                                        ],
                                        "giant_group": root in self.forced_roots,
                                    },
                                    "sampling": {"method": self.selection_method[ord_]},
                                    "split": {
                                        "strategy": "greedy_group_stratified_v1",
                                        "assigned": split,
                                    },
                                    "benchmark_guard": {
                                        "benchmarks": benchmark_ids,
                                        "matches": 0,
                                    },
                                    "quality_flags": sorted(
                                        {
                                            *filter(None, attr[13].split(",")),
                                            *self.review_flags.get(ord_, ()),
                                        }
                                    ),
                                }
                                sidecar = output_provenance(
                                    original,
                                    record=record,
                                    source_document_id=attr[7],
                                    source_snapshot=snapshot_for.get(
                                        original.source_id
                                    ),
                                    text_sha256=sha256_hex(record.text),
                                    parameters=parameters,
                                    input_reference=input_refs[attr[14]],
                                    output_reference=f"{split}.jsonl",
                                )
                                line = json_line(record.to_dict())
                                target.write(line)
                                combined.write(line)
                                provenance.write(json_line(sidecar.to_dict()))
            finally:
                for canonical_handle, provenance_handle in handles.values():
                    canonical_handle.close()
                    provenance_handle.close()
            self.by_split = by_split
            self._write_sidecar_outputs(staging)
        return staging

    def _write_sidecar_outputs(self, staging: Path) -> None:
        store = self.store
        assert store is not None
        canonical_ids = store.rows_for(
            [
                cluster["canonical_ord"]
                for cluster in self.clusters
                if cluster["canonical_ord"] is not None
            ],
            ("record_id",),
        )

        def cluster_row(cluster: dict[str, Any]) -> dict[str, Any]:
            return {
                "cluster_key": cluster["cluster_key"],
                "kind": cluster["kind"],
                "labels": cluster["labels"],
                "source_families": cluster["families"],
                "canonical_record_id": canonical_ids[cluster["canonical_ord"]][0]
                if cluster["canonical_ord"] is not None
                else None,
                "members": [
                    {key: value for key, value in member.items() if key != "ord"}
                    for member in cluster["members"]
                ],
            }

        write_jsonl(
            staging / "duplicates.jsonl",
            (
                cluster_row(cluster)
                for cluster in sorted(self.clusters, key=lambda c: c["cluster_key"])
            ),
        )
        ambiguous_ords = [
            member["ord"]
            for cluster in self.ambiguous_clusters
            for member in cluster["members"]
        ]
        ambiguous_texts = self._read_texts(ambiguous_ords)
        write_jsonl(
            staging / "ambiguous.jsonl",
            (
                {
                    **cluster_row(cluster),
                    "purpose": "candidate for a future ambiguity/abstention benchmark; never supervised data",
                    "texts": {
                        member["record_id"]: ambiguous_texts[member["ord"]]
                        for member in cluster["members"]
                    },
                }
                for cluster in sorted(
                    self.ambiguous_clusters, key=lambda c: c["cluster_key"]
                )
            ),
        )
        edges = sorted(
            self.near_edges, key=lambda e: (e["left_id"], e["right_id"], e["kind"])
        )
        split_of = self.split_of
        write_jsonl(
            staging / "near_duplicates.jsonl",
            (
                {
                    **{
                        key: value
                        for key, value in edge.items()
                        if key not in ("left_ord", "right_ord")
                    },
                    "final_splits": [
                        split_of[edge["left_ord"]],
                        split_of[edge["right_ord"]],
                    ],
                }
                for edge in edges
            ),
        )
        excluded = sorted(
            ord_ for ord_, value in enumerate(self.status) if value == EXCLUDED
        )
        matches: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for (
            record_id,
            benchmark_id,
            benchmark_record_id,
            match_type,
            score,
        ) in store.query(
            "SELECT record_id, benchmark_id, benchmark_record_id, match_type, score FROM benchmark_matches"
            " ORDER BY record_id, benchmark_id, benchmark_record_id"
        ):
            matches[record_id].append(
                {
                    "benchmark_id": benchmark_id,
                    "benchmark_record_id": benchmark_record_id,
                    "match_type": match_type,
                    "score": score,
                }
            )
        excluded_attr = store.rows_for(
            excluded, ("record_id", "source_id", "label", "source_split", "exact")
        )
        excluded_texts = self._read_texts(excluded)
        write_jsonl(
            staging / "quarantined.jsonl",
            (
                {
                    "record_id": excluded_attr[ord_][0],
                    "source_id": excluded_attr[ord_][1],
                    "label": excluded_attr[ord_][2],
                    "source_split": excluded_attr[ord_][3],
                    "reasons": list(self.reasons[ord_]),
                    "benchmark_matches": matches.get(excluded_attr[ord_][0], []),
                    "normalized_text_sha256": excluded_attr[ord_][4].hex(),
                    "text": excluded_texts[ord_],
                    "review_status": "unreviewed",
                }
                for ord_ in excluded
            ),
        )
        flagged = []
        for ord_ in sorted(self.split_of):
            attr = self.attributes[ord_]
            item_flags = sorted(
                {*filter(None, attr[13].split(",")), *self.review_flags.get(ord_, ())}
            )
            if item_flags:
                flagged.append(
                    {
                        "record_id": attr[0],
                        "label": attr[1],
                        "source_id": attr[2],
                        "split": split_of[ord_],
                        "flags": item_flags,
                        "review_status": attr[17],
                    }
                )
        write_jsonl(staging / "review_queue.jsonl", flagged)
        self.excluded = excluded
        self.benchmark_match_rows = matches

    # -------------------------------------------------------------- validation
    def validate(self, staging: Path) -> dict[str, Any]:
        config = self.config
        guard = self.guard
        assert guard is not None
        with self.phase("validate"):
            analyses = {}
            empty = [split for split in SPLIT_ORDER if not self.by_split[split]]
            if empty:
                raise BuildError(
                    f"splits {empty} received no records; strata are too small for the "
                    "configured ratios"
                )
            for split in SPLIT_ORDER:
                analysis = validate_jsonl(staging / f"{split}.jsonl")
                if set(analysis.split_distribution) != {split}:
                    raise BuildError(
                        f"{split}.jsonl contains records from another split"
                    )
                analyses[split] = analysis.record_count
            combined = validate_jsonl(staging / "dataset.jsonl")
            linked = validate_parallel_jsonl_linkage(
                staging / "dataset.jsonl", staging / "provenance.jsonl"
            )
            if linked != combined.record_count or linked != sum(analyses.values()):
                raise BuildError("output provenance linkage count mismatch")
            loose_splits: dict[bytes, set[str]] = defaultdict(set)
            doc_splits: dict[str, set[str]] = defaultdict(set)
            exported_ids: set[str] = set()
            label_counts: Counter[str] = Counter()
            benchmark_hits = 0
            with (staging / "dataset.jsonl").open(encoding="utf-8") as source:
                for line in source:
                    row = json.loads(line)
                    exported_ids.add(row["id"])
                    label_counts[row["label"]] += 1
                    folded = loose_text(row["text"])
                    loose_splits[sha256_bytes(folded)].add(row["split"])
                    benchmark_hits += bool(
                        guard.check(
                            exact=sha256_bytes(row["text"]),
                            loose=sha256_bytes(folded) if folded else None,
                            folded=folded,
                            sentence_forms=sentence_loose_forms(row["text"]),
                        )
                    )
                    if any(
                        row["id"].startswith(prefix)
                        for prefix in config.denied_record_id_prefixes
                    ):
                        raise BuildError(f"benchmark record exported: {row['id']}")
            for ord_, split in self.split_of.items():
                doc_splits[self.attributes[ord_][7]].add(split)
            near_cross = sum(
                self.split_of[edge["left_ord"]] != self.split_of[edge["right_ord"]]
                for edge in self.near_edges
            )
            checks = {
                "canonical_schema_valid": True,
                "split_files": analyses,
                "combined_records": combined.record_count,
                "exact_normalized_duplicates": len(combined.duplicate_texts),
                "exact_normalized_cross_split_leakage": len(
                    combined.text_split_leakage
                ),
                "global_group_cross_split_leakage": len(
                    combined.document_split_leakage
                ),
                "loose_key_cross_split_leakage": sum(
                    len(v) > 1 for v in loose_splits.values()
                ),
                "loose_key_duplicates": combined.record_count - len(loose_splits),
                "source_document_cross_split_leakage": sum(
                    len(v) > 1 for v in doc_splits.values()
                ),
                "near_duplicate_pairs_across_splits": near_cross,
                "benchmark_recheck_matches": benchmark_hits,
                "provenance_links_validated": linked,
                "non_selected_records_exported": len(
                    exported_ids - {self.attributes[o][0] for o in self.split_of}
                ),
                "sampling_caps_respected": all(
                    cap is None or label_counts[label] <= cap
                    for label, cap in config.per_label_cap.items()
                ),
                "denied_source_ids_exported": 0,
            }
            failures = [
                name
                for name in (
                    "exact_normalized_duplicates",
                    "exact_normalized_cross_split_leakage",
                    "global_group_cross_split_leakage",
                    "loose_key_cross_split_leakage",
                    "loose_key_duplicates",
                    "source_document_cross_split_leakage",
                    "near_duplicate_pairs_across_splits",
                    "benchmark_recheck_matches",
                    "non_selected_records_exported",
                )
                if checks[name]
            ]
            if not checks["sampling_caps_respected"]:
                failures.append("sampling_caps_respected")
            if failures:
                raise BuildError(f"output validation failed: {failures}: {checks}")
            self.stats["validation"] = checks
        return checks

    # ------------------------------------------------------------- reporting
    def write_reports(self, staging: Path) -> dict[str, Any]:
        with self.phase("audit"):
            report = audit_module.compile_audit(self)
            write_json(staging / "audit.json", report)
            (staging / "audit.txt").write_text(
                audit_module.render_text(report), encoding="utf-8", newline="\n"
            )
        return report

    def write_manifest(self, staging: Path, report: dict[str, Any]) -> dict[str, Any]:
        config = self.config
        outputs = hash_outputs(staging, REPRODUCIBLE_FILES)
        manifest = {
            "manifest_schema_version": 1,
            "dataset": config.dataset_name,
            "dataset_version": config.dataset_version,
            "release_date": config.release_date,
            "description": config.description,
            "config": {
                "path": self._relative(self.config_path),
                "sha256": config.sha256,
                "file_sha256": self.config_file_sha256,
                "canonicalization": "sha256 of sorted-key compact UTF-8 JSON",
            },
            "seed": config.seed,
            "labels": list(config.labels),
            "licensing_profile": config.profile.value,
            "source_manifests": {
                source_id: {
                    "path": source.manifest_paths[source_id],
                    "sha256": file_sha256(self.base / source.manifest_paths[source_id]),
                    "source_version": source.manifests[source_id].source_version,
                    "license": source.manifests[source_id].license.identifier.value,
                    "provenance_status": source.manifests[
                        source_id
                    ].provenance_status.value,
                }
                for source in self.sources
                for source_id in sorted(source.manifests)
            },
            "input_artifacts": {
                source.family: {
                    "canonical": source.config.canonical.to_dict(),
                    "provenance": source.config.provenance.to_dict(),
                    "importer_audit": source.config.importer_audit.to_dict(),
                    "records": self.stats["input_line_counts"][source.family],
                    "acquisition": source.acquisition,
                }
                for source in sorted(self.sources, key=lambda item: item.family)
            },
            "protected_benchmarks": self.benchmark_summaries,
            "outputs": outputs,
            "output_schema": {
                "canonical": "eight-field DatasetRecord JSONL (id, text, label, source, domain, document_id, license, split)",
                "document_id": "global leakage group ID; the source export group is kept in provenance",
                "provenance": "ProvenanceRecord JSONL aligned line-by-line with dataset.jsonl",
                "dataset.jsonl": "train.jsonl + dev.jsonl + test.jsonl concatenated in that order",
            },
            "counts": report["final_distribution"],
            "source_domain_distribution": report["source_domain_distribution"],
            "policies": report["policies"],
            "split_roles": config.raw["splits"]["roles"],
            "benchmark_exclusions": report["benchmark_protection"]["summary"],
            "license_obligations": report["licensing"]["obligations"],
            "review": report["review"],
            "known_limitations": report["limitations"],
            "software": {
                "kurdish_nlp": kurdish_nlp.__version__,
                "python": platform.python_version(),
                "python_implementation": platform.python_implementation(),
                "sqlite": sqlite3.sqlite_version,
                "platform": platform.system(),
                "machine": platform.machine(),
            },
            "build_timestamp": None,
            "build_timestamp_note": f"Run time metadata is recorded in {RUN_FILE}, excluded from reproducibility hashes.",
            "reproducible_files": list(REPRODUCIBLE_FILES),
        }
        write_json(staging / MANIFEST_FILE, manifest)
        return manifest

    def finalize(self, staging: Path, manifest: dict[str, Any]) -> dict[str, Any]:
        config = self.config
        lock_path = self._resolve(config.lock_file)
        lock = self._read_lock()
        current = {
            "lock_schema_version": 1,
            "dataset": config.dataset_name,
            "dataset_version": config.dataset_version,
            "config_sha256": config.sha256,
            "outputs": {
                name: value["sha256"] for name, value in manifest["outputs"].items()
            },
            "counts": manifest["counts"]["by_label_split"],
        }
        if lock is not None and not self.options.write_lock:
            problems = compare_lock(
                lock,
                current["outputs"],
                config.sha256,
            )
            lock_status = "matched" if not problems else "mismatch"
        else:
            problems = []
            lock_status = "written"
        run = {
            "build_timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "dataset": config.dataset_name,
            "dataset_version": config.dataset_version,
            "config_sha256": config.sha256,
            "lock_file": config.lock_file,
            "lock_status": lock_status,
            "lock_problems": problems,
            "timings_seconds": self.timings,
            "total_seconds": round(time.perf_counter() - self.started, 3),
            "peak_rss_bytes": {
                "main_process": _peak_rss_bytes(resource.RUSAGE_SELF),
                "largest_worker_process": _peak_rss_bytes(resource.RUSAGE_CHILDREN),
            },
            "work_store_peak_bytes": self.peak_work_bytes,
            "output_bytes": _directory_bytes(staging),
            "workers": self.workers,
        }
        write_json(staging / RUN_FILE, run)
        if problems:
            raise BuildError(
                f"build outputs differ from the frozen lock {config.lock_file}: {problems}; "
                f"inspect {self._relative(staging)}"
            )
        if lock_status == "written":
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            write_json(lock_path, current)
        replace_directory(staging, self.output_dir)
        return run

    def cleanup(self) -> None:
        if self.store is not None:
            self.store.close()
            self.store = None
        if self.work_dir is not None and not self.options.keep_work:
            shutil.rmtree(self.work_dir, ignore_errors=True)


def build_dataset(
    config_path: str | Path, options: BuildOptions | None = None
) -> dict[str, Any]:
    """Build (or with ``dry_run`` only verify) a configured dataset release."""

    options = options or BuildOptions()
    builder = DatasetBuilder(Path(config_path), options)
    plan = builder.verify()
    if options.dry_run:
        return {"dry_run": True, "plan": plan}
    staging: Path | None = None
    try:
        builder.ingest()
        builder.deduplicate_and_group()
        builder.sample()
        builder.near_duplicates()
        builder.assign()
        staging = builder.export()
        checks = builder.validate(staging)
        report = builder.write_reports(staging)
        manifest = builder.write_manifest(staging, report)
        run = builder.finalize(staging, manifest)
        staging = None
    finally:
        builder.cleanup()
        if staging is not None and staging.exists() and not options.keep_work:
            failed = staging.with_name(staging.name.replace("staging", "failed"))
            if failed.exists():
                shutil.rmtree(failed)
            os.replace(staging, failed)
    return {
        "dry_run": False,
        "plan": plan,
        "output_directory": builder._relative(builder.output_dir),
        "counts": report["final_distribution"]["by_label_split"],
        "validation": checks,
        "run": run,
        "outputs": manifest["outputs"],
    }


__all__ = ["BuildError", "BuildOptions", "DatasetBuilder", "build_dataset"]
