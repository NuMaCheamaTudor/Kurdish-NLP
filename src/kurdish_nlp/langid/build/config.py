"""Strict, versioned configuration for reproducible dataset builds.

Every experiment-relevant setting lives in the JSON configuration rather than in
code. The configuration hash is recorded in the build manifest and lock file, so
changing a sampling, grouping or split setting is traceable as a new build.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path, PurePosixPath
from typing import Any

from kurdish_nlp.langid.acquisition.schemas import (
    SHA256_PATTERN,
    DatasetRole,
    PolicyProfile,
    exact_fields,
    nonempty_string,
    strict_json_loads,
)
from kurdish_nlp.langid.dataset import VALID_SPLITS
from kurdish_nlp.langid.schemas import TRAINABLE_LANGUAGE_CODES

CONFIG_SCHEMA_VERSION = 1
SOURCE_FAMILIES = frozenset({"parme", "tatoeba", "wikimedia"})
CONTRIBUTOR_FIELDS = frozenset({"translator_id", "contributor_id"})
STRATA_FIELDS = ("label", "source_id", "variety")
SPLIT_ORDER = ("train", "dev", "test")
_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+\Z")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")
_NAME = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*\Z")


class BuildConfigError(ValueError):
    """Raised when a build configuration is malformed or unsafe."""


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _relative_path(value: Any, field: str) -> str:
    path = nonempty_string(value, field)
    pure = PurePosixPath(path)
    if pure.is_absolute() or ".." in pure.parts or "\\" in path:
        raise BuildConfigError(f"{field} must be a relative POSIX path without '..'")
    return path


def _fraction(value: Any, field: str, *, lower: float = 0.0) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BuildConfigError(f"{field} must be a number")
    fraction = Fraction(value).limit_denominator(10_000)
    if not lower < fraction <= 1:
        raise BuildConfigError(f"{field} must be in ({lower}, 1]")
    return fraction


def _positive_int(value: Any, field: str, *, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise BuildConfigError(f"{field} must be an integer >= {minimum}")
    return value


def _string_list(value: Any, field: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise BuildConfigError(f"{field} must be an array")
    items = tuple(nonempty_string(item, field) for item in value)
    if len(set(items)) != len(items):
        raise BuildConfigError(f"{field} must not contain duplicates")
    return items


@dataclass(frozen=True, slots=True)
class ArtifactRef:
    """A pinned input file: relative path plus expected SHA-256."""

    path: str
    sha256: str

    @classmethod
    def from_mapping(cls, value: Any, field: str) -> ArtifactRef:
        exact_fields(value, {"path", "sha256"})
        digest = value["sha256"]
        if not isinstance(digest, str) or not SHA256_PATTERN.fullmatch(digest):
            raise BuildConfigError(f"{field}.sha256 must be a lowercase SHA-256")
        return cls(_relative_path(value["path"], f"{field}.path"), digest)

    def to_dict(self) -> dict[str, str]:
        return {"path": self.path, "sha256": self.sha256}


@dataclass(frozen=True, slots=True)
class SourceConfig:
    family: str
    manifests: tuple[str, ...]
    canonical: ArtifactRef
    provenance: ArtifactRef
    importer_audit: ArtifactRef
    raw_dir: str
    contributor_field: str | None


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    benchmark_id: str
    manifests: tuple[str, ...]
    records: ArtifactRef
    provenance: ArtifactRef
    benchmark_manifest: ArtifactRef


@dataclass(frozen=True, slots=True)
class MatchingConfig:
    exact: bool
    loose: bool
    sentence_containment: bool
    shingle_size: int
    jaccard_threshold: Fraction
    containment_threshold: Fraction
    min_containment_shingles: int
    min_sentence_tokens: int


@dataclass(frozen=True, slots=True)
class BuildConfig:
    raw: dict[str, Any]
    sha256: str
    dataset_name: str
    dataset_version: str
    release_date: str
    description: str
    seed: int
    labels: tuple[str, ...]
    profile: PolicyProfile
    required_roles: tuple[DatasetRole, ...]
    sources: tuple[SourceConfig, ...]
    denied_source_ids: frozenset[str]
    denied_path_prefixes: tuple[str, ...]
    denied_record_id_prefixes: tuple[str, ...]
    benchmarks: tuple[BenchmarkConfig, ...]
    benchmark_matching: MatchingConfig
    min_letters: int
    max_characters: int
    admitted_varieties: dict[str, frozenset[str]]
    canonical_source_priority: tuple[str, ...]
    canonical_license_priority: tuple[str, ...]
    sentence_containment: bool
    sentence_containment_min_tokens: int
    near_shingle_size: int
    near_jaccard_threshold: Fraction
    giant_group_min_records: int
    per_label_cap: dict[str, int | None]
    max_contributor_share: Fraction | None
    split_ratios: dict[str, Fraction]
    strata: tuple[str, ...]
    review_sidecars: tuple[ArtifactRef, ...]
    output_directory: str
    work_directory: str
    lock_file: str

    def to_dict(self) -> dict[str, Any]:
        return self.raw


def _source(value: Any, index: int) -> SourceConfig:
    field = f"sources[{index}]"
    exact_fields(
        value,
        {
            "family",
            "manifests",
            "canonical",
            "provenance",
            "importer_audit",
            "acquisition",
            "contributor_field",
        },
    )
    family = nonempty_string(value["family"], f"{field}.family")
    if family not in SOURCE_FAMILIES:
        raise BuildConfigError(
            f"{field}.family must be one of {sorted(SOURCE_FAMILIES)}"
        )
    manifests = tuple(
        _relative_path(item, f"{field}.manifests")
        for item in _string_list(value["manifests"], f"{field}.manifests")
    )
    if not manifests:
        raise BuildConfigError(f"{field}.manifests must not be empty")
    exact_fields(value["acquisition"], {"raw_dir"})
    contributor = value["contributor_field"]
    if contributor is not None and contributor not in CONTRIBUTOR_FIELDS:
        raise BuildConfigError(
            f"{field}.contributor_field must be null or one of {sorted(CONTRIBUTOR_FIELDS)}"
        )
    return SourceConfig(
        family=family,
        manifests=manifests,
        canonical=ArtifactRef.from_mapping(value["canonical"], f"{field}.canonical"),
        provenance=ArtifactRef.from_mapping(value["provenance"], f"{field}.provenance"),
        importer_audit=ArtifactRef.from_mapping(
            value["importer_audit"], f"{field}.importer_audit"
        ),
        raw_dir=_relative_path(
            value["acquisition"]["raw_dir"], f"{field}.acquisition.raw_dir"
        ),
        contributor_field=contributor,
    )


def _benchmark(value: Any, index: int) -> BenchmarkConfig:
    field = f"benchmark_protection.benchmarks[{index}]"
    exact_fields(
        value,
        {"benchmark_id", "manifests", "records", "provenance", "benchmark_manifest"},
    )
    return BenchmarkConfig(
        benchmark_id=nonempty_string(value["benchmark_id"], f"{field}.benchmark_id"),
        manifests=tuple(
            _relative_path(item, f"{field}.manifests")
            for item in _string_list(value["manifests"], f"{field}.manifests")
        ),
        records=ArtifactRef.from_mapping(value["records"], f"{field}.records"),
        provenance=ArtifactRef.from_mapping(value["provenance"], f"{field}.provenance"),
        benchmark_manifest=ArtifactRef.from_mapping(
            value["benchmark_manifest"], f"{field}.benchmark_manifest"
        ),
    )


def _matching(value: Any) -> MatchingConfig:
    field = "benchmark_protection.matching"
    exact_fields(
        value,
        {
            "exact",
            "loose",
            "sentence_containment",
            "shingle_size",
            "jaccard_threshold",
            "containment_threshold",
            "min_containment_shingles",
            "min_sentence_tokens",
        },
    )
    for name in ("exact", "loose", "sentence_containment"):
        if not isinstance(value[name], bool):
            raise BuildConfigError(f"{field}.{name} must be a boolean")
    if not (value["exact"] and value["loose"]):
        raise BuildConfigError("benchmark exact and loose matching cannot be disabled")
    return MatchingConfig(
        exact=value["exact"],
        loose=value["loose"],
        sentence_containment=value["sentence_containment"],
        shingle_size=_positive_int(
            value["shingle_size"], f"{field}.shingle_size", minimum=2
        ),
        jaccard_threshold=_fraction(
            value["jaccard_threshold"], f"{field}.jaccard_threshold"
        ),
        containment_threshold=_fraction(
            value["containment_threshold"], f"{field}.containment_threshold"
        ),
        min_containment_shingles=_positive_int(
            value["min_containment_shingles"], f"{field}.min_containment_shingles"
        ),
        min_sentence_tokens=_positive_int(
            value["min_sentence_tokens"], f"{field}.min_sentence_tokens"
        ),
    )


def parse_config(value: Any) -> BuildConfig:
    """Validate a parsed configuration object and return typed settings."""

    exact_fields(
        value,
        {
            "schema_version",
            "dataset_name",
            "dataset_version",
            "release_date",
            "description",
            "seed",
            "labels",
            "licensing",
            "sources",
            "benchmark_protection",
            "text_policy",
            "variety_policy",
            "deduplication",
            "near_duplicates",
            "grouping",
            "sampling",
            "splits",
            "review",
            "outputs",
        },
    )
    if (
        value["schema_version"] != CONFIG_SCHEMA_VERSION
        or type(value["schema_version"]) is not int
    ):
        raise BuildConfigError(f"schema_version must be {CONFIG_SCHEMA_VERSION}")
    name = nonempty_string(value["dataset_name"], "dataset_name")
    if not _NAME.fullmatch(name):
        raise BuildConfigError("dataset_name must be lowercase kebab-case")
    version = nonempty_string(value["dataset_version"], "dataset_version")
    if not _VERSION.fullmatch(version):
        raise BuildConfigError("dataset_version must be semantic MAJOR.MINOR.PATCH")
    release_date = nonempty_string(value["release_date"], "release_date")
    if not _DATE.fullmatch(release_date):
        raise BuildConfigError("release_date must be YYYY-MM-DD")
    if type(value["seed"]) is not int:
        raise BuildConfigError("seed must be an integer")

    labels = _string_list(value["labels"], "labels")
    if set(labels) != {code.value for code in TRAINABLE_LANGUAGE_CODES}:
        raise BuildConfigError(
            "labels must be exactly the seven trainable codes; und is never a training class"
        )

    exact_fields(value["licensing"], {"profile", "required_roles"})
    try:
        profile = PolicyProfile(value["licensing"]["profile"])
        roles = tuple(
            DatasetRole(role)
            for role in _string_list(
                value["licensing"]["required_roles"], "required_roles"
            )
        )
    except ValueError as error:
        raise BuildConfigError(f"invalid licensing settings: {error}") from error
    if not {DatasetRole.TRAINING, DatasetRole.DEVELOPMENT, DatasetRole.TEST} <= set(
        roles
    ):
        raise BuildConfigError(
            "required_roles must include training, development and test"
        )

    if not isinstance(value["sources"], list) or not value["sources"]:
        raise BuildConfigError("sources must be a non-empty array")
    sources = tuple(_source(item, index) for index, item in enumerate(value["sources"]))
    families = [source.family for source in sources]
    if len(set(families)) != len(families):
        raise BuildConfigError("each source family may appear only once")

    protection = value["benchmark_protection"]
    exact_fields(
        protection,
        {
            "denied_source_ids",
            "denied_path_prefixes",
            "denied_record_id_prefixes",
            "benchmarks",
            "matching",
            "action",
        },
    )
    if protection["action"] != "quarantine":
        raise BuildConfigError("benchmark_protection.action must be quarantine")
    if not isinstance(protection["benchmarks"], list) or not protection["benchmarks"]:
        raise BuildConfigError("at least one protected benchmark is required")
    benchmarks = tuple(
        _benchmark(item, index) for index, item in enumerate(protection["benchmarks"])
    )
    denied_ids = frozenset(
        _string_list(protection["denied_source_ids"], "denied_source_ids")
    )
    denied_paths = tuple(
        _relative_path(item, "denied_path_prefixes")
        for item in _string_list(
            protection["denied_path_prefixes"], "denied_path_prefixes"
        )
    )
    denied_prefixes = _string_list(
        protection["denied_record_id_prefixes"], "denied_record_id_prefixes"
    )
    if not denied_ids or not denied_paths or not denied_prefixes:
        raise BuildConfigError("benchmark deny-lists must not be empty")

    text = value["text_policy"]
    exact_fields(text, {"min_letters", "max_characters", "require_normalized_input"})
    if text["require_normalized_input"] is not True:
        raise BuildConfigError("text_policy.require_normalized_input must be true")

    variety = value["variety_policy"]
    if not isinstance(variety, dict) or set(variety) - set(labels):
        raise BuildConfigError("variety_policy keys must be target labels")
    admitted: dict[str, frozenset[str]] = {}
    for label, entry in variety.items():
        exact_fields(entry, {"admitted_varieties", "not_admitted_note"})
        nonempty_string(
            entry["not_admitted_note"], f"variety_policy.{label}.not_admitted_note"
        )
        admitted[label] = frozenset(
            _string_list(entry["admitted_varieties"], f"variety_policy.{label}")
        )

    dedup = value["deduplication"]
    exact_fields(
        dedup,
        {
            "exact_key",
            "loose_key",
            "same_label_policy",
            "cross_label_policy",
            "canonical_source_priority",
            "canonical_license_priority",
            "sentence_containment",
            "sentence_containment_min_tokens",
        },
    )
    expected_dedup = {
        "exact_key": "normalize_text_v1",
        "loose_key": "nfkc_casefold_alnum_v1",
        "same_label_policy": "retain_one_canonical",
        "cross_label_policy": "exclude_to_ambiguity_pool",
    }
    for key, expected in expected_dedup.items():
        if dedup[key] != expected:
            raise BuildConfigError(f"deduplication.{key} must be {expected!r}")
    priority = _string_list(
        dedup["canonical_source_priority"], "canonical_source_priority"
    )
    if set(priority) != set(families):
        raise BuildConfigError(
            "canonical_source_priority must list every source family"
        )
    if not isinstance(dedup["sentence_containment"], bool):
        raise BuildConfigError("deduplication.sentence_containment must be a boolean")

    near = value["near_duplicates"]
    exact_fields(
        near,
        {
            "method",
            "shingle_size",
            "jaccard_threshold",
            "scope",
            "same_label_action",
            "cross_label_action",
        },
    )
    expected_near = {
        "method": "char_ngram_jaccard_prefix_filter_v1",
        "scope": "selected_records",
        "same_label_action": "group",
        "cross_label_action": "group_and_flag",
    }
    for key, expected in expected_near.items():
        if near[key] != expected:
            raise BuildConfigError(f"near_duplicates.{key} must be {expected!r}")

    grouping = value["grouping"]
    exact_fields(grouping, {"giant_group_min_records", "giant_group_policy"})
    if grouping["giant_group_policy"] != "train_only_rate_matched_subsample":
        raise BuildConfigError(
            "grouping.giant_group_policy must be train_only_rate_matched_subsample"
        )

    sampling = value["sampling"]
    exact_fields(
        sampling,
        {
            "unit",
            "per_label_cap",
            "source_allocation",
            "max_contributor_share",
            "contributor_cap_mode",
        },
    )
    if sampling["unit"] != "group_label_source_slice":
        raise BuildConfigError("sampling.unit must be group_label_source_slice")
    if sampling["source_allocation"] != "max_min_fair":
        raise BuildConfigError("sampling.source_allocation must be max_min_fair")
    if sampling["contributor_cap_mode"] != "soft_two_pass":
        raise BuildConfigError("sampling.contributor_cap_mode must be soft_two_pass")
    caps = sampling["per_label_cap"]
    if not isinstance(caps, dict) or set(caps) != set(labels):
        raise BuildConfigError("sampling.per_label_cap must name every label")
    per_label_cap = {
        label: None if cap is None else _positive_int(cap, f"per_label_cap.{label}")
        for label, cap in caps.items()
    }
    share = sampling["max_contributor_share"]

    splits = value["splits"]
    exact_fields(splits, {"ratios", "strategy", "strata", "roles"})
    if splits["strategy"] != "greedy_group_stratified_v1":
        raise BuildConfigError("splits.strategy must be greedy_group_stratified_v1")
    ratios = splits["ratios"]
    if not isinstance(ratios, dict) or set(ratios) != VALID_SPLITS:
        raise BuildConfigError("splits.ratios must define train, dev and test")
    split_ratios = {
        split: _fraction(ratios[split], f"splits.ratios.{split}")
        for split in SPLIT_ORDER
    }
    if sum(split_ratios.values()) != 1:
        raise BuildConfigError("split ratios must sum to exactly 1")
    strata = _string_list(splits["strata"], "splits.strata")
    if not strata or set(strata) - set(STRATA_FIELDS) or strata[0] != "label":
        raise BuildConfigError(
            f"splits.strata must start with label and use {STRATA_FIELDS}"
        )
    roles_map = splits["roles"]
    if not isinstance(roles_map, dict) or set(roles_map) != VALID_SPLITS:
        raise BuildConfigError("splits.roles must describe train, dev and test")
    for split, role in roles_map.items():
        nonempty_string(role, f"splits.roles.{split}")

    review = value["review"]
    exact_fields(review, {"sidecars", "default_status"})
    if review["default_status"] != "unreviewed":
        raise BuildConfigError("review.default_status must be unreviewed")
    if not isinstance(review["sidecars"], list):
        raise BuildConfigError("review.sidecars must be an array")
    sidecars = tuple(
        ArtifactRef.from_mapping(item, f"review.sidecars[{index}]")
        for index, item in enumerate(review["sidecars"])
    )

    outputs = value["outputs"]
    exact_fields(outputs, {"directory", "work_directory", "lock_file"})
    output_directory = _relative_path(outputs["directory"], "outputs.directory")
    for prefix in denied_paths:
        if (output_directory.rstrip("/") + "/").startswith(prefix.rstrip("/") + "/"):
            raise BuildConfigError(
                "outputs.directory must not be inside a benchmark path"
            )

    return BuildConfig(
        raw=value,
        sha256=hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest(),
        dataset_name=name,
        dataset_version=version,
        release_date=release_date,
        description=nonempty_string(value["description"], "description"),
        seed=value["seed"],
        labels=tuple(sorted(labels)),
        profile=profile,
        required_roles=roles,
        sources=sources,
        denied_source_ids=denied_ids,
        denied_path_prefixes=denied_paths,
        denied_record_id_prefixes=denied_prefixes,
        benchmarks=benchmarks,
        benchmark_matching=_matching(protection["matching"]),
        min_letters=_positive_int(text["min_letters"], "text_policy.min_letters"),
        max_characters=_positive_int(
            text["max_characters"], "text_policy.max_characters"
        ),
        admitted_varieties=admitted,
        canonical_source_priority=priority,
        canonical_license_priority=_string_list(
            dedup["canonical_license_priority"], "canonical_license_priority"
        ),
        sentence_containment=dedup["sentence_containment"],
        sentence_containment_min_tokens=_positive_int(
            dedup["sentence_containment_min_tokens"],
            "deduplication.sentence_containment_min_tokens",
        ),
        near_shingle_size=_positive_int(
            near["shingle_size"], "near_duplicates.shingle_size", minimum=2
        ),
        near_jaccard_threshold=_fraction(
            near["jaccard_threshold"], "near_duplicates.jaccard_threshold", lower=0.5
        ),
        giant_group_min_records=_positive_int(
            grouping["giant_group_min_records"],
            "grouping.giant_group_min_records",
            minimum=2,
        ),
        per_label_cap=per_label_cap,
        max_contributor_share=None
        if share is None
        else _fraction(share, "sampling.max_contributor_share"),
        split_ratios=split_ratios,
        strata=strata,
        review_sidecars=sidecars,
        output_directory=output_directory,
        work_directory=_relative_path(
            outputs["work_directory"], "outputs.work_directory"
        ),
        lock_file=_relative_path(outputs["lock_file"], "outputs.lock_file"),
    )


def load_config(path: str | Path) -> BuildConfig:
    """Load a configuration file, rejecting duplicate keys and NaN constants."""

    try:
        value = strict_json_loads(Path(path).read_text(encoding="utf-8"))
    except (TypeError, ValueError) as error:
        raise BuildConfigError(
            f"invalid build configuration {path}: {error}"
        ) from error
    try:
        return parse_config(value)
    except BuildConfigError:
        raise
    except (TypeError, ValueError) as error:
        raise BuildConfigError(
            f"invalid build configuration {path}: {error}"
        ) from error
