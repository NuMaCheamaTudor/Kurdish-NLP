"""Optional, versioned human-review sidecars.

Human review is postponed, so a normal build has no sidecars and every source
label is recorded as ``unreviewed``. When adjudications exist, they are supplied
as hash-pinned JSONL sidecars in the build configuration and applied during an
explicit, versioned rebuild. This module never invents a review decision and
never changes a label without a reviewer-supplied record.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from kurdish_nlp.langid.acquisition.schemas import (
    aware_timestamp,
    exact_fields,
    nonempty_string,
    strict_json_loads,
)
from kurdish_nlp.langid.schemas import TRAINABLE_LANGUAGE_CODES

REVIEW_SCHEMA_VERSION = 1
_VERSION = re.compile(r"[1-9][0-9]*(?:\.[0-9]+)*\Z")


class ReviewDecision(StrEnum):
    ACCEPT = "accept"
    RELABEL = "relabel"
    REJECT = "reject"
    QUARANTINE = "quarantine"


class QualityStatus(StrEnum):
    OK = "ok"
    LOW_QUALITY = "low_quality"
    MIXED_LANGUAGE = "mixed_language"
    NOT_LANGUAGE = "not_language"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True, slots=True)
class ReviewRecord:
    canonical_record_id: str
    review_version: str
    reviewer_id: str
    reviewed_at: str
    decision: ReviewDecision
    corrected_label: str | None
    quality_status: QualityStatus
    contamination_flags: tuple[str, ...]
    notes: str | None

    @classmethod
    def from_mapping(cls, value: Any) -> ReviewRecord:
        exact_fields(
            value,
            {
                "schema_version",
                "canonical_record_id",
                "review_version",
                "reviewer_id",
                "reviewed_at",
                "decision",
                "corrected_label",
                "quality_status",
                "contamination_flags",
                "notes",
            },
        )
        if value["schema_version"] != REVIEW_SCHEMA_VERSION:
            raise ValueError("unsupported review schema_version")
        version = nonempty_string(value["review_version"], "review_version")
        if not _VERSION.fullmatch(version):
            raise ValueError("review_version must be a numeric dotted version")
        decision = ReviewDecision(value["decision"])
        corrected = value["corrected_label"]
        if decision is ReviewDecision.RELABEL:
            if corrected not in {code.value for code in TRAINABLE_LANGUAGE_CODES}:
                raise ValueError("relabel decisions need a trainable corrected_label")
        elif corrected is not None:
            raise ValueError("corrected_label is only allowed for relabel decisions")
        flags = value["contamination_flags"]
        if not isinstance(flags, list) or any(
            not isinstance(flag, str) or not flag for flag in flags
        ):
            raise TypeError("contamination_flags must be an array of strings")
        notes = value["notes"]
        if notes is not None:
            nonempty_string(notes, "notes")
        return cls(
            canonical_record_id=nonempty_string(
                value["canonical_record_id"], "canonical_record_id"
            ),
            review_version=version,
            reviewer_id=nonempty_string(value["reviewer_id"], "reviewer_id"),
            reviewed_at=aware_timestamp(value["reviewed_at"], "reviewed_at"),
            decision=decision,
            corrected_label=corrected,
            quality_status=QualityStatus(value["quality_status"]),
            contamination_flags=tuple(sorted(set(flags))),
            notes=notes,
        )

    @property
    def status(self) -> str:
        return f"reviewed:{self.review_version}"

    def excluded_reason(self) -> str | None:
        if self.decision in {ReviewDecision.REJECT, ReviewDecision.QUARANTINE}:
            return f"human_review_{self.decision.value}"
        if self.contamination_flags:
            return "human_review_contamination"
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": REVIEW_SCHEMA_VERSION,
            "canonical_record_id": self.canonical_record_id,
            "review_version": self.review_version,
            "reviewer_id": self.reviewer_id,
            "reviewed_at": self.reviewed_at,
            "decision": self.decision.value,
            "corrected_label": self.corrected_label,
            "quality_status": self.quality_status.value,
            "contamination_flags": list(self.contamination_flags),
            "notes": self.notes,
        }


def load_reviews(paths: list[Path]) -> dict[str, ReviewRecord]:
    """Load sidecars; one decision per record across all supplied sidecars."""

    reviews: dict[str, ReviewRecord] = {}
    for path in paths:
        with path.open(encoding="utf-8") as source:
            for number, line in enumerate(source, 1):
                try:
                    record = ReviewRecord.from_mapping(strict_json_loads(line))
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"invalid review sidecar {path}:{number}: {error}"
                    ) from error
                if record.canonical_record_id in reviews:
                    raise ValueError(
                        f"duplicate review for {record.canonical_record_id} in {path}:{number}"
                    )
                reviews[record.canonical_record_id] = record
    return reviews


def review_summary(
    reviews: dict[str, ReviewRecord], applied: set[str]
) -> dict[str, Any]:
    missing = sorted(set(reviews) - applied)
    if missing:
        raise ValueError(f"review sidecars reference unknown record IDs: {missing[:5]}")
    by_decision: dict[str, int] = {}
    for record in reviews.values():
        by_decision[record.decision.value] = (
            by_decision.get(record.decision.value, 0) + 1
        )
    return {
        "review_records": len(reviews),
        "by_decision": dict(sorted(by_decision.items())),
        "versions": sorted({record.review_version for record in reviews.values()}),
    }
