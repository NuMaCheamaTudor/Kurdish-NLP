"""Deterministic, group-preserving, source- and contributor-aware sampling.

The sampling unit is a *slice*: the eligible records of one global group with
one label from one source. Selecting a slice never selects records from another
group, and every selected record of a group later receives that group's single
split, so sampling cannot break group integrity. No record is ever duplicated
and no text is synthesized.

* Labels without a cap, or whose eligible pool fits under the cap, keep every
  eligible record (scarce-class protection).
* A capped label divides its cap across sources by max-min fairness.
* Within a source, slices are visited in a seeded hash order of their group and
  label; a slice that does not fit in the remaining quota is skipped.
* A soft contributor cap first defers slices that would push one contributor
  above its share; deferred slices are used only if the quota is otherwise
  unfilled.
* Giant groups contribute a rate-matched subsample: the same fraction of their
  records as the source's overall sampling rate, chosen by record hash order.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field


def water_fill(quota: int, availability: Mapping[str, int]) -> dict[str, int]:
    """Max-min fair integer allocation of ``quota`` across sources."""

    if quota < 0 or any(value < 0 for value in availability.values()):
        raise ValueError("quota and availability must be non-negative")
    order = sorted(availability, key=lambda name: (availability[name], name))
    remaining = quota
    allocation: dict[str, int] = {}
    for position, name in enumerate(order):
        left = len(order) - position
        share = remaining if left == 1 else remaining // left
        take = min(availability[name], share)
        allocation[name] = take
        remaining -= take
    return dict(sorted(allocation.items()))


def rate_matched_count(slice_size: int, allocated: int, available: int) -> int:
    """floor(slice_size * allocated / available), exactly."""

    if available <= 0:
        return 0
    return slice_size * allocated // available


@dataclass(frozen=True, slots=True)
class Slice:
    key: tuple[int, int]
    members: tuple[int, ...]
    contributors: tuple[str | None, ...]


@dataclass(slots=True)
class SliceSelection:
    selected: list[int] = field(default_factory=list)
    pass1_records: int = 0
    slices_pass1: int = 0
    slices_pass2: int = 0
    deferred_by_contributor_cap: int = 0
    skipped_too_large: int = 0
    contributor_counts: Counter[str] = field(default_factory=Counter)

    def to_dict(self) -> dict[str, int]:
        return {
            "records": len(self.selected),
            "slices_pass1": self.slices_pass1,
            "slices_pass2_after_contributor_cap": self.slices_pass2,
            "slices_deferred_by_contributor_cap": self.deferred_by_contributor_cap,
            "slices_skipped_larger_than_remaining_quota": self.skipped_too_large,
        }


def select_slices(
    slices: Callable[[], Iterable[Slice]],
    quota: int,
    *,
    contributor_cap: int | None,
    initial_contributors: Mapping[str, int] | None = None,
) -> SliceSelection:
    """Fill ``quota`` from slices in their given (seeded) order.

    ``slices`` is called once per pass so a disk-backed iterator can be re-read.
    ``initial_contributors`` counts records already chosen for the same quota
    (for example a giant group's subsample) toward the contributor cap.
    """

    if quota < 0:
        raise ValueError("quota must be non-negative")
    result = SliceSelection()
    result.contributor_counts.update(initial_contributors or {})
    remaining = quota
    chosen: set[tuple[int, int]] = set()

    def fits_contributors(item: Slice) -> bool:
        if contributor_cap is None:
            return True
        needed = Counter(name for name in item.contributors if name is not None)
        return all(
            result.contributor_counts[name] + count <= contributor_cap
            for name, count in needed.items()
        )

    def take(item: Slice) -> None:
        nonlocal remaining
        result.selected.extend(item.members)
        result.contributor_counts.update(
            name for name in item.contributors if name is not None
        )
        chosen.add(item.key)
        remaining -= len(item.members)

    for item in slices():
        if remaining == 0:
            break
        if len(item.members) > remaining:
            result.skipped_too_large += 1
            continue
        if not fits_contributors(item):
            result.deferred_by_contributor_cap += 1
            continue
        take(item)
        result.slices_pass1 += 1
    result.pass1_records = len(result.selected)
    if remaining and result.deferred_by_contributor_cap:
        for item in slices():
            if remaining == 0:
                break
            if item.key in chosen or len(item.members) > remaining:
                continue
            take(item)
            result.slices_pass2 += 1
    return result
