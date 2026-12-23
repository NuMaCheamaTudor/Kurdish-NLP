"""Deterministic greedy group-level stratified split assignment.

Every final group receives exactly one split. Strata are tuples such as
``(label, source_id, variety)``. Groups with a forced split (giant groups go to
train) are placed first. The remaining groups are visited largest first, ties
broken by a seeded hash of the group ID, and each is placed in the split whose
resulting weighted fill ``sum_k c_k * (assigned_k + c_k) / target_k`` is
smallest. The result depends only on group IDs, group contents, ratios and the
seed - never on input order. Deviations from the target ratios caused by group
sizes are measured and reported, not hidden.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from kurdish_nlp.langid.build.config import SPLIT_ORDER
from kurdish_nlp.langid.build.grouping import stable_key

Stratum = tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SplitGroup:
    group_id: str
    strata: tuple[tuple[Stratum, int], ...]
    forced_split: str | None = None

    @property
    def size(self) -> int:
        return sum(count for _, count in self.strata)


def assign_splits(
    groups: Sequence[SplitGroup],
    ratios: Mapping[str, Fraction],
    seed: int,
) -> tuple[dict[str, str], dict[str, object]]:
    if set(ratios) != set(SPLIT_ORDER):
        raise ValueError("ratios must define train, dev and test")
    identifiers = [group.group_id for group in groups]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("group IDs must be unique")
    totals: Counter[Stratum] = Counter()
    for group in groups:
        if group.forced_split not in (None, *SPLIT_ORDER):
            raise ValueError(f"invalid forced split: {group.forced_split}")
        for stratum, count in group.strata:
            if count <= 0:
                raise ValueError("stratum counts must be positive")
            totals[stratum] += count
    targets = {
        split: {
            stratum: float(ratios[split]) * total for stratum, total in totals.items()
        }
        for split in SPLIT_ORDER
    }
    assigned: dict[str, Counter[Stratum]] = {split: Counter() for split in SPLIT_ORDER}
    result: dict[str, str] = {}

    def place(group: SplitGroup, split: str) -> None:
        result[group.group_id] = split
        for stratum, count in group.strata:
            assigned[split][stratum] += count

    forced = sorted((g for g in groups if g.forced_split), key=lambda g: g.group_id)
    free = sorted(
        (g for g in groups if not g.forced_split),
        key=lambda g: (
            -g.size,
            stable_key(seed, "split-order", g.group_id),
            g.group_id,
        ),
    )
    for group in forced:
        place(group, group.forced_split or "train")
    for group in free:
        strata = sorted(group.strata)

        def cost(split: str, strata: list[tuple[Stratum, int]] = strata) -> float:
            total = 0.0
            for stratum, count in strata:
                total += (
                    count * (assigned[split][stratum] + count) / targets[split][stratum]
                )
            return total

        best = min(
            SPLIT_ORDER, key=lambda split: (cost(split), SPLIT_ORDER.index(split))
        )
        place(group, best)

    deviation = {
        "|".join(stratum): {
            split: {
                "records": assigned[split][stratum],
                "target": round(targets[split][stratum], 3),
                "realized_ratio": round(assigned[split][stratum] / totals[stratum], 6),
            }
            for split in SPLIT_ORDER
        }
        for stratum in sorted(totals)
    }
    return result, {
        "groups": len(groups),
        "forced_groups": len(forced),
        "strata": deviation,
    }
