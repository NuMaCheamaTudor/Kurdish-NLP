"""Exact/loose duplicate decisions and a bounded near-duplicate similarity join.

Exact and loose duplicates are resolved as clusters of equal keys. A cluster with
one label keeps one deterministic canonical record and links every other member
to it; a cluster whose eligible members carry different labels is ambiguous and
is withheld from supervised data.

Near duplicates are found with an exact all-pairs Jaccard similarity join over
character n-gram sets, using the prefix and length filters of Bayardo et al.
(2007) / Chaudhuri et al. (2006). Under a global token order (rarest first),
two sets with Jaccard >= t must share a token within their prefixes of length
``|x| - ceil(t|x|) + 1``. Candidate generation therefore has no false negatives
*for the stated similarity definition*; it avoids quadratic comparison in
practice because prefixes consist of rare n-grams. It does not detect
paraphrase, re-ordering, transliteration or translation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True, slots=True)
class ClusterMember:
    ord: int
    record_id: str
    family: str
    source_id: str
    label: str
    license: str
    exact: bytes
    eligible: bool


@dataclass(frozen=True, slots=True)
class ClusterDecision:
    kind: str
    canonical: int | None
    duplicates: tuple[int, ...]
    ambiguous: tuple[int, ...]


def decide_cluster(
    members: Sequence[ClusterMember],
    *,
    source_priority: Sequence[str],
    license_priority: Sequence[str],
) -> ClusterDecision:
    """Resolve one equal-key cluster without depending on member order."""

    eligible = sorted(
        (member for member in members if member.eligible), key=lambda m: m.ord
    )
    labels = {member.label for member in eligible}
    if len(labels) > 1:
        return ClusterDecision("cross_label", None, (), tuple(m.ord for m in eligible))
    if len(eligible) < 2:
        kind = "single_eligible" if eligible else "no_eligible"
        canonical = eligible[0].ord if eligible else None
        return ClusterDecision(kind, canonical, (), ())
    source_rank = {name: index for index, name in enumerate(source_priority)}
    license_rank = {name: index for index, name in enumerate(license_priority)}
    winner = min(
        eligible,
        key=lambda member: (
            source_rank.get(member.family, len(source_rank)),
            license_rank.get(member.license, len(license_rank)),
            member.ord,
        ),
    )
    return ClusterDecision(
        "same_label",
        winner.ord,
        tuple(member.ord for member in eligible if member.ord != winner.ord),
        (),
    )


def _ceil_fraction(threshold: Fraction, size: int) -> int:
    return -(-threshold.numerator * size // threshold.denominator)


@dataclass(frozen=True, slots=True)
class SimilarPair:
    left: int
    right: int
    overlap: int
    union: int

    @property
    def jaccard(self) -> float:
        return round(self.overlap / self.union, 6)


def similarity_join(
    items: Iterable[tuple[int, Iterable[str]]], threshold: Fraction
) -> tuple[list[SimilarPair], dict[str, int]]:
    """All pairs with Jaccard >= ``threshold`` (exact), keyed by item identifier.

    Returns ``(pairs, stats)``. Pairs are ordered by ``(left, right)`` with
    ``left < right``. Items with an empty token set are ignored.
    """

    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    materialized = [(key, frozenset(tokens)) for key, tokens in items]
    frequency: Counter[str] = Counter()
    for _, tokens in materialized:
        frequency.update(tokens)
    # Global token order: rarest first, ties broken by the token itself.
    ranked_tokens = sorted((count, token) for token, count in frequency.items())
    vocabulary = {token: rank for rank, (_, token) in enumerate(ranked_tokens)}
    frequency.clear()
    ranked_tokens.clear()
    prepared = sorted(
        (
            (len(tokens), key, tuple(sorted(vocabulary[token] for token in tokens)))
            for key, tokens in materialized
            if tokens
        ),
        key=lambda item: (item[0], item[1]),
    )
    del materialized, vocabulary
    sets: list[frozenset[int]] = []
    sizes: list[int] = []
    keys: list[int] = []
    index: dict[int, list[int]] = defaultdict(list)
    pairs: list[SimilarPair] = []
    candidates_checked = 0
    for size, key, ordered in prepared:
        prefix = ordered[: size - _ceil_fraction(threshold, size) + 1]
        minimum = _ceil_fraction(threshold, size)
        candidates: set[int] = set()
        for token in prefix:
            for position in index.get(token, ()):
                if sizes[position] >= minimum:
                    candidates.add(position)
        token_set = frozenset(ordered)
        for position in sorted(candidates):
            candidates_checked += 1
            overlap = len(token_set & sets[position])
            union = size + sizes[position] - overlap
            if overlap * threshold.denominator >= threshold.numerator * union:
                left, right = sorted((key, keys[position]))
                pairs.append(SimilarPair(left, right, overlap, union))
        position = len(sets)
        sets.append(token_set)
        sizes.append(size)
        keys.append(key)
        for token in prefix:
            index[token].append(position)
    pairs.sort(key=lambda pair: (pair.left, pair.right))
    stats = {
        "items": len(prepared),
        "indexed_prefix_tokens": sum(len(values) for values in index.values()),
        "candidate_pairs_verified": candidates_checked,
        "pairs": len(pairs),
    }
    return pairs, stats
