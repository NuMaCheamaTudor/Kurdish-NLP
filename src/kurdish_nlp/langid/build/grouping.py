"""Order-independent global grouping primitives.

Records are identified by ``ord``, their zero-based rank in byte-wise record-ID
order, so the representative of every connected component (its minimum ``ord``)
is the lexicographically smallest record ID regardless of input file order,
source order or union order.
"""

from __future__ import annotations

import hashlib
from array import array

_MASK64 = (1 << 64) - 1
_MASK63 = (1 << 63) - 1


class UnionFind:
    """Compact disjoint-set forest whose root is always the minimum member."""

    __slots__ = ("parent", "unions")

    def __init__(self, size: int) -> None:
        if size < 0 or size >= 2**32:
            raise ValueError("UnionFind size must fit in an unsigned 32-bit integer")
        self.parent = array("I", range(size))
        self.unions = 0

    def __len__(self) -> int:
        return len(self.parent)

    def find(self, node: int) -> int:
        parent = self.parent
        root = node
        while parent[root] != root:
            root = parent[root]
        while parent[node] != root:
            parent[node], node = root, parent[node]
        return root

    def union(self, left: int, right: int) -> bool:
        left_root, right_root = self.find(left), self.find(right)
        if left_root == right_root:
            return False
        if left_root < right_root:
            self.parent[right_root] = left_root
        else:
            self.parent[left_root] = right_root
        self.unions += 1
        return True

    def roots(self) -> array:
        """Fully compressed root of every node."""

        return array("I", (self.find(node) for node in range(len(self.parent))))


def stable_key(*parts: object) -> int:
    """Deterministic, process-independent 63-bit key (never Python ``hash``)."""

    payload = "\x1f".join(str(part) for part in parts).encode("utf-8")
    return (
        int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")
        & _MASK63
    )


def mix_key(base: int, salt: int) -> int:
    """SplitMix64 finalizer of ``base ^ salt``; a cheap keyed re-randomization."""

    value = ((base ^ salt) + 0x9E3779B97F4A7C15) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (value ^ (value >> 31)) & _MASK63


def global_group_id(dataset_name: str, root_record_id: str) -> str:
    digest = hashlib.sha256(root_record_id.encode("utf-8")).hexdigest()[:24]
    return f"{dataset_name}:group:{digest}"
