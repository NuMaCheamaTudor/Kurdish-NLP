"""Best dependency tree for a matrix of arc scores (Chu and Liu; Edmonds)."""

from __future__ import annotations

import numpy as np

BARRED = -1e9


def _cycle(heads: np.ndarray) -> list[int] | None:
    """Nodes of one cycle, or None. ``heads[0]`` belongs to the root and is unused."""
    state = np.zeros(len(heads), int)  # 0 new, otherwise the walk that found it.
    state[0] = -1
    for start in range(1, len(heads)):
        node = start
        while state[node] == 0:
            state[node] = start
            node = heads[node]
        if state[node] == start:
            found, step = [node], heads[node]
            while step != node:
                found.append(step)
                step = heads[step]
            return found
    return None


def _arborescence(scores: np.ndarray) -> np.ndarray:
    """``scores[d, h]``: value of head h for node d. Node 0 is the root."""
    scores = scores.copy()
    np.fill_diagonal(scores, BARRED)
    heads = scores.argmax(1)
    heads[0] = 0
    cycle = _cycle(heads)
    if cycle is None:
        return heads
    inside = np.zeros(len(scores), bool)
    inside[cycle] = True
    outside = np.flatnonzero(~inside)
    # Contract the cycle to one node, the last of the smaller problem.
    size = len(outside)
    small = np.full((size + 1, size + 1), BARRED)
    small[:size, :size] = scores[np.ix_(outside, outside)]
    members = np.array(cycle)
    small[:size, size] = scores[np.ix_(outside, members)].max(1)
    out_from = members[scores[np.ix_(outside, members)].argmax(1)]
    gain = scores[np.ix_(members, outside)] - scores[members, heads[members]][:, None]
    small[size, :size] = gain.max(0)
    broken = members[gain.argmax(0)]
    found = _arborescence(small)
    for index, node in enumerate(outside):
        if node:
            head = found[index]
            heads[node] = out_from[index] if head == size else outside[head]
    entry = found[size]
    heads[broken[entry]] = outside[entry]
    return heads


def decode(scores: np.ndarray) -> list[int]:
    """Head of every word; ``scores[w, h]`` with h = 0 for the root.

    UD allows one word under the root. If the best tree has more, each word is
    tried as the only one, which is exact.
    """
    count = len(scores)
    full = np.full((count + 1, count + 1), BARRED)
    full[1:] = np.clip(scores, BARRED / 1e3, None)
    heads = _arborescence(full)
    if (heads[1:] == 0).sum() != 1:
        best = -np.inf
        for only in range(1, count + 1):
            trial = full.copy()
            trial[1:, 0] = BARRED
            trial[only, 0] = full[only, 0]
            found = _arborescence(trial)
            value = trial[np.arange(1, count + 1), found[1:]].sum()
            if value > best:
                best, heads = value, found
    return heads[1:].tolist()
