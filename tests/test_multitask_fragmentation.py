import numpy as np
import pytest

from kurdish_nlp.multitask.fragmentation import standardized_gap, table


def test_gap_is_compared_at_equal_shares_of_known_words():
    # The neural system loses 0.5 on heavily split words, whatever their status;
    # unseen words are harder for both systems and are split more often.
    counts, seen, neural, control = [], [], [], []
    for known, size, words in ((1, 1, 80), (1, 4, 20), (0, 1, 20), (0, 4, 80)):
        base = 1.0 if known else 0.5
        for i in range(words):
            right = i < base * words
            counts.append(size)
            seen.append(bool(known))
            control.append(right)
            neural.append(right and (size == 1 or i % 2 == 0))
    rows = table(
        np.array(counts), np.array(seen), np.array([neural, neural]), np.array(control),
        np.ones(200, dtype=bool),
    )  # fmt: skip
    assert sum(r["words"] for r in rows) == 200
    gap = standardized_gap(rows)
    assert gap["one_or_two"] == pytest.approx(0.0)
    assert gap["three_or_more"] == pytest.approx(-(0.5 + 0.25) / 2)
