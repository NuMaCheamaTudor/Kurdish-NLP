"""Punctuation is never part of a Sorani entity's edge; inner marks stay."""

import pytest

from kurdish_nlp.multitask.punctuation import analyse, clean


@pytest.mark.parametrize(
    ("tokens", "labels", "expected"),
    [
        (["a", "."], ["O", "B-POSITION"], ["O", "O"]),
        (["a", "،", "b"], ["B-LOC", "I-LOC", "O"], ["B-LOC", "O", "O"]),
        (["«", "a", "»"], ["B-ORG", "I-ORG", "I-ORG"], ["O", "B-ORG", "O"]),
        (["د", ".", "a"], ["B-PER", "I-PER", "I-PER"], ["B-PER", "I-PER", "I-PER"]),
        (["2026", "%"], ["B-DATE", "O"], ["B-DATE", "O"]),
        ([], [], []),
    ],
)
def test_clean_only_removes_punctuation_at_the_edges(tokens, labels, expected):
    assert clean(tokens, labels) == expected


def test_analysis_keeps_the_registered_score_next_to_the_new_one():
    rows = [{"tokens": ["a", "b", "."], "labels": ["B-PER", "O", "O"]}] * 3
    found = analyse(rows, [["B-PER", "O", "B-COUNTRY"]] * 3)
    assert found["labelled_punctuation"] == 3
    assert found["by_type"] == {"COUNTRY": 3}
    assert found["registered"] == pytest.approx(2 / 3)
    assert found["without_punctuation"] == 1.0
