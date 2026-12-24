"""CRF baseline: tag repair, masked labels, and the test gate."""

import pytest

pytest.importorskip("pycrfsuite")
pytest.importorskip("sklearn")

from kurdish_nlp.multitask import crf


def test_repair_reads_orphan_inside_tags_as_beginnings():
    tags = ["I-PER", "I-PER", "O", "I-LOC", "B-PER", "I-LOC"]
    fixed, changes = crf.repair(tags)
    assert fixed == ["B-PER", "I-PER", "O", "B-LOC", "B-PER", "B-LOC"]
    assert changes == 3


def test_crf_learns_a_context_rule_and_never_sees_masked_labels(tmp_path):
    rows = [
        {"tokens": ["li", "Amed", "bû"], "labels": ["O", "B-LOC", None]},
        {"tokens": ["ew", "çû", "li", "Wan"], "labels": ["O", "O", "O", "B-LOC"]},
    ] * 10
    crf.fit(rows, 0.01, tmp_path / "m.crf")
    guess, repairs = crf.tag(
        tmp_path / "m.crf", [{"tokens": ["ew", "li", "Mûş"]}], True
    )
    assert guess == [["O", "O", "B-LOC"]] and repairs == 0


def test_test_split_needs_the_selection_lock(tmp_path):
    with pytest.raises(ValueError, match="selection lock"):
        crf.run(tmp_path, "kmr-ner", "test")
