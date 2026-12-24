"""CRF baseline: tag repair, masked labels, and the test gate."""

import json
import sys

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


def test_locked_test_evaluation_chooses_its_penalty_on_dev_only(tmp_path, monkeypatch):
    """The scored labels are swapped on test, so tuning on them would be visible."""
    asked = []

    def rows(root, task, split, **options):
        asked.append(split)
        flip = {"NOUN": "VERB", "VERB": "NOUN"} if split == "test" else {}
        return [
            {
                "id": f"ud-kmr-{split}-{i}",
                "tokens": ["ez", "diçim"],
                "labels": [flip.get(x, x) for x in ("NOUN", "VERB")],
            }
            for i in range(8)
        ]

    monkeypatch.setattr(crf, "records", rows)
    lock = tmp_path / crf.LOCK
    lock.parent.mkdir(parents=True)
    lock.write_text("{}")
    for split in ("dev", "test"):
        monkeypatch.setattr(
            sys, "argv", ["crf", split, "kmr-pos", "--root", str(tmp_path)]
        )
        crf.main()
    dev, test = (
        json.loads((tmp_path / crf.OUTPUT / f"kmr-pos-{s}.json").read_text("utf-8"))
        for s in ("dev", "test")
    )
    assert asked == ["train", "dev", "train", "dev", "test"]
    assert test["crf"]["l2"] == dev["crf"]["l2"]
    assert test["crf"]["dev_by_l2"] == dev["crf"]["dev_by_l2"]
    assert dev["crf"]["headline"] == 1.0 and test["crf"]["headline"] == 0.0
    assert set(test) >= {"crf", "crf@ud"}
