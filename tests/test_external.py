"""AgaCKNER scoring rules on synthetic labels; no model and no corpus text."""

import json

import pytest

from kurdish_nlp.multitask import experiment, external


def rows(*labels):
    return [
        {"id": str(i), "tokens": ["w"] * len(x), "labels": x}
        for i, x in enumerate(labels)
    ]


def test_mapping_merges_only_the_registered_types():
    labels = [
        "B-COUNTRY",
        "B-POLITICAL_PARTY",
        "I-POLITICAL_PARTY",
        "B-DAY",
        "B-MISC",
        "B-PER",
    ]
    assert external.coarse(labels) == {(0, 1, "LOC"), (1, 3, "ORG"), (5, 6, "PER")}


def test_unmapped_types_neither_help_nor_hurt_and_boundaries_ignore_type():
    gold = rows(["B-LOC", "O", "B-DATE"], ["B-ORG", "I-ORG", "O"])
    perfect = external.score(gold, [["B-COUNTRY", "O", "O"], ["B-ORG", "I-ORG", "O"]])
    assert perfect["headline"] == 1.0
    swapped = external.score(
        gold, [["B-ORG", "O", "B-DAY"], ["B-ORG", "I-ORG", "B-MONTH"]]
    )
    assert swapped["headline"] == 0.5 and swapped["boundary_only_f1"] == 1.0


def test_evaluation_needs_the_lock_and_never_replaces_a_result(tmp_path):
    with pytest.raises(FileNotFoundError):
        external.evaluate(tmp_path, "released-v2")
    lock = tmp_path / experiment.LOCK
    lock.parent.mkdir(parents=True)
    lock.write_text(json.dumps({"runs": {}}))
    done = tmp_path / external.OUTPUT / "lexicon-ckb-ner.json"
    done.parent.mkdir(parents=True)
    done.write_text("{}")
    with pytest.raises(FileExistsError):
        external.evaluate(tmp_path, "lexicon:ckb-ner")
    with pytest.raises(KeyError):
        external.evaluate(tmp_path, "unlocked-s1")
