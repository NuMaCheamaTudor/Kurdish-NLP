"""The blind review sample, its scoring, and the controlled-noise analysis."""

import csv
import json

import numpy as np
import pytest

from kurdish_nlp.distillation import controlled, review
from kurdish_nlp.multitask.tasks import HEADS

LABELS = HEADS["ner_ckb"]


def corpus():
    tokens = ["ئازاد", "زیاتر", "هەولێر", "فیفا", "چوو", "."]
    labels = ["B-PER", "B-PER", "B-LOC", "B-ORG", "O", "O"]
    rows = [{"id": f"r{i}", "tokens": tokens, "labels": labels} for i in range(120)]
    return rows, np.tile([1.0, 0.1, 1.0, 1.0, 1.0, 1.0], 120)


def test_sample_is_blind_repeatable_and_stratified():
    rows, trust = corpus()
    items, secret = review.draw(rows, trust, LABELS)
    assert (items, secret) == review.draw(rows, trust, LABELS)
    assert all(set(i) == {"item", "before", "word", "after"} for i in items)
    assert secret["stratum_sizes"] == {
        "person, doubted": 120, "person, trusted": 120, "place": 120,
        "organization": 120, "unlabelled, doubted": 0, "unlabelled, trusted": 120,
    }  # fmt: skip
    assert len(items) == 100 + 100 + 50 + 50 + 0 + 50
    assert "." not in {i["word"] for i in items}
    for item in items:
        answer = secret["items"][item["item"]]
        row = next(r for r in rows if r["id"] == answer["record"])
        assert row["tokens"][answer["word"]] == item["word"]
        assert row["labels"][answer["word"]] == answer["label"]


def test_form_hides_the_labels_and_cannot_be_broken_by_text():
    items = [{"item": "001", "before": "</script><b>", "word": "x", "after": ""}]
    page = review.form(items, 1)
    assert "</script><b>" not in page and "\\u003c/script>" in page
    assert not any(tag in page for tag in ("B-PER", "stratum", "trust"))
    assert "http" not in page  # Works offline and sends nothing.


def test_scoring_separates_disagreement_from_error(tmp_path):
    strata = ["person, doubted"] * 4 + ["person, trusted"] * 4
    secret = {
        "stratum_sizes": {"person, doubted": 100, "person, trusted": 300},
        "items": {f"{i:03d}": {"stratum": s} for i, s in enumerate(strata, 1)},
    }
    first = [
        "not a name",
        "place",
        "person",
        "unsure",
        "person",
        "person",
        "person",
        "person",
    ]
    second = [
        "not a name",
        "place",
        "person",
        "person",
        "place",
        "person",
        "person",
        "person",
    ]
    files = []
    for name, answers in (("a", first), ("b", second)):
        path = tmp_path / f"{name}.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["item", "answer", "comment"])
            writer.writerows([f"{i:03d}", a, ""] for i, a in enumerate(answers, 1))
        files.append(review.read_answers(path, set(secret["items"])))
    result = review.score(files, secret)
    assert result["undecided"] == {"unsure": 1, "reviewers differ": 1}
    rates = result["wrong_labels_by_stratum"]
    assert (rates["person, doubted"]["hits"], rates["person, doubted"]["total"]) == (
        2,
        3,
    )
    assert (rates["person, trusted"]["hits"], rates["person, trusted"]["total"]) == (
        0,
        3,
    )
    assert result["person_labels"]["estimated_share_wrong"] == pytest.approx(
        2 / 3 * 100 / 400
    )
    assert (
        result["person_labels"]["share_of_wrong_labels_that_the_trust_rule_finds"] == 1
    )
    assert 0 < result["cohens_kappa"] < 1
    path.write_text("item,answer,comment\n001,PERSON,\n", "utf-8")
    with pytest.raises(ValueError, match="unknown items or answers"):
        review.read_answers(path, set(secret["items"]))


def test_kappa_and_wilson_agree_with_worked_examples():
    left = ["y"] * 25 + ["n"] * 25
    right = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert review.kappa(left, right) == pytest.approx(0.4)
    bounds = review.wilson(8, 10)
    assert (bounds["low"], bounds["high"]) == pytest.approx((0.4902, 0.9433), abs=1e-3)


def test_errors_are_counted_by_kind_and_word_form():
    rows = [
        {
            "tokens": ["bajar", "Wan", "roj", "FIFA"],
            "labels": ["O", "B-LOC", "O", "B-ORG"],
        }
    ]
    forms = {"false_person": {"bajar"}, "wrong_type": {"wan"}, "missing": {"fifa"}}
    guess = [{"labels": ["B-PER", "B-PER", "O", "O"]}]
    found = controlled.errors(rows, guess, forms)
    assert found["false_person/damaged"] == {"errors": 1, "cases": 1, "rate": 1.0}
    assert found["false_person/other"] == {"errors": 0, "cases": 1, "rate": 0.0}
    assert found["wrong_type/damaged"]["errors"] == 1
    assert found["missing/damaged"] == {"errors": 1, "cases": 1, "rate": 1.0}
    assert found["missing/other"] == {"errors": 0, "cases": 1, "rate": 0.0}
    assert found["missing/all"] == {"errors": 1, "cases": 2, "rate": 0.5}


def test_a_word_belongs_to_the_damage_that_hit_most_of_its_uses():
    clean = [{"tokens": ["Wan", "roj"], "labels": ["B-LOC", "O"]}] * 5
    damaged = [{"labels": x} for x in (["O", "O"], ["O", "O"], ["O", "B-PER"], ["B-PER", "B-PER"],
                                       ["B-LOC", "B-PER"])]  # fmt: skip
    found = controlled.mostly_damaged(clean, damaged)
    assert found == {"missing": {"wan"}, "wrong_type": set(), "false_person": {"roj"}}


def test_the_simplest_method_within_the_margin_is_chosen():
    def scores(*means):
        return {a: {1: m, 2: m} for a, m in zip(controlled.CANDIDATES, means)}

    assert controlled.choose(scores(0.800, 0.802, 0.8025)) == "sys-trust"
    assert controlled.choose(scores(0.790, 0.800, 0.802)) == "sys-trust-referee"
    assert controlled.choose(scores(0.790, 0.795, 0.800)) == "sys-trust-referee-gce"


def test_registered_candidates_exist():
    path = review.Path(__file__).parents[1] / controlled.CONFIG
    assert set(controlled.CANDIDATES) <= set(
        json.loads(path.read_text("utf-8"))["arms"]
    )
