"""The audit must find planted defects, not only pass on clean data."""

import json

import numpy as np
import pytest

from kurdish_nlp.multitask import audit, experiment
from kurdish_nlp.multitask.evaluation import report


def test_overlap_finds_identical_and_embedded_text_across_tokenizers():
    text = ["ez", "îro", "diçim", "bajarê", "mezin", "û", "paşê", "vedigerim", "malê"]
    train = [{"tokens": ["Berî", *text[:6], "."]}, {"tokens": ["erê"]}]
    held = [
        {
            "tokens": [*text[:5], text[5] + ",", *text[6:8]]
        },  # 2 of its 4 sequences occur.
        {"tokens": ["BERÎ", *text[:6], "."]},  # Identical after normalization.
        {"tokens": ["Erê", "!"]},  # Identical, but a one-word sentence.
        {"tokens": ["ev", "hevok", "bi", "tevahî", "cuda", "ye"]},
    ]
    found = audit.overlap(held, train)
    assert found == {
        "records": 4,
        "identical": 1,
        "identical_short": 1,
        "covered": 2,
    }


def test_entities_are_strict():
    assert audit.entities(["B-PER", "I-PER", "B-PER", "O"]) == {
        (0, 2, "PER"),
        (2, 3, "PER"),
    }
    with pytest.raises(ValueError):
        audit.entities(["B-PER", "I-LOC"])


@pytest.mark.parametrize("task", ["kmr-ner", "ckb-pos", "lid"])
def test_independent_scores_match_the_reported_metrics(task):
    rng = np.random.default_rng(4)
    choices = {
        "kmr-ner": [["O", "B-PER", "I-PER"], ["B-LOC", "O", "O"], ["O", "O", "B-ORG"]],
        "ckb-pos": [
            ["NOUN", "VERB", None],
            ["ADJ", "NOUN", "NOUN"],
            ["VERB", "ADV", "ADJ"],
        ],
        "lid": ["ckb", "kmr", "sdh"],
    }[task]
    rows = [
        {"tokens": ["a", "b", "c"], "labels": choices[i]}
        for i in rng.integers(3, size=60)
    ]
    guess = [choices[i] for i in rng.integers(3, size=60)]
    guess = [[x or "NOUN" for x in g] if isinstance(g, list) else [g] for g in guess]
    value = report(task, rows, [{"labels": g} for g in guess])
    kind = audit.TASKS[task].kind
    gold = [r["labels"] if kind != "lid" else [r["labels"]] for r in rows]
    assert audit.scores(kind, gold, guess) == pytest.approx(
        (value["headline"], value["macro_f1"]), abs=1e-12
    )


def test_run_audit_reports_wrong_scores_and_misaligned_predictions(
    tmp_path, monkeypatch
):
    rows = [
        {"id": f"r{i}", "tokens": ["a", "b"], "labels": ["B-PER", "O"]}
        for i in range(4)
    ]
    monkeypatch.setattr(audit, "records", lambda root, task, split: rows)
    planned = {"arm": "x", "evaluate": ["kmr-ner"]}
    guess = [
        {"id": r["id"], "labels": ["B-PER", "O"], "confidence": [0.9, 0.8]}
        for r in rows
    ]
    value = {
        "identity": {"config": planned, "code": {}},
        "training": {"completed": True},
        "development": {"kmr-ner": {"headline": 1.0, "macro_f1": 1.0}},
    }

    def check(headline=1.0, predictions=guess, plan=planned):
        value["development"]["kmr-ner"]["headline"] = headline
        (tmp_path / "run.json").write_text(json.dumps(value))
        (tmp_path / "predictions-dev-kmr-ner.jsonl").write_text(
            "\n".join(json.dumps(p) for p in predictions)
        )
        return audit.run_audit(tmp_path, tmp_path, plan, "dev", False)[0]

    assert check() == []
    *_, reduced = audit.run_audit(
        tmp_path, tmp_path, planned, "dev", False, {"kmr-ner": [0, 2]}
    )
    assert reduced == {"kmr-ner": 1.0}
    assert "recomputed" in check(headline=0.99)[0]
    assert "not aligned" in check(predictions=guess[::-1])[0]
    assert "configuration" in check(plan={**planned, "arm": "y"})[0]


def test_ablations_are_never_part_of_a_test_audit(tmp_path, monkeypatch):
    names = []
    monkeypatch.setattr(audit, "uncovered", lambda *args: [])
    monkeypatch.setattr(
        experiment,
        "load_config",
        lambda root, path: names.append(path.name) or {"arms": {}, "seeds": []},
    )
    assert audit.runs_audit(tmp_path, "test")["passed"]
    assert audit.runs_audit(tmp_path, "test")["runs_checked"] == 0


def test_reload_counts_labels_that_changed(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from kurdish_nlp.multitask import evaluation

    rows = [{"id": "a", "tokens": ["x", "y"], "labels": ["O", "O"]}]
    device = type("Device", (), {"type": "cpu"})()
    config = {"evaluate": ["kmr-ner", "lid"], "max_subwords": 32}
    (tmp_path / "predictions-dev-kmr-ner.jsonl").write_text(
        '{"id": "a", "labels": ["O", "B-PER"]}'
    )
    monkeypatch.setattr(experiment, "tokenizer_for", lambda root: None)
    monkeypatch.setattr(
        experiment, "load_run", lambda *a: (None, config, device, tmp_path)
    )
    monkeypatch.setattr(audit, "records", lambda *a: rows)
    monkeypatch.setattr(evaluation, "predict", lambda *a, **k: [{"labels": ["O", "O"]}])
    assert audit.reload_audit(tmp_path, ["joint-s7"]) == {
        "joint-s7": {
            "device": "cpu",
            "tasks": {"kmr-ner": {"labels": 2, "different": 1}},
        }
    }
