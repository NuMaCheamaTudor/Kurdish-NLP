"""Aggregation rules and rendering on synthetic numbers."""

import numpy as np
import pytest

from kurdish_nlp.multitask import results
from kurdish_nlp.multitask.evaluation import paired_difference


def test_holm_is_monotone_and_keeps_the_original_order():
    assert results.holm([0.04, 0.01, 0.03, 0.5]) == pytest.approx(
        [0.09, 0.04, 0.09, 0.5]
    )
    assert results.holm([0.6, 0.7]) == [1.0, 1.0]


def score(mean):
    return {
        "mean": mean, "std": 0.01, "macro_f1_mean": mean,
        "seeds": {"1": mean - 0.01, "2": mean + 0.01},
        "test_sampling_interval_95": {"low": mean - 0.02, "high": mean + 0.02},
    }  # fmt: skip


def synthetic():
    arms = ["kmr-ner-100", "kmr-ner-100-from-v2", "kmr-ner-2000", "single-kmr-ner"]
    row = {
        "question": "RQ1", "task": "kmr-ner", "left": "joint", "right": "single-kmr-ner",
        "difference": 0.01, "low": -0.01, "high": 0.03, "p_two_sided": 0.2, "p_holm": 0.8,
        "seeds": [1, 2], "difference_by_seed": [0.0, 0.02],
        "interval_with_seeds": {"low": -0.02, "high": 0.04},
    }  # fmt: skip
    side = {"headline": 0.6, "boundary_only_f1": 0.7,
            "per_label": {"PER": {"precision": 0.2, "recall": 0.3, "f1": 0.24}},
            "confidence_interval_95": {"low": 0.5, "high": 0.7}}  # fmt: skip
    return {
        "split": "test",
        "missing_runs": ["joint-s7"],
        "scores": {
            "kmr-ner": {a: score(0.5 + i / 10) for i, a in enumerate(arms)},
            "kmr-pos@ud": {"joint": score(0.7)},
        },
        "primary": [row],
        "secondary": [],
        "classical": {
            "kmr-ner": {"lexicon": {"headline": 0.4, "interval": {"low": 0.3, "high": 0.5}}},
            "kmr-pos": {"linear@ud": {"headline": 0.3, "interval": {"low": 0.2, "high": 0.4}}},
        },
        "external": {"released-v2": {
            "agackner": side, "adyan_test_three_types": side | {"headline": 0.9}}},
    }  # fmt: skip


def test_tables_show_missing_runs_baselines_and_corrected_values():
    text = results.markdown(synthetic())
    assert "**Missing runs:** joint-s7" in text
    assert "| lexicon (no neural network) | 40.00 |" in text
    assert "| linear (no neural network) | 30.00 |" in text
    assert "| +1.00 | -1.00 to +3.00 | -2.00 to +4.00 | +0.00, +2.00 | 0.8000 |" in text
    assert "| `released-v2` | 90.00 | 60.00 |" in text
    assert "| `released-v2` | 20.00 / 30.00 / 24.00 | - | - |" in text


def test_every_table_lists_the_seeds_in_the_same_named_order():
    """The two tables once used different orders without saying so."""
    value = synthetic()
    arm = value["scores"]["kmr-pos@ud"]["joint"]
    arm["seeds"] = {"2": 0.72, "1": 0.68}
    value["primary"][0] |= {"seeds": [2, 1], "difference_by_seed": [0.02, 0.0]}
    text = results.markdown(value)
    assert text.count("| Seeds 1, 2 |") == 3
    assert "| 68.00, 72.00 |" in text
    assert "| +0.00, +2.00 |" in text
    del arm["seeds"]["1"]
    assert "| -, 72.00 |" in results.markdown(value)


def test_known_and_new_words_are_reported_apart():
    def recall(seen, unseen):
        parts = {"seen": (seen, 30), "unseen": (unseen, 10)}
        return {"recall_by_training_mention": {
            k: {"recall": r, "support": n} for k, (r, n) in parts.items()}}  # fmt: skip

    found = results.familiarity([recall(0.9, 0.2), recall(0.8, 0.4)])
    assert found == pytest.approx(
        {"seen": 0.85, "unseen": 0.3, "seen_items": 30, "unseen_items": 10}
    )
    assert results.familiarity([{"headline": 0.5}]) is None
    assert results.familiarity([recall(0.9, None)]) is None
    value = synthetic()
    assert "Known and new words" not in results.markdown(value)
    value["scores"]["kmr-ner"]["single-kmr-ner"]["familiarity"] = found
    text = results.markdown(value)
    assert "| Kurmanji NER | `single-kmr-ner` | 85.00 | 30.00 | 30, 10 |" in text


def test_every_figure_renders(tmp_path):
    pytest.importorskip("matplotlib")
    from kurdish_nlp.multitask.figures import draw

    assert len(draw(synthetic(), tmp_path)) == 4
    assert all(p.stat().st_size > 1000 for p in tmp_path.iterdir())


def test_each_entity_error_gets_exactly_one_category():
    from kurdish_nlp.multitask.errors import entity_errors, tag_errors

    tokens = [f"w{i}" for i in range(10)]
    gold = ["B-PER", "I-PER", "O", "B-LOC", "O", "B-ORG", "O", "B-LOC", "O", "O"]
    guess = ["B-PER", "O", "O", "B-ORG", "O", "O", "O", "B-LOC", "O", "B-PER"]
    row = [{"tokens": tokens, "labels": gold}]
    totals, examples = entity_errors(row, [{"labels": guess}])
    assert totals == {
        "correct": 1, "wrong boundary": 1, "wrong type": 1, "spurious": 1, "missed": 1,
    }  # fmt: skip
    assert examples["wrong type"] == [
        {"text": "w0 w1 w2 [ w3 ] w4 w5 w6", "detail": "LOC read as ORG"}
    ]
    totals, _ = tag_errors(
        [{"tokens": ["a", "b", "c"], "labels": ["X", None, "Y"]}],
        [{"labels": ["X", "X", "X"]}],
    )
    assert totals == {"correct": 1, "Y read as X": 1}


def test_seed_aware_interval_widens_when_seeds_disagree():

    rng = np.random.default_rng(0)

    def run(rate):
        return np.stack(
            [rng.random(400) < rate, np.ones(400), np.zeros(400)], 1
        ).astype(float)

    stable, varied = [run(0.8) for _ in range(3)], [run(r) for r in (0.6, 0.8, 0.95)]
    other = [run(0.8) for _ in range(3)]

    def width(left):
        value = results.seed_aware_interval("pos", left, other, samples=1000)
        return value["high"] - value["low"]

    plain = results.paired_difference("pos", varied, other, samples=1000)
    assert width(varied) > 1.5 * (plain["high"] - plain["low"])
    assert width(varied) > 1.5 * width(stable)
    # A deterministic baseline is a single run and must not break the resampling.
    assert (
        results.seed_aware_interval("pos", stable, [run(0.5)], samples=200)["low"] > 0
    )


def test_baseline_predictions_are_scored_like_the_neural_ones(tmp_path, monkeypatch):
    rows = [
        {"id": "ud-kmr-1", "tokens": ["a", "b"], "labels": ["NOUN", None]},
        {"id": "bezeyni-1", "tokens": ["c"], "labels": ["VERB"]},
    ]
    monkeypatch.setattr(results, "records", lambda *a, **k: rows)
    path = tmp_path / "artifacts/multitask/crf/kmr-pos-dev.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    path.with_suffix(".predictions.json").write_text(
        '{"crf": [["NOUN", "ADJ"], ["ADV"]]}'
    )
    assert results.baseline_files(tmp_path, "dev") == {"kmr-pos": {"crf": path}}
    everything = results.baseline_counts(tmp_path, path, "crf", "kmr-pos", "dev")
    assert everything.tolist() == [[1, 1, 0], [0, 1, 0]]
    only_ud = results.baseline_counts(tmp_path, path, "crf", "kmr-pos@ud", "dev")
    assert only_ud.tolist() == [[1, 1, 0]]


@pytest.mark.parametrize("kind", ["pos", "ner"])
def test_paired_bootstrap_rarely_rejects_equally_good_systems(kind):
    """Nominal rate 5%. 200 simulated studies with 100 sentences and three seeds."""
    rng, rejected = np.random.default_rng(7), 0

    def system(size, chance):
        hits = rng.binomial(size, chance)
        if kind == "pos":
            return np.stack([hits, size, 0 * size], 1).astype(float)
        return np.stack([hits, rng.binomial(size, 0.15), size - hits], 1).astype(float)

    for _ in range(200):
        size = rng.integers(3, 25, 100)
        chance = 0.55 + 0.5 * rng.beta(2, 2, 100).clip(0, 0.9)  # Some are harder.
        left, right = ([system(size, chance) for _ in range(3)] for _ in range(2))
        value = paired_difference(kind, left, right, samples=1000)
        rejected += value["p_two_sided"] < 0.05
    assert rejected / 200 < 0.1


@pytest.mark.parametrize("v2_is_better", [True, False])
def test_learning_curve_labels_stand_beside_their_own_line(v2_is_better):
    pytest.importorskip("matplotlib")
    from kurdish_nlp.multitask.figures import learning_curve

    high, low = score(0.8), score(0.7)
    figure = learning_curve(
        {
            "split": "test",
            "scores": {
                "kmr-ner": {
                    "kmr-ner-100": low if v2_is_better else high,
                    "kmr-ner-100-from-v2": high if v2_is_better else low,
                }
            },
        }
    )
    offsets = {t.get_text(): t.xyann[1] for t in figure.axes[0].texts}
    assert offsets["80.0"] > 0 > offsets["70.0"]


def test_systems_have_readable_names():
    from kurdish_nlp.multitask.figures import system_name

    assert system_name("linear:ckb-ner-full") == "Linear, all data"
    assert system_name("lexicon:ckb-ner") == "Lexicon"
    assert system_name("single-ckb-ner-s42") == "Single task, seed 42"
    assert system_name("released-v2") == "Sorani NER v2, all data"


def test_variants_are_compared_with_their_registered_references(tmp_path, monkeypatch):
    import json

    from kurdish_nlp.multitask import experiment

    config = {
        "seeds": [1],
        "arms": {
            "long": {
                "train": {"kmr-ner": {}},
                "references": ["short", "other", "linear", "crf"],
            },
            "unfinished": {"train": {"kmr-ner": {}}},
        },
    }
    for path in results.EXPLORATORY:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(json.dumps({"seeds": [], "arms": {}}))
    (tmp_path / results.EXPLORATORY[1]).write_text(json.dumps(config))
    for arm, value in (("long", 0.8), ("short", 0.5), ("other", 0.9)):
        directory = experiment.run_directory(tmp_path, arm, 1)
        directory.mkdir(parents=True)
        report = {"development": {"kmr-ner": {"headline": value}}}
        (directory / "run.json").write_text(json.dumps(report))
        if arm != "other":
            (directory / "predictions-dev-kmr-ner.jsonl").write_text("")
    table = {"long": [[4, 1, 1]], "short": [[2, 2, 2]], "linear": [[3, 1, 2]]}
    monkeypatch.setattr(
        results, "counts", lambda root, arm, *rest: np.array(table[arm], float)
    )
    monkeypatch.setattr(
        results,
        "baseline_counts",
        lambda root, path, name, *rest: np.array(table[name], float),
    )
    monkeypatch.setattr(
        results, "baseline_files", lambda *a: {"kmr-ner": {"linear": tmp_path}}
    )
    rows = results.ablations(tmp_path)
    # "other" was not evaluated on this task and the CRF has no result yet.
    # Both are left out, not filled in.
    assert [(r["variant"], r["reference"]) for r in rows] == [
        ("long", "short"), ("long", "linear"),
    ]  # fmt: skip
    assert rows[0]["reference_headline"] == 0.5
    assert rows[0]["difference"] == pytest.approx(0.3)
