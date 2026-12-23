"""Aggregation rules and rendering on synthetic numbers."""

import pytest

from kurdish_nlp.multitask import results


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
    }  # fmt: skip
    side = {"headline": 0.6, "boundary_only_f1": 0.7,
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
    assert "| +1.00 | -1.00 to +3.00 | +0.00, +2.00 | 0.8000 |" in text
    assert "| `released-v2` | 90.00 | 60.00 |" in text


def test_every_figure_renders(tmp_path):
    pytest.importorskip("matplotlib")
    from kurdish_nlp.multitask.figures import draw

    assert len(draw(synthetic(), tmp_path)) == 4
    assert all(p.stat().st_size > 1000 for p in tmp_path.iterdir())
