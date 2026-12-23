"""Preflight logic on CPU with a tiny model. CUDA behaviour is not covered here."""

import copy

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

import torch
from test_multitask import CONFIG, CPU, FakeTokenizer, datasets, tiny

from kurdish_nlp.multitask import preflight


def test_preflight_passes_and_recovery_is_exact_on_cpu():
    data = datasets()
    checked = preflight.precision_check(tiny(list(data)), FakeTokenizer(), data, 2, CPU)
    assert set(checked) == set(data) and "float16" not in checked["kmr-ner"]
    template = tiny(list(data))
    config = {**CONFIG, "accumulate": 1}
    result = preflight.recovery_check(
        lambda: copy.deepcopy(template), FakeTokenizer(), data, config, CPU
    )
    assert len(result["losses"][0]) == 6
    assert result["losses"][0] == result["losses"][1]
    assert result["largest_weight_difference"] == 0.0


def test_preflight_rejects_non_finite_values():
    data = datasets()
    model = tiny(list(data))
    with torch.no_grad():
        model.heads["ner_kmr"].weight.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="kmr-ner"):
        preflight.precision_check(model, FakeTokenizer(), data, 2, CPU)
