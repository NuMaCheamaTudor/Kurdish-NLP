import pytest
from test_pos_data import sentence
from test_pos_data import source_world as _source_world

from kurdish_nlp.pos import conllu, dataset, evaluation

source_world = _source_world


def test_metrics_have_fraction_scale_fixed_macro_policy_and_complete_confusion_matrix():
    result = evaluation.metrics(["NOUN", "VERB", "PUNCT"], ["NOUN", "NOUN", "PUNCT"])
    assert result["upos_accuracy"] == pytest.approx(2 / 3)
    assert result["per_tag"]["NOUN"]["f1"] == pytest.approx(2 / 3)
    assert result["per_tag"]["VERB"]["f1"] == 0
    assert result["per_tag"]["INTJ"]["support"] == 0
    assert result["macro_f1"] == pytest.approx((2 / 3 + 1) / 17)
    matrix = result["confusion_matrix"]["rows_gold_columns_predicted"]
    assert sum(sum(row) for row in matrix) == 3
    assert matrix[conllu.UPOS.index("VERB")][conllu.UPOS.index("NOUN")] == 1


@pytest.mark.parametrize(
    "gold,predicted", [([], []), (["NOUN"], []), (["IZAFE"], ["NOUN"])]
)
def test_invalid_scoring_input_is_rejected(gold, predicted):
    with pytest.raises(ValueError):
        evaluation.metrics(gold, predicted)


def test_baseline_uses_only_train_and_checks_sentence_word_alignment():
    train = conllu.parse(sentence("train", "Kitêb"))[0]
    dev = conllu.parse(sentence("dev", "KITÊB"))[0]
    predictions = evaluation.majority_predictions(train, dev)
    assert predictions[0]["upos"] == ["NOUN", "PUNCT"]
    assert evaluation.align_predictions(dev, predictions) == (
        ["NOUN", "PUNCT"],
        ["NOUN", "PUNCT"],
    )
    predictions[0]["word_ids"] = ["2", "1"]
    with pytest.raises(ValueError, match="alignment"):
        evaluation.align_predictions(dev, predictions)
    predictions[0]["sent_id"] = "wrong"
    with pytest.raises(ValueError, match="identity"):
        evaluation.align_predictions(dev, predictions)


def test_no_dev_means_no_baseline_fitting_or_test_fallback(
    source_world, tmp_path, monkeypatch
):
    root, lock, policy = source_world
    records = conllu.parse(sentence("a", "Kitêb") + sentence("b", "Av"))[0]
    for record in records:
        record["group"] = "same-group"
    train, dev = dataset.split_training(records, policy)
    assert train == records and dev == []
    snapshot = tmp_path / "snapshot"
    dataset.prepare(root, lock, policy, snapshot)
    monkeypatch.setattr(evaluation, "load_partition", lambda p, s: [])
    monkeypatch.setattr(
        evaluation,
        "majority_predictions",
        lambda *a: pytest.fail("Must not fit a baseline without dev"),
    )
    with pytest.raises(ValueError, match="no document-disjoint development"):
        evaluation.development(snapshot)
