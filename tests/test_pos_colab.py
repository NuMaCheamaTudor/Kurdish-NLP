"""Control-plane tests only: no optimizer, encoder loading or training execution."""

import json
from types import SimpleNamespace

import pytest
from test_pos_data import REPO, sentence
from test_pos_data import source_world as _source_world

from kurdish_nlp.pos import colab, conllu, dataset

source_world = _source_world


def make_checkpoint(root, step=25, score=0.5):
    root.mkdir(parents=True)
    # Explicit synthetic state bytes exercise completeness/hash gates only.
    for name in (
        "config.json",
        "model.safetensors",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "training_args.bin",
        "tokenizer.json",
        "tokenizer_config.json",
        "scaler.pt",
    ):
        (root / name).write_bytes(b"synthetic-control-test-not-a-model")
    dataset.write_json(
        root / "trainer_state.json",
        {
            "global_step": step,
            "best_model_checkpoint": None,
            "log_history": [{"step": step, "eval_macro_f1": score}],
        },
    )
    return root


def test_full_state_publication_integrity_identity_and_source_immutability(tmp_path):
    source = make_checkpoint(tmp_path / "source")
    identity = {"dataset": "frozen", "config": "frozen", "runtime": "fixture"}
    before = dataset.tree_hashes(source)
    generation = colab.publish_checkpoint(
        source, tmp_path / "backup", identity, fp16=True
    )
    marker = colab.validate_checkpoint(generation, identity)
    assert marker["step"] == 25 and marker["dev_macro_f1"] == 0.5
    assert dataset.tree_hashes(source) == before
    assert dataset.tree_hashes(generation / "checkpoint") == before
    with pytest.raises(ValueError, match="identity differs"):
        colab.validate_checkpoint(generation, {**identity, "dataset": "changed"})
    (generation / "checkpoint/rng_state.pth").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="integrity"):
        colab.validate_checkpoint(generation, identity)


@pytest.mark.parametrize(
    "missing", ["optimizer.pt", "scheduler.pt", "rng_state.pth", "scaler.pt"]
)
def test_weights_only_or_partial_state_never_passes_resume_validation(
    tmp_path, missing
):
    source = make_checkpoint(tmp_path / "source")
    (source / missing).unlink()
    with pytest.raises(ValueError, match="true resume is unavailable"):
        colab.publish_checkpoint(source, tmp_path / "backup", {}, fp16=True)
    assert not (tmp_path / "backup/latest.json").exists()


def test_selection_uses_only_fractional_dev_f1_and_keeps_earliest_tie(tmp_path):
    backup = tmp_path / "backup"
    for step, score in ((25, 0.5), (50, 0.6), (75, 0.6)):
        source = make_checkpoint(tmp_path / f"source-{step}", step, score)
        colab.publish_checkpoint(source, backup, {"run": "fixture"}, fp16=True)
    selected = colab.select_development_checkpoint(backup, {"run": "fixture"})
    assert selected["step"] == 50 and selected["dev_macro_f1"] == 0.6
    assert selected["test_predictions_made"] is False


def test_backup_failure_keeps_previous_complete_generation(tmp_path, monkeypatch):
    source = make_checkpoint(tmp_path / "source")
    backup = tmp_path / "backup"
    generation = colab.publish_checkpoint(source, backup, {}, fp16=True)
    pointer = (backup / "latest.json").read_bytes()

    def fail(*args, **kwargs):
        raise OSError("simulated interruption")

    monkeypatch.setattr(colab.shutil, "copytree", fail)
    with pytest.raises(OSError, match="interruption"):
        colab.publish_checkpoint(source, backup, {}, fp16=True)
    assert (backup / "latest.json").read_bytes() == pointer
    colab.validate_checkpoint(generation, {})
    assert not list(backup.glob(".pos-checkpoint-*"))


def test_disk_space_and_overlapping_backup_fail_closed(tmp_path, monkeypatch):
    source = make_checkpoint(tmp_path / "source")
    with pytest.raises(ValueError, match="must not overlap"):
        colab.publish_checkpoint(source, source / "backup", {}, fp16=True)
    monkeypatch.setattr(colab.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(OSError, match="Insufficient"):
        colab.disk_space(tmp_path, tmp_path, 1)


def test_draft_no_go_blocks_hardware_and_model_initialization(
    source_world, tmp_path, monkeypatch
):
    root, lock, policy = source_world
    snapshot = tmp_path / "snapshot"
    dataset.prepare(root, lock, policy, snapshot)
    monkeypatch.setattr(
        colab, "environment", lambda: pytest.fail("NO-GO must stop before GPU access")
    )
    args = SimpleNamespace(
        snapshot=snapshot, config=REPO / "configs/pos/colab-t4-v2.json"
    )
    with pytest.raises(ValueError, match="NO-GO"):
        colab.run(args)


class Encoding(dict):
    def word_ids(self):
        return [None, 0, 0, 1, None]


def test_subword_labels_use_first_subword_and_never_silently_truncate():
    records = conllu.parse(sentence("id", "Kitêb"))[0]

    def tokenizer(forms, **kwargs):
        assert forms == ["Kitêb", "."]
        assert kwargs == {"is_split_into_words": True, "truncation": False}
        return Encoding(input_ids=[0, 3, 4, 5, 2], attention_mask=[1] * 5)

    encoded = colab.encode_records(tokenizer, records, 5)
    assert encoded[0]["labels"] == [
        -100,
        conllu.UPOS.index("NOUN"),
        -100,
        conllu.UPOS.index("PUNCT"),
        -100,
    ]
    with pytest.raises(ValueError, match="never truncate"):
        colab.encode_records(tokenizer, records, 4)


def test_review_floor_is_not_training_authorization(source_world, tmp_path):
    root, lock, policy = source_world
    policy["readiness"] = {
        "min_train_sentences": 1,
        "min_train_words": 1,
        "min_train_groups": 1,
        "min_dev_sentences": 1,
    }
    snapshot = tmp_path / "snapshot"
    dataset.prepare(root, lock, policy, snapshot)
    config = json.loads((REPO / "configs/pos/colab-t4-v2.json").read_text())
    with pytest.raises(ValueError, match="scientific review"):
        colab.training_gate(snapshot, config)
    config["approved_for_training"] = True
    config["dataset_content_sha256"] = dataset.verify(snapshot)["content_sha256"]
    config["model_mode"] = "full"
    with pytest.raises(ValueError, match="not justified"):
        colab.training_gate(snapshot, config)


def test_t4_configuration_is_gated_full_state_and_dev_only():
    config = json.loads((REPO / "configs/pos/colab-t4-v2.json").read_text())
    args = config["training_arguments"]
    assert config["approved_for_training"] is False
    assert config["model_mode"] == "frozen"
    assert args["fp16"] and not args["fp16_full_eval"]
    assert args["save_only_model"] is False and args["ignore_data_skip"] is False
    assert args["save_steps"] == args["eval_steps"]
