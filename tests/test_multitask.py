"""Tiny randomly initialized encoder; no pretrained weights, network or corpora."""

import json
import random
import shutil
from pathlib import Path

import numpy as np
import pytest

from kurdish_nlp.corpora.translit import romanize

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import XLMRobertaConfig, XLMRobertaModel

from kurdish_nlp.multitask import evaluation, experiment, training
from kurdish_nlp.multitask.encoding import (
    IGNORE,
    collate,
    encode,
    schedule,
)
from kurdish_nlp.multitask.model import MultitaskModel, task_loss
from kurdish_nlp.multitask.tasks import HEADS, TASKS, subsample

CPU = torch.device("cpu")
ROOT = Path(__file__).resolve().parents[1]
CONFIG = {
    "seed": 3, "epochs": 2, "batch_size": 2, "accumulate": 2, "sampling": "proportional",
    "encoder_lr": 1e-3, "head_lr": 1e-2, "warmup_fraction": 0.1, "weight_decay": 0.01,
    "clip": 1.0, "save_every": 2, "log_every": 2,
}  # fmt: skip


class FakeTokenizer:
    """One id per character; '\u200b' yields nothing, like a dropped control mark."""

    bos_token_id, pad_token_id, eos_token_id = 0, 1, 2

    def __call__(self, batch, **kwargs):
        assert kwargs["is_split_into_words"] and not kwargs["truncation"]
        ids, words = [], []
        for tokens in batch:
            pairs = [
                (5 + ord(c) % 40, i)
                for i, token in enumerate(tokens)
                for c in token
                if c != "\u200b"
            ]
            ids.append([a for a, _ in pairs])
            words.append([b for _, b in pairs])

        class Encoding(dict):
            def word_ids(self, index):
                return words[index]

        return Encoding(input_ids=ids)


def tiny(tasks):
    torch.manual_seed(0)
    config = XLMRobertaConfig(
        vocab_size=64, hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=32, max_position_embeddings=64,
    )  # fmt: skip
    return MultitaskModel(XLMRobertaModel(config, add_pooling_layer=False), tasks)


def rows(kind, count=12):
    rng = random.Random(1)
    labels = {"pos": ["NOUN", "VERB"], "ner": ["O", "B-PER"]}[kind]
    return [
        {
            "id": f"{kind}{i}",
            "tokens": [f"w{rng.randrange(9)}" for _ in range(4)],
            "labels": [rng.choice(labels) for _ in range(4)],
        }
        for i in range(count)
    ]


def datasets():
    token = FakeTokenizer()
    return {
        "kmr-ner": encode(token, rows("ner"), "kmr-ner", 20),
        "ckb-pos": encode(token, rows("pos"), "ckb-pos", 20),
    }


def test_encoding_windows_cover_every_word_without_truncation():
    row = {
        "id": "x",
        "tokens": ["abcd", "\u200b", "ef", "ghijkl"],
        "labels": ["NOUN", None, "VERB", "ADJ"],
    }
    items = encode(FakeTokenizer(), [row], "ckb-pos", 8)
    assert [i["first_word"] for i in items] == [0, 3]
    assert sum(len(i["starts"]) for i in items) == 4
    assert items[0]["starts"] == [1, 0, 5]  # wordless token falls back to <s>
    assert items[0]["labels"][1] == IGNORE
    batch = collate(items, FakeTokenizer(), CPU)
    assert batch["input_ids"].shape == batch["attention_mask"].shape
    assert batch["input_ids"].shape == batch["starts"].shape == (2, 32)
    assert set(batch["labels"][1].tolist()[1:]) == {IGNORE}


@pytest.mark.parametrize("sampling", ["proportional", "uniform", "sqrt"])
def test_schedule_is_deterministic_and_respects_strategy(sampling):
    data = {
        "kmr-ner": [{"ids": [1] * (i % 7)} for i in range(64)],
        "ckb-pos": [{"ids": [1]}] * 16,
    }
    plan = schedule(data, epochs=2, batch_size=8, seed=5, sampling=sampling)
    assert plan == schedule(data, epochs=2, batch_size=8, seed=5, sampling=sampling)
    assert plan != schedule(data, epochs=2, batch_size=8, seed=6, sampling=sampling)
    steps = {t: sum(name == t for name, _ in plan) for t in data}
    if sampling == "proportional":
        assert steps == {"kmr-ner": 16, "ckb-pos": 4}
        seen = [i for name, batch in plan if name == "kmr-ner" for i in batch]
        assert sorted(seen) == sorted(list(range(64)) * 2)
    if sampling == "uniform":
        assert steps["kmr-ner"] == steps["ckb-pos"] == 10


def test_only_the_active_head_receives_gradient():
    model = tiny(["kmr-ner", "ckb-pos"])
    batch = collate(datasets()["kmr-ner"][:2], FakeTokenizer(), CPU)
    logits = model(
        "kmr-ner", batch["input_ids"], batch["attention_mask"], batch["starts"]
    )
    assert logits.shape == (2, 32, len(HEADS["ner_kmr"]))
    task_loss(logits, batch["labels"]).backward()
    assert model.heads["ner_kmr"].weight.grad.abs().sum() > 0
    assert model.heads["pos_ckb"].weight.grad is None
    assert next(model.encoder.parameters()).grad is not None


def test_fully_masked_batch_has_finite_zero_loss():
    logits = torch.randn(2, 3, 4, requires_grad=True)
    loss = task_loss(logits, torch.full((2, 3), IGNORE))
    loss.backward()
    assert loss.item() == 0
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize("balancing", ["fixed", "uncertainty"])
def test_interrupted_run_matches_uninterrupted_run_exactly(tmp_path, balancing):
    config = {**CONFIG, "loss_balancing": balancing}

    def go(name, stop=None):
        model = tiny(["kmr-ner", "ckb-pos"])
        outcome = training.train(
            model, FakeTokenizer(), datasets(), config, tmp_path / name,
            device=CPU, identity={"v": 1}, stop_after=stop, log=lambda _: None,
        )  # fmt: skip
        return model.state_dict(), outcome

    for name in ("whole", "split"):
        (tmp_path / name).mkdir()
    whole, outcome = go("whole")
    assert outcome["completed"]
    assert not go("split", stop=3)[1]["completed"]  # last durable state: update 2
    resumed, _ = go("split")
    assert all(torch.equal(whole[k], resumed[k]) for k in whole)


def test_state_rejects_other_identity_and_corruption(tmp_path):
    model = tiny(["kmr-ner"])
    path = training.save_state(tmp_path, 1, {"v": 1}, model, {"x": 1})
    with pytest.raises(ValueError, match="different configuration"):
        training.latest_state(tmp_path, {"v": 2})
    newer = training.save_state(tmp_path, 2, {"v": 1}, model, {"x": 1})
    assert not path.exists() and newer.exists()
    with (newer / "training.pt").open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(ValueError, match="corrupt"):
        training.latest_state(tmp_path, {"v": 1})


def test_non_finite_gradient_stops_training(tmp_path):
    model = tiny(["kmr-ner"])
    model.heads["ner_kmr"].weight.data.fill_(float("nan"))
    data = {"kmr-ner": datasets()["kmr-ner"]}
    with pytest.raises(FloatingPointError):
        training.train(
            model, FakeTokenizer(), data, CONFIG, tmp_path,
            device=CPU, identity={}, log=lambda _: None,
        )  # fmt: skip


def test_bio_decoder_is_valid_and_optimal():
    labels = HEADS["ner_kmr"]
    rng = np.random.default_rng(0)
    start, allowed = evaluation.transition_mask(labels)
    for _ in range(20):
        scores = np.log(rng.dirichlet(np.ones(len(labels)) * 0.3, size=3))
        path = [labels.index(x) for x in evaluation.decode_bio(scores, labels)]
        best = max(
            scores[0, a] + scores[1, b] + scores[2, c]
            for a in range(9) for b in range(9) for c in range(9)
            if start[a] and allowed[a, b] and allowed[b, c]
        )  # fmt: skip
        assert sum(scores[i, p] for i, p in enumerate(path)) == pytest.approx(best)


def test_prediction_restores_record_order_and_word_counts():
    data = rows("ner", 7)
    data[3]["tokens"], data[3]["labels"] = ["abc"] * 30, ["O"] * 30
    out = evaluation.predict(
        tiny(["kmr-ner"]), FakeTokenizer(), data, "kmr-ner",
        device=CPU, max_subwords=20, batch_size=3,
    )  # fmt: skip
    assert [len(p["labels"]) for p in out] == [len(r["tokens"]) for r in data]
    assert all(0 <= c <= 1 for p in out for c in p["confidence"])


def test_metrics_ignore_masked_labels_and_split_seen_words():
    data = [{"id": "a", "tokens": ["x", "y", "z"], "labels": ["NOUN", None, "VERB"]}]
    guess = [{"labels": ["NOUN", "ADJ", "NOUN"], "confidence": [1, 1, 1]}]
    result = evaluation.report("ckb-pos", data, guess, seen={"x"})
    assert result["headline"] == 0.5 and result["items"] == 2
    assert result["accuracy_unseen_words"] == {"accuracy": 0.0, "support": 1}


def test_paired_bootstrap_detects_and_rejects_differences():
    good, bad = np.tile([9.0, 10, 0], (50, 1)), np.tile([5.0, 10, 0], (50, 1))
    better = evaluation.paired_difference("pos", [good], [bad], samples=500)
    assert better["low"] > 0 and better["p_two_sided"] < 0.05
    same = evaluation.paired_difference("pos", [good], [good], samples=500)
    assert same["difference"] == 0 and same["p_two_sided"] == 1.0


def test_subsamples_are_nested():
    data = [{"id": str(i)} for i in range(50)]
    small = {r["id"] for r in subsample(data, 10)}
    assert small < {r["id"] for r in subsample(data[::-1], 20)}


def test_test_split_is_refused_without_a_lock_entry(tmp_path):
    path = tmp_path / experiment.LOCK
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"runs": {}}))
    with pytest.raises(ValueError, match="test access refused"):
        experiment.test(tmp_path, "joint", 1)


def test_romanization_keeps_every_token_visible():
    assert romanize("کۆبوونەوە") == "kobûnewe"
    assert romanize("و") == "û"
    assert romanize("٢٠٢٤") == "2024"
    assert romanize("ـ") == "ـ"


def synthetic_records(root, task, split, *, limit=None, latin=False):
    """Six records of any task, with the id prefixes the reports rely on."""
    spec = TASKS[task]
    labels = HEADS[spec.head]
    rng = random.Random(f"{task}{split}")
    prefixes = ("ud-kmr-", "bezeyni-") if task == "kmr-pos" else (f"{task}-",)
    result = []
    for i in range(6):
        tokens = [f"w{rng.randrange(9)}" for _ in range(4)]
        if spec.kind == "lid":
            gold = labels[i % len(labels)]
        elif spec.kind == "ner":
            gold = ["O", next(x for x in labels if x.startswith("B-")), "O", "O"]
        else:
            gold = [rng.choice(labels) for _ in tokens]
        name = f"{prefixes[i % len(prefixes)]}{split}-{i}"
        result.append({"id": name, "tokens": tokens, "labels": gold})
    return result


ARMS = [
    (path.name, arm)
    for path in (
        ROOT / "configs/multitask/experiments-v1.json",
        ROOT / "configs/multitask/ablations-v1.json",
        ROOT / "configs/multitask/budget-v1.json",
        ROOT / "configs/multitask/robustness-v1.json",
    )
    for arm in json.loads(path.read_text("utf-8"))["arms"]
]


@pytest.mark.parametrize(("config", "arm"), ARMS)
def test_every_registered_arm_trains_and_evaluates(tmp_path, monkeypatch, config, arm):
    target = tmp_path / "configs/multitask"
    target.mkdir(parents=True)
    shutil.copyfile(ROOT / "configs/multitask" / config, target / config)
    monkeypatch.setattr(experiment, "records", synthetic_records)
    monkeypatch.setattr(experiment, "tokenizer_for", lambda root: FakeTokenizer())
    monkeypatch.setattr(
        experiment, "build_model", lambda root, c: tiny(list(c["train"]))
    )
    result = experiment.run(
        tmp_path, Path("configs/multitask") / config, arm, 1, device="cpu"
    )
    resolved = result["identity"]["config"]
    assert result["training"]["completed"]
    assert set(result["training"]["batches_per_task"]) == set(resolved["train"])
    assert set(resolved["evaluate"]) <= set(result["development"])


def test_language_id_batches_have_one_label_and_reach_the_loss():
    rows = synthetic_records(None, "lid", "train")
    batch = collate(encode(FakeTokenizer(), rows, "lid", 20), FakeTokenizer(), CPU)
    assert batch["labels"].shape == batch["starts"].shape == (6, 1)
    model = tiny(["lid"])
    logits = model("lid", batch["input_ids"], batch["attention_mask"], batch["starts"])
    assert logits.shape == (6, 1, len(HEADS[TASKS["lid"].head]))
    loss = task_loss(logits, batch["labels"])
    expected = torch.nn.functional.cross_entropy(logits[:, 0], batch["labels"][:, 0])
    assert torch.allclose(loss, expected)
