"""Student training on a tiny random encoder; no weights, network or corpora."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from test_multitask import CONFIG, CPU, FakeTokenizer, datasets, rows, tiny

from kurdish_nlp.distillation import noise
from kurdish_nlp.distillation import training as student
from kurdish_nlp.multitask import training
from kurdish_nlp.multitask.encoding import collate, encode
from kurdish_nlp.multitask.evaluation import word_log_probs
from kurdish_nlp.multitask.tasks import HEADS
from kurdish_nlp.ner.dataset import spans

SETTINGS = {"temperature": 2.0, "robust": {}, "cross": {"kmr-ner": "ckb-pos"}}
PLAIN = {**CONFIG, "accumulate": 1}
TASKS = ["kmr-ner", "ckb-pos"]


def teacher_arrays(data, head, seed=0):
    rng = np.random.default_rng(seed)
    return [
        np.log(rng.dirichlet(np.ones(len(HEADS[head])), len(r["tokens"]))).astype("f4")
        for r in data
    ]


def with_targets(soft=0.5, **extra):
    """The two synthetic pools with a random teacher for each."""
    data = {"kmr-ner": rows("ner"), "ckb-pos": rows("pos")}
    items = datasets()
    for task, head in (("kmr-ner", "ner_kmr"), ("ckb-pos", "pos_ckb")):
        arrays = [
            {
                "teacher": t,
                "soft": np.full(len(t), soft, "f4"),
                "gold": np.full(len(t), 1 - soft, "f4"),
            }
            for t in teacher_arrays(data[task], head)
        ]
        if task == "kmr-ner" and extra.get("cross"):
            for entry, other in zip(arrays, teacher_arrays(data[task], "pos_ckb", 1)):
                entry |= {"other": other, "cross": np.full(len(other), 0.5, "f4")}
        student.attach(items[task], arrays)
    return items


def train(tmp_path, name, items, *, stop=None, trainer=None, config=PLAIN):
    (tmp_path / name).mkdir(exist_ok=True)
    model = tiny(TASKS)
    common = {
        "device": CPU,
        "identity": {"v": 1},
        "stop_after": stop,
        "log": lambda _: None,
    }
    if trainer == "joint":
        out = training.train(
            model, FakeTokenizer(), items, config, tmp_path / name, **common
        )
    else:
        out = student.train(
            model, FakeTokenizer(), items, config, SETTINGS, tmp_path / name, **common
        )
    return model.state_dict(), out


def equal(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def test_without_targets_the_student_repeats_the_joint_model_bit_by_bit(tmp_path):
    joint, _ = train(tmp_path, "joint", datasets(), trainer="joint")
    mine, outcome = train(tmp_path, "student", datasets())
    assert outcome["completed"] and equal(joint, mine)


def test_zero_teacher_weight_changes_nothing_and_a_real_one_does(tmp_path):
    joint, _ = train(tmp_path, "joint", datasets(), trainer="joint")
    zero, _ = train(tmp_path, "zero", with_targets(soft=0.0))
    assert all(torch.allclose(joint[k], zero[k], atol=1e-6) for k in joint)
    taught, _ = train(tmp_path, "taught", with_targets(soft=0.5))
    assert not all(torch.allclose(joint[k], taught[k], atol=1e-4) for k in joint)


def test_interrupted_student_resumes_exactly(tmp_path):
    items = with_targets(cross=True)
    whole, _ = train(tmp_path, "whole", items)
    assert not train(tmp_path, "split", items, stop=3)[1]["completed"]
    resumed, outcome = train(tmp_path, "split", items)
    assert outcome["completed"] and equal(whole, resumed)


def test_student_learns_the_teacher_instead_of_wrong_gold_labels(tmp_path):
    """With full teacher weight, the gold labels must not matter at all."""
    data = rows("ner")
    index = {label: i for i, label in enumerate(HEADS["ner_kmr"])}
    results = []
    for flip in (False, True):
        wrong = [
            {**r, "labels": ["B-LOC" if flip else x for x in r["labels"]]} for r in data
        ]
        items = {"kmr-ner": encode(FakeTokenizer(), wrong, "kmr-ner", 20)}
        arrays = []
        for r in data:
            sure = np.full((len(r["tokens"]), len(index)), -20.0, "f4")
            sure[range(len(sure)), [index[x] for x in r["labels"]]] = 0
            ones = np.ones(len(sure), "f4")
            arrays.append({"teacher": sure, "soft": ones, "gold": 0 * ones})
        student.attach(items["kmr-ner"], arrays)
        config = {**PLAIN, "epochs": 30}
        results.append(train(tmp_path, f"flip{flip}", items, config=config)[0])
    assert equal(*results)


def test_targets_follow_words_through_windows():
    row = {"id": "a", "tokens": ["abcd", "\u200b", "ef", "ghijkl", "m"],
           "labels": ["O", "B-PER", None, "O", "O"]}  # fmt: skip
    items = encode(FakeTokenizer(), [row], "kmr-ner", 8)
    assert len(items) > 1
    values = np.arange(5 * 9, dtype="f4").reshape(5, 9)
    student.attach(items, [{"teacher": values, "soft": np.arange(5, dtype="f4")}])
    joined = np.concatenate([i["targets"]["teacher"] for i in items])
    assert np.array_equal(joined, values)
    assert [w for i in items for w in i["targets"]["soft"]] == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError, match="not aligned"):
        student.attach(items, [{"soft": np.zeros(3, "f4")}])


def test_teacher_words_equal_student_words_for_different_window_sizes():
    """Windows change the context, never the number or the order of words."""
    data = rows("ner", 5)
    data[2]["tokens"], data[2]["labels"] = ["abc"] * 30, ["O"] * 30
    model = tiny(["kmr-ner"])
    for size in (12, 40):
        out = word_log_probs(
            model, FakeTokenizer(), data, "kmr-ner", device=CPU, max_subwords=size
        )
        assert [len(a) for a in out] == [len(r["tokens"]) for r in data]
        assert all(np.allclose(np.exp(a).sum(-1), 1, atol=1e-5) for a in out)


def test_two_heads_match_two_separate_passes():
    model = tiny(TASKS).eval()
    batch = collate(datasets()["kmr-ner"][:3], FakeTokenizer(), CPU)
    args = batch["input_ids"], batch["attention_mask"], batch["starts"]
    own, other = student.two_heads(model, "kmr-ner", "ckb-pos", batch)
    assert torch.allclose(own, model("kmr-ner", *args))
    assert torch.allclose(other, model("ckb-pos", *args))


def test_cross_task_targets_train_the_other_head_only_through_the_teacher():
    model = tiny(TASKS)
    items = with_targets(cross=True)["kmr-ner"][:2]
    batch = collate(items, FakeTokenizer(), CPU)
    loss, parts = student.student_loss(model, "kmr-ner", items, batch, SETTINGS)
    loss.backward()
    assert set(parts) == {"supervised", "teacher", "cross"}
    assert model.heads["pos_ckb"].weight.grad.abs().sum() > 0


def test_part_of_a_batch_without_targets_is_an_error():
    items = with_targets()["kmr-ner"][:2]
    del items[1]["targets"]["soft"]
    with pytest.raises(ValueError, match="missing for a part"):
        student.pad(items, "soft", 32, CPU)


def test_non_finite_loss_stops_training(tmp_path):
    items = with_targets()
    items["kmr-ner"][0]["targets"]["teacher"][:] = np.nan
    with pytest.raises(FloatingPointError):
        train(tmp_path, "bad", items)


# Corruption -------------------------------------------------------------------


def clean_corpus(count=600):
    rng = np.random.default_rng(0)
    plain = [f"plain{chr(97 + i)}" for i in range(20)]
    names = {k: [f"{k}{chr(97 + i)}" for i in range(20)] for k in ("PER", "LOC", "ORG")}
    result = []
    for i in range(count):
        kinds = list(rng.choice(["PER", "LOC", "ORG"], 2))
        tokens = [str(rng.choice(plain)) for _ in range(6)]
        labels = ["O"] * 6
        for place, k in zip((1, 4), kinds):
            tokens[place], labels[place] = str(rng.choice(names[k])), f"B-{k}"
        result.append({"id": str(i), "tokens": tokens, "labels": labels})
    return result


@pytest.mark.parametrize("kind", ["systematic", "random"])
def test_corruption_is_reproducible_and_reaches_the_profile(kind):
    data = clean_corpus()
    before = [list(r["labels"]) for r in data]
    damaged, report = noise.corrupt(data, kind)
    assert [r["labels"] for r in data] == before  # The input is not modified.
    assert noise.corrupt(data, kind)[0] == damaged
    assert report["share_of_person_words"]["false_person"] == pytest.approx(
        0.22, abs=0.05
    )
    assert report["changed_labels"] == sum(report["damaged_words"].values())
    assert [r["tokens"] for r in damaged] == [r["tokens"] for r in data]
    for row in damaged:
        assert all(k in {"PER", "LOC", "ORG"} for *_, k in spans(row["labels"]))


def test_only_systematic_corruption_depends_on_the_word():
    data = clean_corpus()

    def false_rates(kind):
        damaged, _ = noise.corrupt(data, kind)
        hit, seen = {}, {}
        for old, new in zip(data, damaged):
            for token, a, b in zip(old["tokens"], old["labels"], new["labels"]):
                if a == "O":
                    seen[token] = seen.get(token, 0) + 1
                    hit[token] = hit.get(token, 0) + (b != "O")
        return [hit[t] / seen[t] for t in seen]

    systematic, random = false_rates("systematic"), false_rates("random")
    assert all(r == 0 or r > 0.8 for r in systematic) and max(systematic) > 0.8
    assert max(random) < 0.5


def test_groups_cover_every_label_once():
    for head in ("ner_ckb", "ner_kmr"):
        table = noise.membership(HEADS[head])
        assert (table.sum(1) == 1).all() and (table.sum(0) > 0).all()
