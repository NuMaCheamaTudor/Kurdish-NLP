"""Data-centric study: task registration, trust, targets and one small full run."""

import json
import random
from pathlib import Path

import numpy as np
import pytest

from kurdish_nlp.datacentric import selection, tasks, teachers
from kurdish_nlp.multitask.tasks import HEADS, TASKS

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs/datacentric").glob("*-v1.json"))
NER = HEADS["ner_ckb_v3"]


def test_new_tasks_extend_the_inventories_without_changing_old_entries():
    assert len(HEADS["ner_ckb"]) == 31 and TASKS["ckb-ner"].release == "sorani-ner-v2.0"
    assert len(NER) == 31 and NER[0] == "O" and "B-GEO" in NER
    assert HEADS[TASKS["kmr-pos-glossed"].head] == HEADS[TASKS["kmr-pos"].head]


def test_rows_leave_out_copies_and_respell_sorani_only(monkeypatch):
    found = [
        {"id": "a", "tokens": ["له"], "labels": ["O"]},
        {"id": "a-swap", "tokens": ["به"], "labels": ["O"], "copy_of": "a"},
    ]
    monkeypatch.setattr(tasks, "records", lambda *_, **__: found)
    rows = tasks.rows(ROOT, "ckb-ner-v3", "train", repeat=2)
    assert [r["tokens"] for r in rows] == [["لە"], ["لە"]]
    assert len(tasks.rows(ROOT, "ckb-ner-v3", "train", copies=True)) == 2
    assert tasks.rows(ROOT, "lid", "train")[0]["tokens"] == ["له"]
    assert found[0]["tokens"] == ["له"]  # The release itself is untouched.


@pytest.mark.parametrize(
    ("teacher", "human", "expected"),
    [
        ("B-PER", "VERB", True),
        ("B-PER", "NOUN", False),
        ("I-ORG", "PART", False),  # Organizations contain function words.
        ("B-ATTACK", "VERB", False),  # کوژرا, "was killed"
        ("B-TIME", "ADV", False),
        ("VERB", "B-LOC", True),
        ("PROPN", "B-LOC", False),
        ("VERB", "O", False),
        ("O", "VERB", False),
        ("B-PER", None, False),
    ],
)
def test_human_labels_of_the_other_task_can_exclude_a_label(teacher, human, expected):
    assert teachers.contradicts(teacher, human) is expected


def scores(*rows):
    values = np.full((len(rows), len(NER)), 1e-6)
    for line, given in zip(values, rows):
        for label, p in given.items():
            line[NER.index(label)] = p
    return np.log(values).astype(np.float32)


def test_trust_is_confidence_or_nothing():
    log_probs = scores({"B-PER": 0.9}, {"O": 0.4, "B-GEO": 0.35}, {"B-PER": 0.8})
    assert teachers.trust(log_probs, NER, None) == pytest.approx([0.9, 0, 0.8])
    human = ["NOUN", "NOUN", "VERB"]
    assert teachers.trust(log_probs, NER, human) == pytest.approx([0.9, 0, 0])


def test_a_punctuation_mark_is_never_an_entity():
    log_probs = scores({"B-PER": 0.9}, {"B-PER": 0.9})
    fixed = teachers.without_punctuation(["ئازاد", "."], log_probs, NER)
    assert np.array_equal(fixed[0], log_probs[0])
    assert fixed[1].argmax() == NER.index("O")
    assert np.exp(fixed[1]).sum() == pytest.approx(1, abs=1e-4)
    assert log_probs[1].argmax() == NER.index("B-PER")  # Input is not modified.


def test_ensemble_averages_probabilities(monkeypatch):
    members = {"x": scores({"O": 0.9}), "y": scores({"B-PER": 0.7, "O": 0.3})}
    monkeypatch.setattr(
        teachers, "run_log_probs", lambda root, run, *a, **k: {"r": members[run]}
    )
    row = {"id": "r", "tokens": ["a"], "labels": [None]}
    mean = teachers.ensemble(ROOT, {"runs": ["x", "y"], "task": "ckb-ner-v3"}, [row])
    assert np.exp(mean["r"][0][NER.index("O")]) == pytest.approx(0.6, abs=1e-5)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_tracked_configurations_are_valid(path):
    from kurdish_nlp.datacentric import experiment

    config = experiment.load_config(ROOT, path)
    for arm in config["arms"]:
        resolved = experiment.resolve(config, arm, 1729)
        held = {"agackner", "morad2024"}
        assert not held & set(resolved["train"])
        for kind in ("soft", "cross"):
            for task, spec in resolved[kind].items():
                teacher = resolved["teachers"][spec["teacher"]]
                assert 0 < spec["weight"] <= 1 and isinstance(spec["trust"], bool)
                if kind == "soft":
                    assert TASKS[teacher["task"]].head == TASKS[task].head


def synthetic(root, task, split, *, limit=None):
    spec = TASKS[task]
    labels, rng = HEADS[spec.head], random.Random(f"{task}{split}")
    if split == "test" and task == "kmr-pos-glossed":
        return []
    result = []
    for i in range(6):
        tokens = [rng.choice(["ava", "nan", "roj", "Wan", "."]) for _ in range(4)]
        given = [rng.choice(labels) if spec.kind == "pos" else "O" for _ in tokens]
        if spec.kind == "ner":
            given[1] = "B-PER"
        if "-text-" in task:
            given = [None] * 4
        if spec.kind == "lid":
            given = rng.choice(labels)
        prefix = ("ud-kmr", "bezeyni")[i % 2] if task == "kmr-pos" else task
        row = {"id": f"{prefix}-{split}-{i}", "tokens": tokens, "labels": given}
        result.append(row | ({"copy_of": "x"} if i == 5 and "v3" in task else {}))
    return result


@pytest.fixture
def small(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from test_multitask import FakeTokenizer, tiny

    from kurdish_nlp.datacentric import experiment

    monkeypatch.setattr(tasks, "records", synthetic)
    monkeypatch.setattr(experiment, "tokenizer_for", lambda root: FakeTokenizer())

    def build(root, config):
        model = tiny(list(config["train"]))
        model.encoder.embeddings.word_embeddings.weight.requires_grad_(False)
        return model

    monkeypatch.setattr(experiment.study, "build_model", build)
    defaults = json.loads(CONFIGS[0].read_text("utf-8"))["defaults"]
    config = {
        "seeds": [1, 2],
        "defaults": defaults | {"epochs": 1, "batch_size": 2},
        "teachers": {
            "entities": {
                "task": "ckb-ner-v3",
                "runs": ["datacentric/first-s1", "datacentric/first-s2"],
            },
            "tags": {"task": "ckb-pos", "runs": ["datacentric/first-s1"]},
        },
        "arms": {
            "first": {
                "train": {"ckb-ner-v3": {"copies": True}, "ckb-pos": {}},
                "evaluate": ["ckb-ner-v3", "ckb-pos"],
            },
            "second": {
                "train": {"ckb-ner-v3": {}, "ckb-pos": {}, "ckb-text-ner": {}, "kmr-pos": {}},
                "evaluate": ["ckb-ner-v3", "kmr-pos"],
                "soft": {
                    "ckb-text-ner": {"teacher": "entities", "weight": 1.0, "trust": True}
                },
                "cross": {
                    "ckb-pos": {"teacher": "entities", "weight": 0.5, "trust": True},
                    "ckb-ner-v3": {"teacher": "tags", "weight": 0.5, "trust": False},
                },
            },
        },
    }  # fmt: skip
    path = Path("config.json")
    (tmp_path / path).write_text(json.dumps(config))
    return tmp_path, path, experiment


def test_a_run_stores_trained_weights_and_is_restored_exactly(small):
    root, path, experiment = small
    for seed in (1, 2):
        done = experiment.run(root, path, "first", seed, device="cpu")
        assert done["identity"]["records"] == {"ckb-ner-v3": 6, "ckb-pos": 6}
    student = experiment.run(root, path, "second", 1, device="cpu")
    assert student["identity"]["records"]["ckb-ner-v3"] == 5  # Without the copy.
    assert set(student["identity"]["teachers"]) == {
        "datacentric/first-s1", "datacentric/first-s2",
    }  # fmt: skip
    assert {"kmr-pos", "kmr-pos@ud", "kmr-pos@bezeyni"} < set(student["development"])
    directory = experiment.run_directory(root, "second", 1)
    log = [json.loads(x) for x in (directory / "train-log.jsonl").open()]
    assert {"ckb-text-ner/teacher", "ckb-pos/cross"} <= set(log[-1]["loss"])
    from safetensors.torch import load_file

    assert experiment.FROZEN not in load_file(directory / "model.safetensors")
    model, config, device = experiment.restore(root, directory, "cpu")
    data = tasks.rows(root, "ckb-ner-v3", "dev")
    again = experiment.label(
        model, experiment.tokenizer_for(root), data, "ckb-ner-v3", config, device
    )
    saved = directory / "predictions-dev-ckb-ner-v3.jsonl"
    assert [json.loads(x)["labels"] for x in saved.open()] == [
        p["labels"] for p in again
    ]
    with pytest.raises(FileExistsError):
        experiment.run(root, path, "first", 1, device="cpu")
    weights = directory / "model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-4] + b"\0\0\0\1")
    with pytest.raises(ValueError, match="changed since training"):
        experiment.restore(root, directory, "cpu")


def test_a_teacher_with_other_labels_is_refused(small):
    root, path, experiment = small
    config = json.loads((root / path).read_text())
    config["arms"]["second"]["soft"]["ckb-text-ner"]["teacher"] = "tags"
    with pytest.raises(ValueError, match="other labels"):
        teachers.targets(
            root, "ckb-text-ner", [], experiment.resolve(config, "second", 1)
        )


def test_a_simpler_arm_wins_when_it_is_close():
    assert selection.prefer({"a": 0.800, "b": 0.802, "c": 0.799}) == "a"
    assert selection.prefer({"a": 0.790, "b": 0.802, "c": 0.804}) == "b"


def test_stopping_rule_and_selection_need_the_registered_seeds(tmp_path):
    def finish(arm, seed, score):
        path = tmp_path / f"artifacts/datacentric/runs/{arm}-s{seed}"
        path.mkdir(parents=True)
        value = {"development": {"ckb-ner-v3": {"headline": score}}}
        (path / "run.json").write_text(json.dumps(value))

    finish("ner-original", 1729, 0.70)  # Far behind, but it always gets three seeds.
    finish("ner-copies", 1729, 0.705)
    finish("ner-kurmanji", 1729, 0.72)
    result = selection.group(tmp_path, "ner")
    assert result["stopped_after_one_seed"] == ["ner-copies"]
    assert result["need_more_seeds"] == ["ner-original", "ner-kurmanji"]
    assert result["selected"] is None
    for seed in (42, 7):
        finish("ner-original", seed, 0.71)
        finish("ner-kurmanji", seed, 0.72)
    assert selection.group(tmp_path, "ner")["selected"] == "ner-kurmanji"
    # A later arm raises the best score. A finished arm was still never stopped.
    finish("ner-text", 1729, 0.75)
    result = selection.group(tmp_path, "ner")
    assert result["stopped_after_one_seed"] == ["ner-copies"]
    assert result["need_more_seeds"] == ["ner-text"]


def test_selection_never_reads_a_test_part():
    source = Path(selection.__file__).read_text("utf-8")
    assert '"dev"' in source and '"test"' not in source


def test_a_new_bundle_respells_input_and_keeps_offsets(monkeypatch):
    pytest.importorskip("torch")
    from kurdish_nlp.multitask import evaluation
    from kurdish_nlp.multitask.inference import Tagger

    seen = []

    def predict(model, tokenizer, rows, task, **_):
        seen.append(rows[0]["tokens"])
        labels = ["B-GEO"] * len(rows[0]["tokens"])
        return [{"labels": labels, "confidence": [0.5] * len(labels)}]

    monkeypatch.setattr(evaluation, "predict", predict)
    manifest = {
        "tasks": {"ckb-ner-v3": list(NER), "kmr-ner": []},
        "respelled": ["ckb-ner-v3"],
        "trained_without_punctuation": ["ckb-ner-v3"],
        "max_subwords": 160,
    }
    text = "هه\u200cولێر ."
    tagger = Tagger(None, None, manifest, "cpu")
    found = tagger.entities(text, "ckb-ner-v3")
    assert seen == [["هەولێر", "."]]
    assert [e["text"] for e in found] == ["هه\u200cولێر"]  # As typed, without the mark.
    tagger.tokens(text, "kmr-ner")
    assert seen[1] == ["هه\u200cولێر", "."]


def test_every_figure_leaves_out_systems_without_results():
    pytest.importorskip("matplotlib")
    from kurdish_nlp.datacentric import figures

    score = {"mean": 0.5, "seeds": {"1729": 0.5}}
    arms = {"multitask/joint": score, "datacentric/unified": score}
    result = {"scores": {b: arms for b in figures.BOARDS}}
    for name in figures.FIGURES:
        drawn = figures.draw(result, name)
        labels = {t.get_text() for t in drawn.axes[0].get_yticklabels()}
        assert labels and labels <= {"Joint model", "New data, no teacher"}


def test_no_comparison_counts_twice_in_the_correction(monkeypatch):
    from kurdish_nlp.datacentric import results

    def compare(root, left, right, board):
        return {"left": left, "right": right, "board": board, "p_two_sided": 0.01}

    monkeypatch.setattr(results, "compare", compare)
    chosen = {"ner": "ner-text", "pos": "pos-text-trust", "unified": "unified"}
    rows = results.comparisons(None, chosen | {"ner_base": "ner-copies"})
    keys = [(r["question"], r["left"], r["right"], r["board"]) for r in rows]
    assert len(keys) == len(set(keys))
    assert {r["right"] for r in rows if r["question"] == "C4"} == {
        "multitask/joint",
        "distillation/kd-noise-aware-cross-task",
    }
