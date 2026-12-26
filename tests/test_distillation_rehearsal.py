"""Every registered distillation run, from teacher selection to the test gate.

Tiny random models and synthetic records. The real runs take hours and the real
held-out sets are opened once, so an error must show up here first.
"""

import json
import random
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from test_multitask import FakeTokenizer, tiny

from kurdish_nlp.distillation import __main__ as cli
from kurdish_nlp.distillation import (
    audit,
    experiment,
    gate,
    gold,
    posthoc,
    results,
    teachers,
)
from kurdish_nlp.multitask import experiment as study
from kurdish_nlp.multitask import external
from kurdish_nlp.multitask import results as study_results
from kurdish_nlp.multitask.tasks import HEADS, TASKS
from kurdish_nlp.ner.dataset import sha256

ROOT = Path(__file__).resolve().parents[1]
OWN = Path("configs/distillation")
STUDY = Path("configs/multitask/experiments-v1.json")
BUDGET = ("budget-v1.json", "robustness-v1.json")


def synthetic_records(root, task, split, *, limit=None, latin=False):
    kind, labels = TASKS[task].kind, HEADS[TASKS[task].head]
    rng = random.Random(f"{task}{split}")
    prefixes = ("ud-kmr-", "bezeyni-") if task == "kmr-pos" else (f"{task}-",)
    result = []
    for i in range(6):
        tokens = [rng.choice(["ava", "nan", "roj", "Azad", "Wan"]) for _ in range(4)]
        if kind == "lid":
            gold_labels = labels[i % len(labels)]
        elif kind == "ner":
            gold_labels = ["O", rng.choice(["B-PER", "B-LOC", "B-ORG"]), "O", "O"]
        else:
            gold_labels = [rng.choice(labels) for _ in tokens]
        name = f"{prefixes[i % len(prefixes)]}{split}-{i}"
        result.append({"id": name, "tokens": tokens, "labels": gold_labels})
    return result


@pytest.fixture
def project(tmp_path, monkeypatch):
    shutil.copytree(ROOT / OWN, tmp_path / OWN)
    for lock in (tmp_path / OWN).glob("*.lock.json"):
        lock.unlink()
    shutil.copytree(ROOT / "configs/multitask", tmp_path / "configs/multitask")
    (tmp_path / "docs/research").mkdir(parents=True)
    shutil.copyfile(ROOT / gate.PROTOCOL, tmp_path / gate.PROTOCOL)
    encoder = tmp_path / "encoder"
    tiny(["kmr-ner"]).encoder.config.save_pretrained(encoder)
    (encoder / "tokenizer.json").write_text("{}")
    monkeypatch.setattr(study, "records", synthetic_records)
    monkeypatch.setattr(study, "tokenizer_for", lambda root: FakeTokenizer())
    monkeypatch.setattr(study, "base_encoder", lambda root: encoder)
    monkeypatch.setattr(study, "build_model", lambda root, c: tiny(list(c["train"])))
    human = [
        {"id": f"aga-{i}", "tokens": ["ava", "Azad"], "labels": ["B-DATE", "B-PER"]}
        for i in range(4)
    ]
    monkeypatch.setattr(gate, "load", lambda *_: human)
    monkeypatch.setattr(results, "load", lambda *_: human)
    monkeypatch.setattr(audit, "load", lambda *_: human)
    monkeypatch.setattr(results, "records", synthetic_records)
    monkeypatch.setattr(study_results, "records", synthetic_records)
    monkeypatch.setattr(audit, "records", synthetic_records)
    results.rows_of.cache_clear()
    results.counts.cache_clear()
    own = [{"id": "morad-1", "tokens": ["roj", "Wan"], "labels": ["NOUN", None]}]
    monkeypatch.setattr(gold, "morad", lambda root: (own, {}))

    def command(module, *args):
        monkeypatch.setattr(sys, "argv", ["x", *args, "--root", str(tmp_path)])
        module.main()

    config = json.loads((tmp_path / teachers.CONFIG).read_text("utf-8"))
    for name in [n for names in config["candidates"].values() for n in names]:
        arm, seed = teachers.split_run(name)
        for path in (STUDY, *(STUDY.with_name(n) for n in BUDGET)):
            if arm in study.load_config(tmp_path, path)["arms"]:
                study.run(tmp_path, path, arm, seed, device="cpu")
    study.run(tmp_path, STUDY, "kmr-ner-100", 1729, device="cpu")
    for seed in (1729, 42, 7):
        study.run(tmp_path, STUDY, "joint", seed, device="cpu")
    command(teachers, "compare", "--device", "cpu")
    command(teachers, "freeze")
    return tmp_path, command


def test_registered_runs_from_teachers_to_the_single_test_evaluation(project):
    root, command = project
    frozen = {p: sha256(p) for p in (root / study.RUNS).rglob("*") if p.is_file()}
    for name in (
        "controlled-noise-v1",
        "experiments-v1",
        "ablations-v1",
        "combined-v1",
    ):
        path = OWN / f"{name}.json"
        seeds = ("--seeds", "1729") if name.startswith("controlled") else ()
        command(cli, "run", "--config", str(path), "--device", "cpu", *seeds)
        for arm in experiment.load_config(root, path)["arms"]:
            run = json.loads(
                (root / experiment.RUNS / f"{arm}-s1729/run.json").read_text()
            )
            assert run["training"]["completed"], arm
            assert not (root / experiment.RUNS / f"{arm}-s1729/state").exists()
    assert not list((root / experiment.RUNS).rglob("*test*"))

    with pytest.raises(FileNotFoundError):
        command(cli, "test", "--device", "cpu")
    with pytest.raises(ValueError, match="test access refused"):
        gate.references(root, device="cpu")
    command(cli, "lock")
    with pytest.raises(FileExistsError):
        command(cli, "lock")
    command(cli, "test", "--device", "cpu")
    command(cli, "test", "--device", "cpu", "--config", str(OWN / "ablations-v1.json"))
    command(cli, "test", "--device", "cpu", "--config", str(OWN / "combined-v1.json"))
    combined = root / experiment.RUNS / "kd-noise-aware-cross-task-s1729/test.json"
    assert "morad2024" in json.loads(combined.read_text())  # No longer an ablation.
    registered = json.loads((root / experiment.RUNS / "kd-s42/test.json").read_text())
    assert {"ckb-ner", "kmr-pos@ud", "lid", "morad2024", "agackner"} <= set(registered)
    assert registered["morad2024"]["items"] == 1  # The masked word is not scored.
    ablation = json.loads(
        (root / experiment.RUNS / "kd-only-s1729/test.json").read_text()
    )
    assert set(ablation) == {"agackner"}
    with pytest.raises(FileExistsError):
        gate.test(root, "kd", 42, device="cpu")
    with pytest.raises(ValueError, match="test access refused"):
        gate.test(root, "sys-kd", 1729, device="cpu")
    for split in (
        "dev",
        "test",
    ):  # Results before the references are incomplete, not wrong.
        assert results.build(root, split)["missing_runs"] == []
    results.counts.cache_clear()
    # Two arms with three seeds, the untested teachers and AgaCKNER for one of them.
    assert len(gate.references(root, device="cpu")) == 6 + 4 + 1
    assert gate.references(root, device="cpu") == {}
    command(results, "test")
    table = json.loads((root / results.OUTPUT / "test.json").read_text())
    assert {r["question"] for r in table["comparisons"]} == {
        "D1",
        "D3",
        "D4",
        "D5",
        "D6",
    }
    assert {"kd", "kd-noise-aware"} <= set(table["propagation"]["systems"])
    chosen = json.loads((root / experiment.TEACHERS).read_text())["teachers"]
    assert set(table["teachers"]) == {t["run"] for t in chosen.values()}
    assert set(table["teachers"][chosen["ckb-ner"]["run"]]) == {"ckb-ner", "agackner"}
    assert set(table["scores"]["morad2024"]) == {
        "joint",
        "pos-donors-kmr",
        *results.STUDENTS,
    }
    command(posthoc)  # Registered scores must equal those of the main table.
    trimmed = json.loads(
        (root / results.OUTPUT / "punctuation-posthoc.json").read_text()
    )
    for arm in ("kd", "kd-cross-task"):
        ours, theirs = trimmed["systems"][arm], table["scores"]["agackner"][arm]
        assert ours["registered"]["mean"] == pytest.approx(theirs["mean"])
    command(audit)
    checked = json.loads((root / audit.OUTPUT).read_text())
    assert checked["passed"] and checked["scores_recomputed"] > 200
    report = root / experiment.RUNS / "kd-s7/test.json"
    value = json.loads(report.read_text())
    value["agackner"]["headline"] += 0.001
    report.write_text(json.dumps(value))
    assert list(audit.audit(root)["problems"]) == ["kd-s7"]
    # The completed study is read, never written.
    assert frozen == {
        p: sha256(p) for p in (root / study.RUNS).rglob("*") if p.is_file()
    }


def test_a_changed_teacher_or_text_is_refused(project):
    root, _ = project
    distill = experiment.load_config(root, OWN / "experiments-v1.json")[
        "distill_defaults"
    ]
    rows = synthetic_records(root, "ckb-ner", "train")
    first = experiment.targets(root, "ckb-ner", rows, distill, "cpu")
    cached = {
        p.name: sha256(p)
        for p in (root / "artifacts/distillation/soft-labels").iterdir()
    }
    again = experiment.targets(root, "ckb-ner", rows, distill, "cpu")
    assert all((a["teacher"] == b["teacher"]).all() for a, b in zip(first, again))
    assert cached == {
        p.name: sha256(p)
        for p in (root / "artifacts/distillation/soft-labels").iterdir()
    }
    rows[0]["tokens"][0] = "guherî"
    changed = experiment.targets(root, "ckb-ner", rows, distill, "cpu")
    assert (changed[0]["teacher"] != first[0]["teacher"]).any()
    path = root / teachers.LOCK
    lock = json.loads(path.read_text("utf-8"))
    lock["teachers"]["ckb-ner"]["model_sha256"] = "0" * 64
    path.write_text(json.dumps(lock))
    with pytest.raises(ValueError, match="differs from its lock"):
        experiment.teachers(root, distill)


def test_teacher_labels_and_trust_ignore_the_gold_labels_of_other_tasks(project):
    """Only the suspected labels themselves may change the trust in them."""
    root, _ = project
    config = experiment.load_config(root, OWN / "experiments-v1.json")
    distill = experiment.resolve(root, config, "kd-noise-aware", 7)["distill"]
    rows = synthetic_records(root, "ckb-ner", "train")
    arrays = experiment.targets(root, "ckb-ner", rows, distill, "cpu")
    for row, entry in zip(rows, arrays):
        total = entry["gold"] + entry["soft"] + entry["referee"]
        assert total == pytest.approx(1, abs=1e-5)  # Every word keeps weight one.
        assert entry["groups"].shape == (len(row["tokens"]), 4)
        assert (entry["groups"].sum(1) == pytest.approx(1, abs=1e-5)) and entry[
            "soft"
        ].max() <= 0.5
    unlabelled = [{**r, "labels": ["O"] * 4} for r in rows]
    other = experiment.targets(root, "ckb-ner", unlabelled, distill, "cpu")
    assert all((a["teacher"] == b["teacher"]).all() for a, b in zip(arrays, other))
    assert all((a["groups"] == b["groups"]).all() for a, b in zip(arrays, other))


def test_external_scoring_uses_the_registered_three_types():
    rows = [{"tokens": ["a", "b"], "labels": ["B-DATE", "B-PER"]}]
    assert external.score(rows, [["B-SPORT", "B-PER"]])["headline"] == 1.0
