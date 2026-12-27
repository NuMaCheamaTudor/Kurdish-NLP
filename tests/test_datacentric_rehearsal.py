"""Every registered run of the data-centric study, from training to the audit.

Tiny random models and synthetic records. The real runs take hours and the real
held-out sets are opened once, so an error must show up here first.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from safetensors.torch import load_file
from test_datacentric import synthetic
from test_multitask import FakeTokenizer, tiny

from kurdish_nlp.datacentric import (
    audit,
    experiment,
    export,
    gate,
    results,
    selection,
    tasks,
    teachers,
)
from kurdish_nlp.multitask import external
from kurdish_nlp.multitask.inference import inspect
from kurdish_nlp.multitask.tasks import HEADS, TASKS

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs/datacentric"
pytestmark = pytest.mark.skipif(
    len(list(CONFIGS.glob("*-v1.json"))) < 5, reason="configurations are not final"
)


def fake_teacher(root, run, task, rows, *, device="auto"):
    """Random but fixed distributions stand in for runs of the earlier studies."""
    labels = HEADS[TASKS[task].head]
    rng = np.random.default_rng(len(run))
    result = {}
    for row in rows:
        p = rng.dirichlet(np.ones(len(labels)) / 4, len(row["tokens"]))
        result[row["id"]] = np.log(np.maximum(p, 1e-6)).astype(np.float32)
    return result


@pytest.fixture
def project(tmp_path, monkeypatch):
    shutil.copytree(CONFIGS, tmp_path / "configs/datacentric")
    for lock in (gate.LOCK, export.REGISTRY):  # The rehearsal writes its own.
        (tmp_path / lock).unlink(missing_ok=True)
    for path in (tmp_path / "configs/datacentric").glob("*-v1.json"):
        config = json.loads(path.read_text("utf-8"))
        config["defaults"] |= {"epochs": 1, "batch_size": 4}
        path.write_text(json.dumps(config))
        for teacher in config["teachers"].values():
            for run in teacher["runs"]:
                folder = experiment.find_run(tmp_path, run)
                if not run.startswith("datacentric/"):
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder / "run.json").write_text('{"model_sha256": "old"}')
    (tmp_path / gate.PROTOCOL).parent.mkdir(parents=True)
    shutil.copyfile(ROOT / gate.PROTOCOL, tmp_path / gate.PROTOCOL)

    def build(root, config):
        model = tiny(list(config["train"]))
        model.encoder.embeddings.word_embeddings.weight.requires_grad_(False)
        return model

    human = [
        {
            "id": f"aga-{i}",
            "tokens": ["ava", "Azad", "."],
            "labels": ["O", "B-PER", "O"],
        }
        for i in range(4)
    ]
    # As in the release, the test part holds no automatic copies.
    karim = [r for r in synthetic(tmp_path, "ckb-ner-v3", "test") if "copy_of" not in r]
    monkeypatch.setattr(experiment.study, "build_model", build)
    monkeypatch.setattr(experiment, "tokenizer_for", lambda root: FakeTokenizer())
    monkeypatch.setattr(tasks, "records", synthetic)
    monkeypatch.setattr(teachers, "run_log_probs", fake_teacher)
    monkeypatch.setattr(
        gate, "load", lambda _, name, __: human if name == external.RELEASE else karim
    )
    morad = [{"id": "m-1", "tokens": ["roj", "Wan"], "labels": ["NOUN", None]}]
    monkeypatch.setattr(gate.gold, "morad", lambda root: (morad, {}))
    monkeypatch.setattr(
        external,
        "released_v2",
        lambda root, device: lambda rows: [["B-PER"] + ["O"] * (len(r["tokens"]) - 1) for r in rows],
    )  # fmt: skip
    monkeypatch.setattr(gate, "EARLIER", ())
    stored = [{"id": r["id"], "labels": ["B-LOC", "B-PER", "I-PER"]} for r in human]
    monkeypatch.setattr(
        results.distilled,
        "guesses",
        lambda root, run, name, split: stored if name == "agackner" else None,
    )
    for cached in (results.rows_of, results.counts):
        cached.cache_clear()
    # The baseline of the first study, as its own files report it.
    for seed in selection.SEEDS:
        folder = tmp_path / f"artifacts/multitask/runs/pos-donors-kmr-s{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        scores = {b: {"headline": 0.5} for b in selection.POS}
        value = {"model_sha256": "old", "development": scores}
        (folder / "run.json").write_text(json.dumps(value))
    return tmp_path


def test_registered_runs_from_training_to_the_audited_test_scores(project, monkeypatch):
    root = project
    for path in (*gate.CONFIGS, gate.ABLATIONS, gate.CONTROLS):
        config = experiment.load_config(root, path)
        for arm in config["arms"]:
            for seed in config["seeds"]:
                experiment.run(root, path, arm, seed, device="cpu")
    with pytest.raises(FileNotFoundError):
        gate.test(root, "unified", 1729, device="cpu")
    with pytest.raises(ValueError, match="lock is missing"):
        gate.references(root, device="cpu")
    frozen = gate.lock(root)
    with pytest.raises(FileExistsError):
        gate.lock(root)
    for entry in frozen["runs"].values():
        gate.test(root, entry["arm"], entry["seed"], device="cpu")
    with pytest.raises(ValueError, match="not in the selection lock"):
        gate.test(root, "unified", 5, device="cpu")
    with pytest.raises(FileExistsError):
        gate.test(root, "unified", 1729, device="cpu")
    assert gate.references(root, device="cpu") == [gate.RELEASED]
    assert gate.references(root, device="cpu") == []

    value = results.build(root)
    assert not value["missing_runs"]
    assert set(value["scores"]["agackner"]) >= {
        "datacentric/unified",
        "datacentric/ner-text",
    }
    assert "datacentric/pos-text" in value["scores"]["morad2024"]
    assert gate.RELEASED in value["scores"]["karim3"]
    questions = {row["question"] for row in value["comparisons"]}
    assert questions >= {"C2", "C3", "C5", "C6", "C8"}
    assert value["default_rule"]
    # The full stop inside the stored entity must not count.
    assert value["scores"]["agackner"][gate.RELEASED]["recall"] == 1
    assert "| `datacentric/unified` |" in results.markdown(value)
    (root / results.OUTPUT).mkdir(parents=True)
    (root / results.OUTPUT / "test.json").write_text(json.dumps(value))
    checked = audit.audit(root, weights=True)
    assert checked["passed"], checked["problems"]
    assert checked["runs_checked"] == len(frozen["runs"]) + 2 + 6
    # Ablations and controls have development scores only and cannot be tested.
    with pytest.raises(ValueError, match="not in the selection lock"):
        gate.test(root, "cross-trust-full", 1729, device="cpu")
    weights = [v["weight"] for v in selection.ablations(root)["arms"].values()]
    assert weights == [0, 0.25, 0.5, 1]
    with pytest.raises(ValueError, match="not in the selection lock"):
        gate.test(root, "ner-copies-4", 1729, device="cpu")
    controls = selection.controls(root)
    assert len(controls) == 2 + 3 * 3
    for row in controls:
        assert row["difference"] == pytest.approx(row["means"][0] - row["means"][1])
        for arm, mean in zip((row["left"], row["right"]), row["means"], strict=True):
            boards = [row["board"]]
            stored = [
                selection.recorded(root, f"datacentric/{arm}-s{s}", boards, "cpu")
                for s in selection.SEEDS
            ]
            assert mean == pytest.approx(np.mean([v[row["board"]] for v in stored]))

    # A bundle for the Studio is complete and carries the scores of its own run.
    encoder = root / "encoder"
    encoder.mkdir()
    settings = tiny(["lid"]).encoder.config.to_json_string()
    (encoder / "config.json").write_text(settings)
    for name in export.TOKENIZER_FILES:
        (encoder / name).write_text("{}")
    monkeypatch.setattr(experiment.study, "base_encoder", lambda _: encoder)
    target = root / "models/multitask/test-v1"
    manifest = export.export(root, "unified", 1729, target)
    export.register(root, manifest)
    pinned = json.loads((root / export.REGISTRY).read_text())["test-v1"]
    assert inspect(target, verify_files=True, pinned=pinned) == manifest
    assert "kmr-pos-glossed" not in manifest["tasks"]
    assert "ckb-ner-v3" in manifest["respelled"] and "lid" not in manifest["respelled"]
    unified = value["scores"]["karim"]["datacentric/unified"]["seeds"]["1729"]
    assert manifest["test"]["ckb-ner-v3"]["headline"] == unified
    assert manifest["test"]["kmr-pos@ud"]["records"] == 3
    stored = load_file(target / "model.safetensors")
    assert experiment.FROZEN in stored
    with pytest.raises(FileExistsError):
        export.export(root, "unified", 1729, target)

    # The audit must notice a changed score and changed predictions.
    value["scores"]["agackner"]["datacentric/unified"]["seeds"]["42"] += 0.01
    (root / results.OUTPUT / "test.json").write_text(json.dumps(value))
    file = (
        experiment.run_directory(root, "pos-text", 7) / "predictions-test-kmr-pos.jsonl"
    )
    file.write_text(file.read_text() + "\n")
    monkeypatch.setattr(
        audit, "read", lambda p: [json.loads(x) for x in p.open() if x.strip()]
    )
    problems = audit.audit(root)["problems"]
    assert set(problems) == {"datacentric/unified-s42", "pos-text-s7"}
