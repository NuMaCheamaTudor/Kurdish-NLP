"""The whole evaluation path with a tiny model and synthetic records.

The real test sets are evaluated once. An error in that path would otherwise show
up only then. Every step runs through its command-line entry point, in the order
given in HANDOVER.md.
"""

import importlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("sklearn")

from test_multitask import FakeTokenizer, synthetic_records, tiny

from kurdish_nlp.multitask import (
    audit,
    classical,
    experiment,
    external,
    propagation,
    results,
)
from kurdish_nlp.ner.dataset import sha256

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = Path("configs/multitask")
ARMS = (
    "single-ckb-ner", "single-kmr-ner", "single-ckb-pos", "single-kmr-pos",
    "pos-donors-kmr", "pos-shared", "joint",
)  # fmt: skip
HAS_CRF = importlib.util.find_spec("pycrfsuite") is not None


def human_labels(*_):
    """AgaCKNER has types, such as DATE, that no trained head knows."""
    return [
        {
            "id": f"aga-{i}",
            "tokens": ["w1", "w2", "w3", "w4"],
            "labels": ["B-PER", "O", "B-LOC", "B-DATE"],
        }
        for i in range(4)
    ]


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project folder with two seeds of the arms that the primary tests need."""
    (tmp_path / CONFIGS).mkdir(parents=True)
    (tmp_path / "docs/research").mkdir(parents=True)
    protocol = "docs/research/evaluation-protocol.md"
    shutil.copyfile(ROOT / protocol, tmp_path / protocol)
    for name in audit.CONFIGS:
        config = json.loads((ROOT / CONFIGS / name).read_text("utf-8"))
        if name.startswith("experiments"):
            config["seeds"] = [1729, 42]
            config["arms"] = {a: config["arms"][a] for a in ARMS}
        (tmp_path / CONFIGS / name).write_text(json.dumps(config))
    encoder = tmp_path / "encoder"
    tiny(["kmr-ner"]).encoder.config.save_pretrained(encoder)
    for name in (
        "experiment",
        "audit",
        "classical",
        "crf",
        "external",
        "propagation",
        "results",
        "errors",
    ):
        module = importlib.import_module(f"kurdish_nlp.multitask.{name}")
        monkeypatch.setattr(module, "records", synthetic_records)
    monkeypatch.setattr(experiment, "tokenizer_for", lambda root: FakeTokenizer())
    monkeypatch.setattr(experiment, "base_encoder", lambda root: encoder)
    monkeypatch.setattr(
        experiment, "build_model", lambda root, c: tiny(list(c["train"]))
    )
    monkeypatch.setattr(external, "load", human_labels)
    monkeypatch.setattr(propagation, "load", human_labels)
    monkeypatch.setattr(
        external, "released_v2",
        lambda root, device: lambda rows: [["O"] * len(r["tokens"]) for r in rows],
    )  # fmt: skip

    def command(module, *args):
        full = importlib.import_module(f"kurdish_nlp.multitask.{module}")
        monkeypatch.setattr(sys, "argv", [module, *args, "--root", str(tmp_path)])
        full.main()

    return tmp_path, command


def test_documented_commands_run_from_training_to_test_tables(project, capsys):
    root, command = project
    command("__main__", "run", "--device", "cpu")
    command("classical", "dev")
    with pytest.raises(FileNotFoundError):
        command("__main__", "test", "--device", "cpu")
    with pytest.raises(ValueError, match="selection lock"):
        command("classical", "test")
    runs = root / "artifacts/multitask/runs"
    command("errors", "summary")
    summary = (root / "docs/research/results/errors-dev.md").read_text("utf-8")
    assert all(f"`{arm}`" in summary for arm in ARMS) and "Language ID" in summary
    before = {p: sha256(p) for p in runs.rglob("*") if p.is_file()}
    assert not [p for p in before if "test" in p.name]

    command("__main__", "lock")
    command("__main__", "test", "--device", "cpu")
    command("classical", "test")
    if HAS_CRF:
        command("crf", "test")
    command("external", "--device", "cpu")

    # Testing adds files and changes nothing that existed before.
    assert all(sha256(p) == digest for p, digest in before.items())
    first = {p: sha256(p) for p in runs.rglob("test.json")}
    assert len(first) == 2 * len(ARMS)
    capsys.readouterr()
    command("__main__", "test", "--device", "cpu")
    assert capsys.readouterr().out.count("SKIP") == len(first)
    assert first == {p: sha256(p) for p in runs.rglob("test.json")}

    result = results.build(root, "test")
    assert result["missing_runs"] == [] and result["ablations"] == []
    assert len(result["primary"]) == 4
    assert all(
        0 <= r["p_holm"] <= 1 and r["seeds"] == [42, 1729] for r in result["primary"]
    )
    systems = 1 + HAS_CRF
    assert len(result["against_baselines"]) == 4 * systems
    # Lexicon and linear on two pools, the released model, and four neural runs.
    assert len(result["external"]) == 4 + 1 + 4
    command("propagation")
    traced = json.loads((root / propagation.RESULT).read_text("utf-8"))
    assert len(traced) == len(result["external"])
    text = results.markdown(result)
    assert "test data" in text and "Missing runs" not in text

    checked = audit.runs_audit(root, "test", weights=True)
    assert checked["passed"], checked["problems"]
    assert checked["runs_checked"] == 2 * len(ARMS)


def test_changed_weights_never_reach_the_test_set(project):
    root, command = project
    command("__main__", "run", "single-kmr-ner", "--seeds", "42", "--device", "cpu")
    command("__main__", "lock", "single-kmr-ner", "--seeds", "42")
    directory = experiment.run_directory(root, "single-kmr-ner", 42)
    report = json.loads((directory / "run.json").read_text("utf-8"))
    weights = directory / "model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-1] + b"\x01")
    with pytest.raises(ValueError, match="weights changed"):
        experiment.test(root, "single-kmr-ner", 42, device="cpu")
    report["model_sha256"] = sha256(weights)  # A matching run file does not help.
    (directory / "run.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="selection lock"):
        experiment.test(root, "single-kmr-ner", 42, device="cpu")
    assert not list(directory.glob("*test*"))
    assert classical.LOCK == experiment.LOCK
