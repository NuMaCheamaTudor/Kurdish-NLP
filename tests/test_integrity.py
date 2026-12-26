import json
from pathlib import Path

import pytest

from kurdish_nlp import integrity

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path("configs/integrity/completed-study-v1.json")


def test_every_kind_of_change_is_found(tmp_path):
    folder = tmp_path / "runs"
    folder.mkdir()
    for name in ("a", "b", "c"):
        (folder / name).write_text(name)
    output = Path("manifest.json")
    integrity.build(tmp_path, output, ["runs"])
    with pytest.raises(FileExistsError):
        integrity.build(tmp_path, output, ["runs"])
    assert integrity.verify(tmp_path, output, hashes=True)["intact"]
    (folder / "a").write_text("x")  # Same size: only the hash can tell.
    (folder / "b").unlink()
    (folder / "d").write_text("new")
    quick = integrity.verify(tmp_path, output)
    assert (quick["changed"], quick["missing"], quick["unlisted"]) == (
        [],
        ["runs/b"],
        ["runs/d"],
    )
    full = integrity.verify(tmp_path, output, hashes=True)
    assert full["changed"] == ["runs/a"] and not full["intact"]


def test_manifest_agrees_with_the_earlier_locks():
    files = json.loads((ROOT / MANIFEST).read_text("utf-8"))["files"]
    runs = json.loads((ROOT / "configs/multitask/selection-v1.lock.json").read_text())[
        "runs"
    ]
    for name, run in runs.items():
        path = f"artifacts/multitask/runs/{name}/model.safetensors"
        assert files[path]["sha256"] == run["model_sha256"]
    sources = json.loads((ROOT / "configs/corpora/sources.lock.json").read_text())[
        "sources"
    ]
    # Sources added after the study carry their own retrieval date or access rule.
    first = [s for s in sources.values() if not {"retrieved", "access"} & set(s)]
    assert len(first) == 8
    for source in first:
        for name, spec in source["files"].items():
            assert files[f"{source['directory']}/{name}"]["sha256"] == spec["sha256"]


def test_teachers_are_the_runs_in_the_manifest():
    files = json.loads((ROOT / MANIFEST).read_text("utf-8"))["files"]
    lock = json.loads(
        (ROOT / "configs/distillation/teachers-v1.lock.json").read_text("utf-8")
    )
    for teacher in lock["teachers"].values():
        path = f"artifacts/multitask/runs/{teacher['run']}/model.safetensors"
        assert files[path]["sha256"] == teacher["model_sha256"]


@pytest.mark.skipif(
    not (ROOT / "artifacts/multitask/runs").is_dir(), reason="artifacts not present"
)
def test_completed_study_is_complete_on_this_machine():
    assert integrity.verify(ROOT, MANIFEST)["intact"]
