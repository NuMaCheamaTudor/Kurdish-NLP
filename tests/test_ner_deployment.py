"""Installation/security tests use tiny synthetic bytes, never replacement weights."""

import json
import stat
import sys
import zipfile
from types import SimpleNamespace

import pytest

from kurdish_nlp.ner import deployment
from kurdish_nlp.ner.colab_artifacts import hashes
from kurdish_nlp.ner.dataset import sha256


@pytest.fixture
def export(tmp_path, monkeypatch):
    import hashlib

    archive = tmp_path / "source.zip"
    manifest = tmp_path / "source-manifest.json"
    payload = {
        "config.cfg": b"synthetic config",
        "transformer/model": b"synthetic test bytes",
    }
    provenance = {
        "model_name": "synthetic-test-model",
        "model_files": {n: hashlib.sha256(b).hexdigest() for n, b in payload.items()},
        "run_id": "fixture",
        "best_update": 800,
        "training_finished_at_update": 1400,
        "dev_entity_f1": 0.8783928845,
        "test_entity_f1": 0.869034,
    }

    def write(members=None):
        with zipfile.ZipFile(archive, "w") as stream:
            for name, data in members or payload.items():
                stream.writestr("synthetic-test-model/" + name, data)
        provenance["archive_sha256"] = sha256(archive)
        manifest.write_text(json.dumps(provenance))
        monkeypatch.setattr(deployment, "ARCHIVE_SHA256", sha256(archive))
        monkeypatch.setattr(deployment, "PROVENANCE_SHA256", sha256(manifest))

    write()
    return archive, manifest, tmp_path / "installed", write


def test_installation_preserves_sources_and_refuses_overwrite(export):
    archive, manifest, destination, _ = export
    before = {p.name: sha256(p) for p in (archive, manifest)}
    deployment.install(archive, manifest, destination)
    provenance = deployment.inspect_installation(destination, verify_files=True)
    assert hashes(destination / "model") == provenance["model_files"]
    assert (destination / "provenance.json").read_bytes() == manifest.read_bytes()
    installed = hashes(destination)
    with pytest.raises(FileExistsError, match="immutable"):
        deployment.install(archive, manifest, destination)
    assert hashes(destination) == installed
    assert {p.name: sha256(p) for p in (archive, manifest)} == before


@pytest.mark.parametrize("source", ["archive", "manifest"])
def test_source_digest_is_pinned_before_installation(export, source):
    archive, manifest, destination, _ = export
    (archive if source == "archive" else manifest).write_bytes(b"corrupted")
    with pytest.raises(deployment.DeploymentError, match="SHA-256"):
        deployment.install(archive, manifest, destination)
    assert not destination.exists()


@pytest.mark.parametrize(
    "kind", ["changed", "missing", "extra", "duplicate", "symlink"]
)
def test_manifest_member_integrity_and_atomic_failure(export, kind):
    archive, manifest, destination, write = export
    members = [
        ("config.cfg", b"synthetic config"),
        ("transformer/model", b"synthetic test bytes"),
    ]
    if kind == "changed":
        members[1] = ("transformer/model", b"corrupt weights")
    elif kind == "missing":
        members.pop()
    elif kind == "extra":
        members.append(("unlisted", b"extra"))
    elif kind == "duplicate":
        members.append(members[0])
    else:
        member = zipfile.ZipInfo("synthetic-test-model/transformer/model")
        member.external_attr = (stat.S_IFLNK | 0o777) << 16
        # write() prepends the prefix; construct the symlink after its regular fixture.
        write(members)
        with zipfile.ZipFile(archive, "w") as stream:
            stream.writestr("synthetic-test-model/config.cfg", b"synthetic config")
            stream.writestr(member, b"synthetic test bytes")
        provenance = json.loads(manifest.read_text())
        provenance["archive_sha256"] = sha256(archive)
        manifest.write_text(json.dumps(provenance))
        deployment.ARCHIVE_SHA256 = sha256(archive)
        deployment.PROVENANCE_SHA256 = sha256(manifest)
    if kind != "symlink":
        if kind == "duplicate":
            with pytest.warns(UserWarning, match="Duplicate name"):
                write(members)
        else:
            write(members)
    with pytest.raises(deployment.DeploymentError):
        deployment.install(archive, manifest, destination)
    assert not destination.exists()
    assert not list(destination.parent.glob(".ner-install-*"))


@pytest.mark.parametrize(
    "name", ["../escape", "/absolute", "a/../../escape", "a\\escape", "a//b"]
)
def test_unsafe_archive_paths_are_rejected(name):
    with pytest.raises(deployment.DeploymentError, match="Unsafe"):
        deployment._safe_name(name)


@pytest.mark.parametrize(
    "member", ["model/transformer/model", "provenance.json", "deployment.json"]
)
def test_changed_installed_files_are_rejected(export, member):
    archive, manifest, destination, _ = export
    deployment.install(archive, manifest, destination)
    (destination / member).write_bytes(b"tampered")
    with pytest.raises(deployment.DeploymentError):
        deployment.inspect_installation(destination, verify_files=True)


def test_opening_the_folder_in_finder_does_not_disable_the_model(export):
    archive, manifest, destination, _ = export
    deployment.install(archive, manifest, destination)
    for folder in (destination, destination / "model", destination / "model/transformer"):
        (folder / ".DS_Store").write_bytes(b"view settings")
    assert deployment.inspect_installation(destination, verify_files=True)
    (destination / "model" / "extra").write_bytes(b"")
    with pytest.raises(deployment.DeploymentError, match="unexpected"):
        deployment.inspect_installation(destination)


def test_missing_installation_has_actionable_error(tmp_path):
    with pytest.raises(deployment.DeploymentError, match="deployment install"):
        deployment.inspect_installation(tmp_path / "absent")


def test_loader_restores_embedded_encoder_with_inference_overrides(export, monkeypatch):
    archive, manifest, destination, _ = export
    deployment.install(archive, manifest, destination)
    monkeypatch.setattr(deployment, "check_runtime", lambda: None)
    calls = []
    transformer = SimpleNamespace(
        config=SimpleNamespace(model_type="xlm-roberta"),
        parameters=lambda: iter([SimpleNamespace(device=SimpleNamespace(type="cpu"))]),
    )
    nlp = SimpleNamespace(
        pipe_names=["transformer", "ner"],
        get_pipe=lambda name: (
            SimpleNamespace(labels=deployment.LABELS)
            if name == "ner"
            else SimpleNamespace(model=SimpleNamespace(transformer=transformer))
        ),
        meta={},
    )

    def load(path, *, config):
        calls.append((path, config))
        return nlp

    monkeypatch.setitem(
        sys.modules, "spacy", SimpleNamespace(require_cpu=lambda: None, load=load)
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    assert deployment.load_pipeline(destination) is nlp
    path, config = calls[0]
    assert path == destination / "model"
    assert config["components.transformer.model.name"].startswith("embedded://")
    assert deployment.ENCODER["revision"] in config["components.transformer.model.name"]
    assert config["components.transformer.model.mixed_precision"] is False
    assert config["paths.train"] is None and config["paths.dev"] is None
    assert nlp.meta["deployment"]["device"] == "cpu"
    assert nlp.meta["deployment"]["best_update"] == 800


def test_runtime_rejects_incompatible_dependency(monkeypatch):
    monkeypatch.setattr(deployment.sys, "version_info", (3, 12, 3))
    monkeypatch.setattr(deployment.importlib.metadata, "version", lambda _: "0.0.0")
    with pytest.raises(deployment.DeploymentError, match="spacy==3.8.7"):
        deployment.check_runtime()


@pytest.mark.parametrize("device", ["mps", "cuda", "invalid"])
def test_unavailable_device_has_explicit_error(export, monkeypatch, device):
    archive, manifest, destination, _ = export
    deployment.install(archive, manifest, destination)
    monkeypatch.setattr(deployment, "check_runtime", lambda: None)
    monkeypatch.setattr(deployment.platform, "system", lambda: "Darwin")
    monkeypatch.setitem(sys.modules, "spacy", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))
        ),
    )
    with pytest.raises(deployment.DeploymentError):
        deployment.load_pipeline(destination, device=device)


def test_encoder_identity_matches_the_frozen_training_lock():
    from pathlib import Path

    lock = json.loads(
        (
            Path(__file__).resolve().parents[1] / "configs/ner/encoder-v2.json"
        ).read_text()
    )
    assert deployment.ENCODER["repo_id"] == lock["repo_id"]
    assert deployment.ENCODER["revision"] == lock["revision"]
