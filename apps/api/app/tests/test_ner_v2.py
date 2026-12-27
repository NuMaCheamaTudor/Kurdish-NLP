"""V2 API contract and lazy loading; real offline smoke runs when installed."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from kurdish_nlp.ner import deployment

from app.config import DEFAULT_NER_V2_MODEL
from app.main import build_service, create_app
from app.services import spacy_models
from app.services.spacy_models import SpacyTaskModel
from app.tests.helpers import make_settings
from app.tests.test_tasks import TEXT, FakeNlp, pipeline_dir, spec


def v2_of(service):
    return next(m for m in service.task_models if m.spec.id == "sorani-ner-v2")


def test_lazy_loading_is_cached_and_thread_safe(tmp_path, monkeypatch):
    settings = make_settings(artifacts_dir=tmp_path, ner_v2_model_path=tmp_path / "bundle")
    service = build_service(settings)
    v2 = v2_of(service)
    calls = []

    def listed():
        models = client.get("/api/v1/models").json()["models"]
        return next(m for m in models if m["id"] == "sorani-ner-v2")

    def loader(_):
        calls.append(1)
        nlp = FakeNlp(["transformer", "ner"])
        nlp.meta["deployment"] = {"device": "cpu", "offset_unit": "unicode_code_points"}
        return nlp

    v2.loader = loader
    monkeypatch.setattr(deployment, "inspect_installation", lambda *a, **kw: {})
    with TestClient(create_app(settings, service)) as client:
        assert listed()["status"] == "installed"
        assert calls == [] and v2.nlp is None

        def request(_):
            return client.post(
                "/api/v1/analyze", json={"text": TEXT, "task": "entities", "language": "ckb"}
            )

        with ThreadPoolExecutor(max_workers=4) as executor:
            responses = list(executor.map(request, range(4)))
        assert all(response.status_code == 200 for response in responses)
        assert calls == [1]
        assert listed()["status"] == "ready"


def test_v2_missing_model_and_failed_load_are_graceful(tmp_path, monkeypatch):
    settings = make_settings(artifacts_dir=tmp_path, ner_v2_model_path=tmp_path / "absent")
    with TestClient(create_app(settings)) as client:
        models = client.get("/api/v1/models").json()["models"]
        v2 = next(m for m in models if m["id"] == "sorani-ner-v2")
        assert v2["status"] == "unavailable"
        assert "deployment install" in v2["unavailable_reasons"][0]
        response = client.post(
            "/api/v1/analyze", json={"text": TEXT, "task": "entities", "language": "ckb"}
        )
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "task_unavailable"
    service = build_service(settings)
    monkeypatch.setattr(deployment, "inspect_installation", lambda *a, **kw: {})
    v2_of(service).loader = lambda _: (_ for _ in ()).throw(
        deployment.DeploymentError("Model file failed its provenance SHA-256 check.")
    )
    with TestClient(create_app(settings, service)) as client:
        response = client.post(
            "/api/v1/analyze", json={"text": TEXT, "task": "entities", "language": "ckb"}
        )
        assert response.status_code == 503
        assert "SHA-256" in response.json()["error"]["details"]["reasons"][0]


def test_v2_without_its_runtime_is_not_listed_as_installed(tmp_path, monkeypatch):
    settings = make_settings(artifacts_dir=tmp_path, ner_v2_model_path=tmp_path / "bundle")
    monkeypatch.setattr(deployment, "inspect_installation", lambda *a, **kw: {})
    monkeypatch.setattr(spacy_models, "missing_packages", lambda *names: ["No spaCy."])
    with TestClient(create_app(settings)) as client:
        models = client.get("/api/v1/models").json()["models"]
        v2 = next(m for m in models if m["id"] == "sorani-ner-v2")
        assert v2["status"] == "unavailable" and v2["unavailable_reasons"] == ["No spaCy."]


def test_legacy_ner_and_kurmanji_grammar_remain_registered_and_selectable(tmp_path):
    settings = make_settings(artifacts_dir=tmp_path)
    service = build_service(settings)
    path = pipeline_dir(tmp_path, ["ner"])
    service.task_models.append(
        SpacyTaskModel(replace(spec(path), id="legacy-ner"), loader=lambda _: FakeNlp(["ner"]))
    )
    assert {m.spec.id for m in service.task_models} >= {
        "kurdish-ner-v1",
        "kurdish-pos-v1",
        "sorani-ner-v2",
    }
    with TestClient(create_app(settings, service)) as client:
        body = {"text": TEXT, "task": "entities", "language": "ckb", "task_model": "legacy-ner"}
        response = client.post("/api/v1/analyze", json=body)
        assert response.status_code == 200
        assert response.json()["entities"]["model"]["id"] == "legacy-ner"
        body["task_model"] = "unknown"
        assert (
            client.post("/api/v1/analyze", json=body).json()["error"]["code"]
            == "unknown_task_model"
        )


@pytest.mark.skipif(
    not DEFAULT_NER_V2_MODEL.is_dir(),
    reason="Install the verified Sorani NER v2 export to run the real smoke",
)
@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_real_offline_v2_api_smoke_offsets_and_cached_model(tmp_path, monkeypatch, device):
    pytest.importorskip("spacy_transformers")
    import socket

    import torch
    from spacy.language import Language
    from transformers import AutoModel

    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable in this process")
    torch.set_num_threads(4)
    settings = make_settings(
        artifacts_dir=tmp_path / "no-langid",
        ner_v2_model_path=DEFAULT_NER_V2_MODEL,
        ner_device=device,
    )
    service = build_service(settings)

    def forbidden(*a, **kw):
        pytest.fail(
            "Inference attempted network access, base-weight loading or model initialization"
        )

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(AutoModel, "from_pretrained", forbidden)
    monkeypatch.setattr(Language, "initialize", forbidden)
    monkeypatch.setattr(Language, "resume_training", forbidden)
    config_before = (DEFAULT_NER_V2_MODEL / "model/config.cfg").read_bytes()
    with TestClient(create_app(settings, service)) as client:
        v2 = v2_of(service)
        assert v2.nlp is None and v2.available
        for prefix in ("", "😀 "):
            text = prefix + deployment.SMOKE_TEXT
            response = client.post(
                "/api/v1/analyze", json={"text": text, "task": "entities", "language": "ckb"}
            )
            assert response.status_code == 200, response.text
            result = response.json()["entities"]
            assert result["model"]["id"] == "sorani-ner-v2"
            assert result["labels"] == deployment.LABELS
            assert result["metadata"]["archive_sha256"] == deployment.ARCHIVE_SHA256
            assert result["metadata"]["best_update"] == 800
            assert result["metadata"]["device"] == device
            pairs = {(e["text"], e["label"]) for e in result["entities"]}
            assert {("هەولێر", "LOC"), ("عێراق", "COUNTRY")} <= pairs
            for entity in result["entities"]:
                assert text[entity["start"] : entity["end"]] == entity["text"]
            loaded = v2_of(service).nlp
            assert loaded is not None
            if not prefix:
                original = loaded
            else:
                assert loaded is original
        assert (DEFAULT_NER_V2_MODEL / "model/config.cfg").read_bytes() == config_before
