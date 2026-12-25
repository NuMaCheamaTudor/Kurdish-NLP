"""Shared multitask bundle: discovery, routing, offsets and graceful failure."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from kurdish_nlp.multitask import inference

from app.config import DEFAULT_MULTITASK_MODEL
from app.main import build_service, create_app
from app.services import multitask_models
from app.services.multitask_models import SERVED
from app.tests.helpers import make_settings

KMR = "👋 Leyla Zana çû Amedê."
SCORE = {"headline": 0.5, "headline_metric": "micro entity F1", "records": 7}
MANIFEST = {
    "bundle_id": "demo-v1",
    "tasks": {
        "kmr-ner": ["O", "B-LOC", "I-LOC", "B-PER", "I-PER"],
        "ckb-ner": ["O", "B-PER", "I-PER"],
        "kmr-pos": ["NOUN"],
    },
    "training_releases": {"kmr-ner": "ner", "ckb-ner": "ner", "kmr-pos": "pos"},
    "test": {
        "kmr-ner": SCORE,
        "ckb-ner": SCORE,
        "kmr-pos": SCORE,
        "kmr-pos@ud": SCORE,
        "kmr-pos@bezeyni": SCORE,
    },
    "files": {"model.safetensors": "f" * 64},
}


class FakeTagger:
    manifest = MANIFEST

    def entities(self, text: str, task: str) -> list[dict]:
        start = text.index("Leyla")
        return [
            {
                "text": "Leyla Zana",
                "label": "PER",
                "start": start,
                "end": start + 10,
                "confidence": 0.75,
            }
        ]

    def tokens(self, text: str, task: str) -> list[dict]:
        return [{"text": "Leyla", "start": 2, "end": 7, "label": "NOUN", "confidence": 0.5}]


@pytest.fixture
def loads(monkeypatch):
    calls: list[str] = []

    def load(path, *, device, pinned):
        calls.append(device)
        return FakeTagger()

    monkeypatch.setattr(inference, "pinned_digest", lambda root, name: "0" * 64)
    monkeypatch.setattr(inference, "inspect", lambda path, pinned: MANIFEST)
    monkeypatch.setattr(inference.Tagger, "load", load)
    monkeypatch.setattr(multitask_models, "missing_packages", lambda *names: [])
    return calls


def client_for(tmp_path) -> TestClient:
    settings = make_settings(
        artifacts_dir=tmp_path / "none", multitask_model_path=tmp_path / "demo-v1"
    )
    return TestClient(create_app(settings))


def analyze(client: TestClient, task: str, language: str, **extra):
    body = {"text": KMR, "task": task, "language": language, **extra}
    return client.post("/api/v1/analyze", json=body)


def listed(client: TestClient) -> dict[str, dict]:
    return {m["id"]: m for m in client.get("/api/v1/models").json()["models"]}


def test_tasks_share_one_lazy_load_and_return_offsets(tmp_path, loads) -> None:
    with client_for(tmp_path) as client:
        assert listed(client)["multitask-kmr-ner"]["status"] == "installed"
        assert loads == []
        with ThreadPoolExecutor(max_workers=4) as executor:
            jobs = [("entities", "kmr"), ("grammar", "kmr")] * 2
            responses = list(executor.map(lambda job: analyze(client, *job), jobs))
        assert [r.status_code for r in responses] == [200] * 4
        assert loads == ["cpu"]
        result = responses[0].json()["entities"]
        entity = result["entities"][0]
        assert KMR[entity["start"] : entity["end"]] == entity["text"] == "Leyla Zana"
        assert entity["confidence"] == 0.75
        assert result["labels"] == ["LOC", "PER"]
        assert result["model"] == {
            "id": "multitask-kmr-ner",
            "name": "Kurmanji NER",
            "version": "1",
        }
        token = responses[1].json()["grammar"]["tokens"][0]
        assert token["pos"] == "NOUN" and token["confidence"] == 0.5
        assert token["lemma"] is None and token["dep"] is None and token["head"] is None
        assert listed(client)["multitask-kmr-ner"]["status"] == "ready"


def test_evaluations_keep_kurmanji_pos_varieties_apart(tmp_path, loads) -> None:
    with client_for(tmp_path) as client:
        models = listed(client)
        names = [e["dataset"] for e in models["multitask-kmr-pos"]["evaluations"]]
        assert names == ["pos (UD)", "pos (Bezeyni)"]
        assert models["multitask-ckb-ner"]["evaluations"][0]["labels"].startswith("Lexicon")
        # A task that the bundle lacks is reported, not served.
        missing = models["multitask-ckb-pos"]
        assert missing["status"] == "unavailable" and missing["evaluations"] == []
        assert analyze(client, "grammar", "ckb").json()["error"]["code"] == "unsupported_language"


def test_missing_or_unregistered_bundle_is_unavailable(tmp_path) -> None:
    with client_for(tmp_path) as client:
        model = listed(client)["multitask-kmr-ner"]
        assert model["status"] == "unavailable"
        assert "No released version" in model["unavailable_reasons"][0]
        assert analyze(client, "entities", "kmr").status_code == 503


def test_failed_verification_and_inference_errors_are_reported(tmp_path, loads, monkeypatch):
    def broken(self, text, task):
        raise RuntimeError("private text must not leak")

    with client_for(tmp_path) as client:
        monkeypatch.setattr(FakeTagger, "entities", broken)
        response = analyze(client, "entities", "kmr")
        assert response.status_code == 503 and "private" not in response.text
        assert response.json()["error"]["code"] == "task_inference_failed"

    def tampered(path, *, device, pinned):
        raise inference.BundleError("model.safetensors failed its SHA-256 check.")

    monkeypatch.setattr(inference.Tagger, "load", tampered)
    with client_for(tmp_path) as client:
        response = analyze(client, "entities", "kmr")
        assert response.status_code == 503
        assert "SHA-256" in response.json()["error"]["message"]
        assert listed(client)["multitask-kmr-ner"]["status"] == "unavailable"


def test_missing_runtime_is_reported_before_first_use(tmp_path, loads, monkeypatch) -> None:
    reason = ["Not installed in this Python environment: torch."]
    monkeypatch.setattr(multitask_models, "missing_packages", lambda *names: reason)
    with client_for(tmp_path) as client:
        model = listed(client)["multitask-kmr-ner"]
        assert model["status"] == "unavailable" and model["unavailable_reasons"] == reason
        assert loads == []


def test_validated_sorani_ner_stays_first_choice() -> None:
    ids = [m.spec.id for m in build_service(make_settings()).task_models]
    assert ids.index("sorani-ner-v2") < ids.index("multitask-ckb-ner")
    assert {f"multitask-{task}" for task in SERVED} <= set(ids)


@pytest.mark.skipif(not DEFAULT_MULTITASK_MODEL.is_dir(), reason="Multitask bundle not installed")
def test_real_bundle_serves_every_task_offline(tmp_path, monkeypatch) -> None:
    pytest.importorskip("torch")
    import socket

    monkeypatch.setattr(socket.socket, "connect", lambda *a: pytest.fail("network access"))
    monkeypatch.setitem(os.environ, "TOKENIZERS_PARALLELISM", "false")
    settings = make_settings(
        artifacts_dir=tmp_path / "none", multitask_model_path=DEFAULT_MULTITASK_MODEL
    )
    sorani = "😀 ئەمڕۆ لە هەولێر و عێراق کۆبوونەوەیەک بەڕێوەچوو."
    kurmanji = "😀 Leyla Zana îro li Amedê bi rojnamevanan re axivî."
    with TestClient(create_app(settings)) as client:
        for task, (kind, language, *_) in SERVED.items():
            text = sorani if language == "ckb" else kurmanji
            response = client.post(
                "/api/v1/analyze", json={"text": text, "task": kind, "language": language}
            )
            assert response.status_code == 200, response.text
            result = response.json()[kind]
            assert result["model"]["id"] == f"multitask-{task}"
            found = result["entities"] if kind == "entities" else result["tokens"]
            assert found
            for item in found:
                assert text[item["start"] : item["end"]] == item["text"]
                assert 0 < item["confidence"] <= 1
