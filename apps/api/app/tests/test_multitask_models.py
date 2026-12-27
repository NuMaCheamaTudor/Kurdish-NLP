"""Shared multitask bundle: discovery, routing, offsets and graceful failure."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from kurdish_nlp.multitask import inference

from app.config import (
    DEFAULT_DISTILLED_MODEL,
    DEFAULT_MULTITASK_MODEL,
    DEFAULT_SORANI_V3_MODEL,
    DEFAULT_UNIFIED_MODEL,
)
from app.main import build_service, create_app
from app.services import multitask_models
from app.services.multitask_models import DISTILLED, SERVED, SORANI_V3, UNIFIED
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


def test_distilled_models_are_a_separate_later_choice(tmp_path, loads, monkeypatch) -> None:
    human = {**MANIFEST, "test": MANIFEST["test"] | {"agackner": SCORE | {"headline": 0.25}}}
    monkeypatch.setattr(inference, "inspect", lambda path, pinned: human)
    settings = make_settings(
        artifacts_dir=tmp_path / "none",
        multitask_model_path=tmp_path / "demo-v1",
        distilled_model_path=tmp_path / "student-v1",
    )
    with TestClient(create_app(settings)) as client:
        ids = list(listed(client))
        assert ids.index("multitask-kmr-ner") < ids.index("distilled-kmr-ner")
        body = analyze(client, "entities", "kmr").json()
        assert body["entities"]["model"]["id"] == "multitask-kmr-ner"
        body = analyze(client, "entities", "kmr", task_model="distilled-kmr-ner").json()
        assert body["entities"]["model"]["name"] == "Kurmanji NER (distilled)"
        assert loads == ["cpu", "cpu"]  # Two bundles, each loaded once.
        # The score on human labels stands next to the one on automatic labels.
        scores = listed(client)["distilled-ckb-ner"]["evaluations"]
        assert [(e["score"], e["labels"]) for e in scores] == [
            (0.5, "Lexicon-generated labels"),
            (0.25, "Manual labels"),
        ]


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


def test_order_of_preference() -> None:
    ids = [m.spec.id for m in build_service(make_settings()).task_models]
    assert len(ids) == len(set(ids))
    assert ids[:3] == ["sorani-ner-v3", "unified-kmr-pos", "sorani-ner-v2"]
    assert ids.index("sorani-ner-v2") < ids.index("multitask-ckb-ner")
    assert {f"multitask-{task}" for task in SERVED} <= set(ids)
    assert max(ids.index(f"multitask-{t}") for t in SERVED) < ids.index("distilled-kmr-ner")
    # For its other tasks nobody gets the unified model without choosing it.
    newest = [*(f"unified-{t}" for t in UNIFIED if t != "kmr-pos"), "sorani-parser"]
    assert ids[-len(newest) :] == newest


ALL_TASKS = {
    **MANIFEST,
    "tasks": {**MANIFEST["tasks"], "ckb-ner-v3": ["O", "B-GEO", "I-GEO"], "ckb-pos": ["NOUN"]},
    "training_releases": {**MANIFEST["training_releases"], "ckb-ner-v3": "ner", "ckb-pos": "pos"},
    "test": {**MANIFEST["test"], "ckb-ner-v3": SCORE, "ckb-pos": SCORE},
}
BUNDLES = {
    "sorani_v3_model_path": "v3",
    "multitask_model_path": "joint",
    "distilled_model_path": "student",
    "unified_model_path": "unified",
}
DEFAULTS = {
    ("entities", "ckb"): "sorani-ner-v3",
    ("entities", "kmr"): "multitask-kmr-ner",
    ("grammar", "ckb"): "multitask-ckb-pos",
    ("grammar", "kmr"): "unified-kmr-pos",
}


@pytest.fixture
def studio(tmp_path, loads, monkeypatch):
    """A client factory with all shared bundles; ``without`` disables or removes some."""
    monkeypatch.setattr(FakeTagger, "manifest", ALL_TASKS)
    missing: set[str] = set()

    def inspect(path, pinned):
        if path.name in missing:
            raise inference.BundleError("The model bundle is not installed.")
        return ALL_TASKS

    monkeypatch.setattr(inference, "inspect", inspect)

    def client(disabled: tuple[str, ...] = (), absent: tuple[str, ...] = ()) -> TestClient:
        missing.update(absent)
        paths = {k: None if v in disabled else tmp_path / v for k, v in BUNDLES.items()}
        return TestClient(create_app(make_settings(artifacts_dir=tmp_path / "none", **paths)))

    return client


def answered_by(client: TestClient, task: str, language: str, **extra) -> str:
    response = analyze(client, task, language, **extra)
    assert response.status_code == 200, response.text
    return response.json()[task]["model"]["id"]


def test_only_kurmanji_pos_goes_to_the_unified_model(studio, loads) -> None:
    with studio() as client:
        assert {job: answered_by(client, *job) for job in DEFAULTS} == DEFAULTS
        assert loads == ["cpu"] * 3  # v3, joint and unified; the student stays unloaded.
        # The registry names the same models.
        marked = {i for i, m in listed(client).items() if m["default"]}
        assert marked == set(DEFAULTS.values())
        # Both Kurmanji models can still be chosen, and one load serves the whole bundle.
        for name in ("multitask-kmr-pos", "distilled-kmr-pos", "unified-kmr-pos"):
            assert answered_by(client, "grammar", "kmr", task_model=name) == name
        assert answered_by(client, "entities", "kmr", task_model="unified-kmr-ner")
        assert loads == ["cpu"] * 4


@pytest.mark.parametrize("how", ["disabled", "absent"])
def test_the_joint_model_replaces_a_missing_unified_model(studio, how) -> None:
    with studio(**{how: ("unified",)}) as client:
        expected = DEFAULTS | {("grammar", "kmr"): "multitask-kmr-pos"}
        assert {job: answered_by(client, *job) for job in DEFAULTS} == expected
        models = listed(client)
        assert models["multitask-kmr-pos"]["default"] is True
        assert models["unified-kmr-pos"]["default"] is False
        assert models["unified-kmr-pos"]["status"] == "unavailable"


def test_a_damaged_default_hands_over_on_the_first_request(studio, monkeypatch) -> None:
    def load(path, *, device, pinned):
        if path.name == "unified":
            raise inference.BundleError("model.safetensors failed its SHA-256 check.")
        return FakeTagger()

    monkeypatch.setattr(inference.Tagger, "load", load)
    with studio() as client:
        # Its weights are read on first use only, so it still counts as the default.
        assert listed(client)["unified-kmr-pos"]["default"] is True
        assert answered_by(client, "grammar", "kmr") == "multitask-kmr-pos"
        models = listed(client)
        assert models["unified-kmr-pos"]["status"] == "unavailable"
        assert "SHA-256" in models["unified-kmr-pos"]["unavailable_reasons"][0]
        assert models["multitask-kmr-pos"]["default"] is True
        # Whoever asks for the damaged model gets an error, never another model's answer.
        chosen = analyze(client, "grammar", "kmr", task_model="unified-kmr-pos")
        assert chosen.status_code == 503
    with studio() as client:
        chosen = analyze(client, "grammar", "kmr", task_model="unified-kmr-pos")
        assert chosen.status_code == 503 and "SHA-256" in chosen.json()["error"]["message"]


def test_without_any_working_model_the_default_explains_itself(studio, monkeypatch) -> None:
    def load(path, *, device, pinned):
        raise inference.BundleError(f"{path.name} failed its SHA-256 check.")

    monkeypatch.setattr(inference.Tagger, "load", load)
    with studio() as client:
        response = analyze(client, "grammar", "kmr")
        assert response.status_code == 503
        assert response.json()["error"]["message"].startswith("unified failed")


def test_an_inference_error_is_not_hidden_by_another_model(studio, monkeypatch) -> None:
    def broken(self, text, task):
        raise RuntimeError("private text must not leak")

    with studio() as client:
        monkeypatch.setattr(FakeTagger, "tokens", broken)
        response = analyze(client, "grammar", "kmr")
        assert response.status_code == 503 and "private" not in response.text
        assert response.json()["error"]["code"] == "task_inference_failed"
        assert "(unified)" in response.json()["error"]["message"]


def test_the_specialist_and_the_unified_model_are_two_bundles(tmp_path, loads, monkeypatch):
    v3 = ["O", "B-GEO", "I-GEO", "B-PER", "I-PER"]
    manifest = {
        **MANIFEST,
        "tasks": {**MANIFEST["tasks"], "ckb-ner-v3": v3},
        "training_releases": {**MANIFEST["training_releases"], "ckb-ner-v3": "karim"},
        "test": {**MANIFEST["test"], "ckb-ner-v3": SCORE, "agackner": SCORE | {"headline": 0.4}},
    }
    monkeypatch.setattr(inference, "inspect", lambda path, pinned: manifest)
    monkeypatch.setattr(FakeTagger, "manifest", manifest)
    settings = make_settings(
        artifacts_dir=tmp_path / "none",
        sorani_v3_model_path=tmp_path / "v3",
        unified_model_path=tmp_path / "unified-v2",
    )
    text = "Leyla Zana لە هەولێر"
    with TestClient(create_app(settings)) as client:
        for name in ("sorani-ner-v3", "unified-ckb-ner-v3", "sorani-ner-v3"):
            body = {"text": text, "task": "entities", "language": "ckb", "task_model": name}
            result = client.post("/api/v1/analyze", json=body).json()["entities"]
            assert result["model"]["id"] == name and result["labels"] == ["GEO", "PER"]
        assert loads == ["cpu", "cpu"]
        scores = listed(client)["sorani-ner-v3"]["evaluations"]
        assert [(e["dataset"], e["score"]) for e in scores] == [
            ("karim", 0.5),
            ("sorani-ner-external-v1.0 (AgaCKNER)", 0.4),
        ]


@pytest.mark.parametrize(
    ("served", "prefix", "setting", "path"),
    [
        (SERVED, "multitask-", "multitask_model_path", DEFAULT_MULTITASK_MODEL),
        (DISTILLED, "distilled-", "distilled_model_path", DEFAULT_DISTILLED_MODEL),
        (SORANI_V3, "sorani-ner-v3", "sorani_v3_model_path", DEFAULT_SORANI_V3_MODEL),
        (UNIFIED, "unified-", "unified_model_path", DEFAULT_UNIFIED_MODEL),
    ],
    ids=["joint", "distilled", "sorani-v3", "unified"],
)
def test_real_bundle_serves_every_task_offline(
    tmp_path, monkeypatch, served, prefix, setting, path
):
    if not path.is_dir():
        pytest.skip(f"{path.name} is not installed")
    pytest.importorskip("torch")
    import socket

    monkeypatch.setattr(socket.socket, "connect", lambda *a: pytest.fail("network access"))
    monkeypatch.setitem(os.environ, "TOKENIZERS_PARALLELISM", "false")
    settings = make_settings(artifacts_dir=tmp_path / "none", **{setting: path})
    sorani = "😀 ئەمڕۆ لە هەولێر و عێراق کۆبوونەوەیەک بەڕێوەچوو."
    kurmanji = "😀 Leyla Zana îro li Amedê bi rojnamevanan re axivî."
    with TestClient(create_app(settings)) as client:
        for task, (kind, language, *_) in served.items():
            text = sorani if language == "ckb" else kurmanji
            response = client.post(
                "/api/v1/analyze", json={"text": text, "task": kind, "language": language}
            )
            assert response.status_code == 200, response.text
            result = response.json()[kind]
            assert result["model"]["id"] == (f"{prefix}{task}" if prefix.endswith("-") else prefix)
            found = result["entities"] if kind == "entities" else result["tokens"]
            assert found
            for item in found:
                assert text[item["start"] : item["end"]] == item["text"]
                assert 0 < item["confidence"] <= 1


def test_real_kurmanji_pos_default_and_its_fallback(tmp_path) -> None:
    for path in (DEFAULT_UNIFIED_MODEL, DEFAULT_MULTITASK_MODEL):
        if not path.is_dir():
            pytest.skip(f"{path.name} is not installed")
    pytest.importorskip("torch")
    text = "Ehmed û Leyla li Amedê dijîn û li zanîngehê dixebitin."
    paths = {"artifacts_dir": tmp_path / "none", "multitask_model_path": DEFAULT_MULTITASK_MODEL}
    body = {"text": text, "task": "grammar", "language": "kmr"}
    for unified, expected in (
        (DEFAULT_UNIFIED_MODEL, "unified-kmr-pos"),
        (tmp_path / "kurdish-unified-v2", "multitask-kmr-pos"),
    ):
        settings = make_settings(**paths, unified_model_path=unified)
        with TestClient(create_app(settings)) as client:
            result = client.post("/api/v1/analyze", json=body).json()["grammar"]
            assert result["model"]["id"] == expected
            tokens = result["tokens"]
            assert "".join(t["text"] for t in tokens) == text.replace(" ", "")
            assert all(text[t["start"] : t["end"]] == t["text"] for t in tokens)
