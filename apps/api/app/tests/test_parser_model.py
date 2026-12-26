"""The Sorani parser in the Grammar task: routing, offsets, trees and failures."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from kurdish_nlp.parsing import inference

from app.config import DEFAULT_PARSER_MODEL
from app.main import create_app
from app.services import multitask_models, parser_model
from app.tests.helpers import make_settings

TEXT = "من هاتم. تۆ؟"
SCORE = {"headline": 0.9, "headline_metric": "LAS", "records": 500}
MANIFEST = {
    "bundle_id": "sorani-parser-v1",
    "tasks": {},
    "training_release": "treebank",
    "test": {"las": SCORE},
    "files": {"model.safetensors": "f" * 64},
}


def word(text, start, head, dep):
    return {
        "text": text, "start": start, "end": start + len(text), "pos": "NOUN",
        "morph": {"Number": "Sing"}, "dep": dep, "head": head, "confidence": 0.5,
    }  # fmt: skip


class FakeParser:
    def parse(self, text):
        return {
            "sentences": [{"start": 0, "end": 8}, {"start": 9, "end": 12}],
            "tokens": [
                word("من", 0, 1, "nsubj"),
                word("هاتم", 3, 1, "root"),
                word(".", 7, 1, "punct"),
                word("تۆ", 9, 3, "root"),
                word("؟", 11, 3, "punct"),
            ],
        }


def client_for(path) -> TestClient:
    return TestClient(
        create_app(make_settings(artifacts_dir=path.parent / "none", parser_model_path=path))
    )


def analyze(client, **extra):
    body = {"text": TEXT, "task": "grammar", "language": "ckb", **extra}
    return client.post("/api/v1/analyze", json=body)


@pytest.fixture
def installed(monkeypatch):
    monkeypatch.setattr(parser_model.ParserBundle, "_pinned", lambda self: "0" * 64)
    monkeypatch.setattr("kurdish_nlp.multitask.inference.inspect", lambda path, pinned: MANIFEST)
    monkeypatch.setattr(multitask_models, "missing_packages", lambda *names: [])
    monkeypatch.setattr(
        inference.SoraniParser, "load", lambda path, *, device, pinned: FakeParser()
    )


def test_a_tree_keeps_offsets_sentences_and_features(tmp_path, installed) -> None:
    with client_for(tmp_path / "sorani-parser-v1") as client:
        found = analyze(client).json()["grammar"]
        assert found["model"]["id"] == "sorani-parser" and found["model"]["version"] == "1"
        for token in found["tokens"]:
            assert TEXT[token["start"] : token["end"]] == token["text"]
        assert [t["head"] for t in found["tokens"]] == [1, 1, 1, 3, 3]
        assert found["tokens"][0]["morph"] == {"Number": "Sing"}
        assert [TEXT[s["start"] : s["end"]] for s in found["sentences"]] == ["من هاتم.", "تۆ؟"]
        models = {m["id"]: m for m in client.get("/api/v1/models").json()["models"]}
        assert models["sorani-parser"]["evaluations"] == [
            {
                "dataset": "treebank", "metric": "LAS", "score": 0.9, "records": 500,
                "labels": "Human-verified labels",
            }
        ]  # fmt: skip


def test_errors_do_not_repeat_the_text(tmp_path, installed, monkeypatch) -> None:
    def broken(self, text):
        raise RuntimeError(text)

    monkeypatch.setattr(FakeParser, "parse", broken)
    with client_for(tmp_path / "sorani-parser-v1") as client:
        response = analyze(client)
        assert response.status_code == 503 and "هاتم" not in response.text


def test_an_unregistered_parser_is_unavailable(tmp_path) -> None:
    with client_for(tmp_path / "unknown-v1") as client:
        assert analyze(client).status_code == 503


def test_the_real_parser_builds_trees_offline(tmp_path, monkeypatch) -> None:
    if not DEFAULT_PARSER_MODEL.is_dir():
        pytest.skip("sorani-parser-v1 is not installed")
    pytest.importorskip("torch")
    import socket

    monkeypatch.setattr(socket.socket, "connect", lambda *a: pytest.fail("network access"))
    text = "😀 ئەمڕۆ لە هەولێر کۆبوونەوەیەک بەڕێوەچوو. منداڵەکان دەخوێنن."
    with client_for(DEFAULT_PARSER_MODEL) as client:
        found = analyze(client, text=text).json()["grammar"]
    assert len(found["sentences"]) == 2
    for token in found["tokens"]:
        assert text[token["start"] : token["end"]] == token["text"]
    roots = [t for t in found["tokens"] if t["head"] == t["index"]]
    assert len(roots) == 2 and all(t["dep"] == "root" for t in roots)
