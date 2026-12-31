"""The live WebSocket with the selected local models and a fixed recording."""

from __future__ import annotations

import struct

import pytest
from fastapi.testclient import TestClient
from kurdish_nlp.speech.audio import read_wav, to_pcm16

from app.config import REPO_ROOT
from app.main import create_app
from app.services.live import LiveService
from app.tests.helpers import make_settings

REASON = LiveService(REPO_ROOT).unavailable_reason()
pytestmark = pytest.mark.skipif(REASON is not None, reason=str(REASON))
RECORDING = REPO_ROOT / "tests" / "fixtures" / "speech" / "live-en-ro.wav"
URL = "/api/v1/live/ws"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    empty = tmp_path_factory.mktemp("artifacts")
    with TestClient(create_app(make_settings(artifacts_dir=empty, live=True))) as client:
        yield client


def send(socket, samples, first=0, last=None):
    last = len(samples) if last is None else last
    for at in range(first, last, 1600):
        block = samples[at : min(at + 1600, last)]
        socket.send_bytes(struct.pack("<I", at) + to_pcm16(block))


def ready(socket, **options) -> dict:
    socket.send_json({"type": "start", "targets": ["ckb", "kmr"], **options})
    while (message := socket.receive_json())["type"] == "loading":
        pass
    assert message["type"] == "ready", message
    return message


def rest(socket) -> list[dict]:
    events = []
    while not events or events[-1]["type"] != "done":
        events.append(socket.receive_json())
        assert events[-1]["type"] != "error", events[-1]
    return events


def check(events):
    finals = [e for e in events if e["type"] == "final"]
    assert [f["language"] for f in finals] == ["en", "ro"]
    assert "disease" in finals[0]["text"] and "July" in finals[0]["text"]
    assert "satelit" in finals[1]["text"]
    assert finals[0]["end"] <= finals[1]["start"]
    texts = {(e["segment"], e["target"]): e["text"] for e in events if e["type"] == "translation"}
    assert len(texts) == 4
    for (_, target), text in texts.items():
        arabic = sum("\u0600" <= c <= "\u06ff" for c in text) / len(text)
        assert arabic > 0.6 if target == "ckb" else arabic == 0


def test_two_languages_become_kurdish_subtitles(client):
    samples = read_wav(RECORDING)
    with client.websocket_connect(URL) as socket:
        ready(socket)
        send(socket, samples)
        socket.send_json({"type": "stop"})
        check(rest(socket))
    status = client.get("/api/v1/live").json()
    assert status["loaded"]
    licenses = {m["role"]: (m["license"], m["commercial_use"]) for m in status["models"]}
    assert licenses["Translation"] == ("CC-BY-NC-4.0", False)
    assert licenses["Speech recognition"][0] == licenses["Voice activity"][0] == "MIT"


def test_a_dropped_connection_loses_and_repeats_nothing(client):
    samples = read_wav(RECORDING)
    middle = 5 * 16000
    events = []
    with client.websocket_connect(URL) as socket:
        name = ready(socket)["session"]
        send(socket, samples, 0, middle)
        while not events or events[-1]["type"] != "partial":
            events.append(socket.receive_json())
    seen = max(e.get("seq", 0) for e in events)
    with client.websocket_connect(URL) as socket:
        again = ready(socket, resume={"session": name, "seq": seen})
        assert again["resumed"] and again["received"] == middle
        send(socket, samples, middle - 16000)  # One second twice, as a careful client does.
        socket.send_json({"type": "stop"})
        check(events + rest(socket))


def test_silence_stays_silent(client):
    samples = read_wav(RECORDING)[:1600].repeat(100)  # Quiet noise before the first word.
    with client.websocket_connect(URL) as socket:
        ready(socket)
        send(socket, samples)
        socket.send_json({"type": "stop"})
        assert not [e for e in rest(socket) if e["type"] in ("partial", "final")]
