"""The live WebSocket with scripted models: protocol, limits, resuming and privacy."""

from __future__ import annotations

import json
import logging
import struct
import threading
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from kurdish_nlp.speech.audio import to_pcm16
from kurdish_nlp.speech.session import Detection, Transcript
from starlette.websockets import WebSocketDisconnect

from app.main import create_app
from app.services.live import Engines, LiveService
from app.tests.helpers import make_settings

URL = "/api/v1/live/ws"
RATE = 16000
TONE = 0.2 * np.sin(np.arange(RATE) / 5).astype(np.float32)
QUIET = np.zeros(RATE, np.float32)


class Recognizer:
    def __init__(self) -> None:
        self.gate = threading.Event()
        self.gate.set()
        self.broken = False

    def detect(self, audio) -> Detection:
        return Detection({"en": 0.1, "ro": 0.8}, "ro", 0.8)

    def transcribe(self, audio, language, *, partial=False) -> Transcript:
        assert self.gate.wait(10)
        if self.broken and not partial:
            raise RuntimeError("secret words")
        seconds = round(len(audio) / RATE)
        return Transcript(f"{language} secret words {seconds}", 0.9)


class Translator:
    def translate(self, text, language, targets, *, draft=False):
        return {t: f"{t}:{text}" for t in targets}


@pytest.fixture
def recognizer() -> Recognizer:
    return Recognizer()


@pytest.fixture
def service(recognizer):
    vad = lambda: lambda frame: float(np.abs(frame).mean() > 0.01)
    return LiveService(Path("/nonexistent"), engines=Engines(vad, recognizer, Translator()))


@pytest.fixture
def client(tmp_path, service):
    app = create_app(make_settings(artifacts_dir=tmp_path), live_service=service)
    with TestClient(app) as client:
        yield client


def audio(start: int, samples: np.ndarray) -> bytes:
    return struct.pack("<I", start) + to_pcm16(samples)


def begin(socket, **options) -> dict:
    socket.send_json({"type": "start", **options})
    message = socket.receive_json()
    assert message["type"] == "ready", message
    return message


def speak(socket, at: int = 0, *, seconds: int = 1) -> int:
    for sound in [TONE] * seconds + [QUIET]:
        socket.send_bytes(audio(at, sound))
        at += len(sound)
    return at


def until(socket, kind: str) -> list[dict]:
    events = []
    while not events or events[-1]["type"] != kind:
        events.append(socket.receive_json())
        assert events[-1]["type"] != "error" or kind == "error", events[-1]
    return events


def of(events, kind):
    return [e for e in events if e["type"] == kind]


def test_status_lists_languages_and_never_stores_audio(client):
    status = client.get("/api/v1/live").json()
    assert status["available"] and status["stores_audio"] is False
    assert {x["nllb_code"] for x in status["sources"]} == {"eng_Latn", "ron_Latn"}
    directions = {x["nllb_code"]: x["direction"] for x in status["targets"]}
    assert directions == {"ckb_Arab": "rtl", "kmr_Latn": "ltr"}


def test_switched_off_server_says_so_and_keeps_the_rest(tmp_path):
    with TestClient(create_app(make_settings(artifacts_dir=tmp_path))) as client:
        status = client.get("/api/v1/live").json()
        assert not status["available"] and "switched off" in status["reason"]
        assert client.get("/health").status_code in (200, 503)
        with client.websocket_connect(URL) as socket:
            socket.send_json({"type": "start"})
            error = socket.receive_json()
            assert (error["type"], error["code"]) == ("error", "unavailable")


def test_speech_becomes_one_final_text_with_both_translations(client):
    with client.websocket_connect(URL) as socket:
        begin(socket, targets=["kmr", "ckb"])
        speak(socket, seconds=2)
        socket.send_json({"type": "stop"})
        events = until(socket, "done")
    (final,) = of(events, "final")
    assert final["language"] == "ro" and final["language_source"] == "detected"
    assert final["text"].startswith("ro secret words")
    translations = of(events, "translation")
    assert [t["target"] for t in translations] == ["ckb", "kmr"]
    assert translations[0]["text"] == f"ckb:{final['text']}"
    numbers = [e["seq"] for e in events if "seq" in e]
    assert numbers == sorted(set(numbers))


def test_manual_language_is_not_detected(client):
    with client.websocket_connect(URL) as socket:
        begin(socket, source="en")
        speak(socket)
        socket.send_json({"type": "stop"})
        (final,) = of(until(socket, "done"), "final")
    assert (final["language"], final["language_source"]) == ("en", "manual")


def test_configure_changes_the_next_segment(client):
    with client.websocket_connect(URL) as socket:
        begin(socket, source="en", targets=["ckb"])
        at = speak(socket)
        first = until(socket, "translation")
        socket.send_json({"type": "configure", "source": "ro", "targets": ["kmr"]})
        speak(socket, at)
        socket.send_json({"type": "stop"})
        rest = until(socket, "done")
    assert of(first, "translation")[0]["target"] == "ckb"
    assert of(rest, "final")[0]["language"] == "ro"
    assert [t["target"] for t in of(rest, "translation")] == ["kmr"]


def test_pause_finishes_the_sentence(client):
    with client.websocket_connect(URL) as socket:
        begin(socket)
        socket.send_bytes(audio(0, TONE))
        socket.send_json({"type": "pause"})
        assert of(until(socket, "translation"), "final")


def test_reconnection_sends_what_was_missed_and_nothing_twice(client, recognizer):
    recognizer.gate.clear()
    with client.websocket_connect(URL) as socket:
        ready = begin(socket, targets=["ckb"])
        end = speak(socket)
        socket.receive_json()
    recognizer.gate.set()  # The result arrives while nobody is connected.
    with client.websocket_connect(URL) as socket:
        again = begin(socket, resume={"session": ready["session"], "seq": 0})
        assert again["resumed"] and again["received"] == end
        # The client repeats audio that it is not sure about.
        socket.send_bytes(audio(0, TONE))
        socket.send_bytes(audio(RATE, QUIET))
        socket.send_json({"type": "stop"})
        events = until(socket, "done")
    assert len(of(events, "final")) == 1
    assert len(of(events, "translation")) == 1


def test_events_already_seen_are_not_replayed(client):
    with client.websocket_connect(URL) as socket:
        ready = begin(socket)
        speak(socket)
        last = until(socket, "translation")[-1]["seq"]
    with client.websocket_connect(URL) as socket:
        begin(socket, resume={"session": ready["session"], "seq": last})
        socket.send_json({"type": "stop"})
        events = until(socket, "done")
    assert not of(events, "final") and not of(events, "translation")


def test_a_new_connection_takes_over_from_a_dead_one(client):
    with client.websocket_connect(URL) as old:
        ready = begin(old)
        with client.websocket_connect(URL) as new:
            begin(new, resume={"session": ready["session"], "seq": 0})
            with pytest.raises(WebSocketDisconnect) as closed:
                while True:
                    old.receive_json()
            assert closed.value.code == 4409
            speak(new)
            new.send_json({"type": "stop"})
            assert of(until(new, "done"), "final")


def test_unknown_session_and_too_many_sessions(client):
    with client.websocket_connect(URL) as socket:
        socket.send_json({"type": "start", "resume": {"session": "nope", "seq": 0}})
        assert socket.receive_json()["code"] == "unknown_session"
    with client.websocket_connect(URL) as a, client.websocket_connect(URL) as b:
        begin(a)
        begin(b)
        with client.websocket_connect(URL) as c:
            c.send_json({"type": "start"})
            assert c.receive_json()["code"] == "busy"


def test_a_reloaded_page_does_not_have_to_wait(client, service):
    names = []
    for _ in range(service.MAX_SESSIONS + 2):
        with client.websocket_connect(URL) as socket:
            names.append(begin(socket)["session"])
            speak(socket)
    assert list(service.runs) == names[-service.MAX_SESSIONS :]
    with client.websocket_connect(URL) as socket:  # The newest can still come back.
        begin(socket, resume={"session": names[-1], "seq": 0})


def test_an_abandoned_session_is_forgotten(client, service):
    service.KEEP_SECONDS = 0.05
    with client.websocket_connect(URL) as socket:
        begin(socket)
        assert len(service.runs) == 1
    for _ in range(100):
        if not service.runs:
            break
        client.get("/api/v1/live")
        threading.Event().wait(0.02)
    assert not service.runs


@pytest.mark.parametrize(
    ("message", "code"),
    [
        ("not json", "invalid_message"),
        (json.dumps({"type": "dance"}), "invalid_message"),
        (json.dumps({"type": "pause", "extra": 1}), "invalid_message"),
        (json.dumps({"type": "configure", "source": "xx"}), "invalid_source"),
        (json.dumps({"type": "configure", "targets": []}), "invalid_targets"),
        (b"abc", "invalid_audio"),
        (b"\0" * 7, "invalid_audio"),
        (b"\0" * (4 + 2 * 2 * RATE + 2), "invalid_audio"),
        (audio(200 * RATE, TONE), "invalid_audio"),
    ],
)
def test_bad_messages_end_the_session_with_a_reason(client, service, message, code):
    with client.websocket_connect(URL) as socket:
        begin(socket)
        socket.send_text(message) if isinstance(message, str) else socket.send_bytes(message)
        assert until(socket, "error")[-1]["code"] == code
        with pytest.raises(WebSocketDisconnect):
            socket.receive_json()
    assert not service.runs


def test_foreign_pages_are_refused(client):
    foreign = {"origin": "https://evil.example"}
    with pytest.raises(WebSocketDisconnect), client.websocket_connect(URL, headers=foreign):
        pass
    with client.websocket_connect(URL, headers={"origin": "http://localhost:5173"}) as socket:
        begin(socket)


def test_a_failing_model_costs_one_segment_only(client, recognizer):
    recognizer.broken = True
    with client.websocket_connect(URL) as socket:
        begin(socket)
        at = speak(socket)
        assert until(socket, "discard")[-1]["reason"] == "failed"
        recognizer.broken = False
        speak(socket, at)
        socket.send_json({"type": "stop"})
        assert of(until(socket, "done"), "final")


def test_spoken_words_never_reach_the_log(client, recognizer, caplog):
    caplog.set_level(logging.DEBUG)
    recognizer.broken = True
    with client.websocket_connect(URL) as socket:
        begin(socket)
        at = speak(socket)
        until(socket, "discard")
        recognizer.broken = False
        speak(socket, at)
        socket.send_json({"type": "stop"})
        until(socket, "done")
    ours = [r.getMessage() for r in caplog.records if r.name.startswith("kurdish_nlp")]
    assert ours and not any("secret" in line for line in ours)
