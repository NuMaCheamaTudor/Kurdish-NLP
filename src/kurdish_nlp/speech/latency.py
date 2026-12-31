"""Latency and resources of the live system, measured from outside through its WebSocket.

    python -m kurdish_nlp.speech.latency [--port 8011]

Starts its own server, plays development recordings at the speed of a microphone and
notes when each message arrives. Definitions: docs/research/speech-protocol.md.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

from . import data, scoring
from .audio import to_pcm16
from .benchmark import RESULTS, config, make_stream, one_per_sentence, write
from .resources import Sampler, footprint, machine
from .segmenter import SAMPLE_RATE
from .session import LANGUAGES, TARGETS

STEP = SAMPLE_RATE // 10


async def play(url: str, audio: np.ndarray, *, live: bool, ahead: float = 30.0) -> dict:
    """Send a stream. Returns its events with arrival times, on the clock of the audio."""
    from websockets.asyncio.client import connect

    events, progress = [], asyncio.Event()
    done = {"processed": 0}
    async with connect(url, max_size=None) as socket:
        start = {"type": "start", "source": "auto", "targets": list(TARGETS)}
        await socket.send(json.dumps(start))
        while (first := json.loads(await socket.recv()))["type"] != "ready":
            if first["type"] == "error":
                raise RuntimeError(first["message"])
        began = time.perf_counter()

        async def listen() -> None:
            async for message in socket:
                event = json.loads(message)
                if event["type"] == "error":
                    raise RuntimeError(event["message"])
                if event["type"] == "ack":
                    done["processed"] = event["processed"]
                    progress.set()
                else:
                    events.append(event | {"at": time.perf_counter() - began})

        listener = asyncio.create_task(listen())
        for at in range(0, len(audio), STEP):
            if live:
                # A block exists only after its last sample was spoken.
                wait = (at + STEP) / SAMPLE_RATE - (time.perf_counter() - began)
                await asyncio.sleep(max(0.0, wait))
            while at + STEP - done["processed"] > ahead * SAMPLE_RATE:
                progress.clear()
                await progress.wait()
            block = to_pcm16(audio[at : at + STEP])
            await socket.send(struct.pack("<I", at) + block)
        await socket.send(json.dumps({"type": "stop"}))
        await listener
    return {"events": events, "seconds": time.perf_counter() - began}


def measure(
    events: list[dict], spoken: dict[int, tuple[float, float]]
) -> dict[str, list]:
    """Waiting times per segment. ``spoken``: first and last speech frame in seconds."""
    first_text, first_subtitle, text, subtitle = {}, {}, {}, {}
    for event in events:
        segment, at = event.get("segment"), event["at"]
        if segment not in spoken:
            continue
        begin, end = spoken[segment]
        if event["type"] in ("partial", "final"):
            first_text.setdefault(segment, at - begin)
        if event["type"] in ("draft", "translation"):
            first_subtitle.setdefault(segment, at - begin)
        if event["type"] == "final":
            text[segment] = at - end
        if event["type"] == "translation":
            subtitle[segment] = at - end  # The later of the two languages stays.
    return {
        "first_text": list(first_text.values()),
        "first_subtitle": list(first_subtitle.values()),
        "final_text": list(text.values()),
        "final_subtitle": list(subtitle.values()),
    }


def speech_times(
    root: Path, audio: np.ndarray, silence: int
) -> dict[int, tuple[float, float]]:
    """Where the segmenter hears speech. It is deterministic, so the server cuts the same."""
    from .checkpoints import verify
    from .engines import SileroVad
    from .segmenter import FRAME, Closed, Opened, Segmenter, SegmenterConfig, frames

    vad = SileroVad(verify("silero-vad-v6.3", root) / "silero_vad.onnx")
    settings = SegmenterConfig(min_silence_ms=silence)
    segmenter, begins, spoken = Segmenter(settings), {}, {}
    padded = np.concatenate([audio, np.zeros(-len(audio) % FRAME, np.float32)])
    changes = []
    for at in range(0, len(padded), FRAME):
        changes += segmenter.push(vad(padded[at : at + FRAME]))
    changes += segmenter.flush()
    previous = 0
    for change in changes:
        if isinstance(change, Opened):
            # The segment begins a little before the first frame with speech.
            lead = frames(settings.padding_ms) * FRAME if change.start > previous else 0
            begins[change.id] = change.start + lead
        elif isinstance(change, Closed):
            previous = change.end
            spoken[change.id] = (
                begins[change.id] / SAMPLE_RATE,
                change.speech_end / SAMPLE_RATE,
            )
    return spoken


def server(root: Path, port: int) -> subprocess.Popen:
    environment = os.environ | {"PYTHONPATH": str(root / "src")}
    process = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn", "app.main:app", "--app-dir", "apps/api",
            "--port", str(port), "--log-level", "warning",
        ],
        cwd=root, env=environment,
    )  # fmt: skip
    for _ in range(240):
        if process.poll() is not None:
            raise SystemExit("The server did not start")
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/v1/live", timeout=2
            ) as r:
                status = json.load(r)
            if not status["available"]:
                process.terminate()
                raise SystemExit(status["reason"])
            return process
        except OSError:
            time.sleep(0.5)
    process.terminate()
    raise SystemExit("The server did not answer")


def run(root: Path, port: int) -> None:
    import psutil

    if (root / RESULTS / "latency.json").exists():
        raise SystemExit("Latency results already exist")
    settings = config(root)
    lock = json.loads(
        (root / "configs/speech/selection-v1.lock.json").read_text("utf-8")
    )
    silence = lock["chosen"]["min_silence_ms"]
    psutil.cpu_percent()
    process = server(root, port)
    url = f"ws://127.0.0.1:{port}/api/v1/live/ws"
    try:
        time.sleep(5)  # Startup is over; what remains is the load of other programs.
        before = {
            "cpu_percent_of_one_core": psutil.cpu_percent(5)
            * (psutil.cpu_count() or 1),
            "server_megabytes_text_models_only": round(
                footprint(process.pid)["megabytes"]
            ),
        }
        with Sampler(process.pid) as idle:
            time.sleep(10)
        started = time.perf_counter()
        warm = np.zeros(SAMPLE_RATE, np.float32)
        asyncio.run(play(url, warm, live=False))
        loading = time.perf_counter() - started
        languages, waits = {}, {}
        for language in LANGUAGES:
            records = one_per_sentence(
                data.speech(root, language, "dev"),
                settings["latency"]["sentences"],
                settings["seed"],
            )
            audio, _ = make_stream(root, records, settings)
            spoken = speech_times(root, audio, silence)
            with Sampler(process.pid) as live_load:
                played = asyncio.run(play(url, audio, live=True))
            with Sampler(process.pid) as file_load:
                fast = asyncio.run(play(url, audio, live=False))
            waits[language] = measure(played["events"], spoken)
            seconds = len(audio) / SAMPLE_RATE
            finals = [e for e in played["events"] if e["type"] == "final"]
            languages[language] = {
                "audio_seconds": round(seconds, 1),
                "segments_expected": len(spoken),
                "segments_final": len(finals),
                "waits_seconds": {
                    k: scoring.spread(v) for k, v in waits[language].items()
                },
                "segment_seconds": scoring.spread([b - a for a, b in spoken.values()]),
                "real_time_factor_as_file": round(fast["seconds"] / seconds, 3),
                "load_live": live_load.summary(),
                "load_as_file": file_load.summary(),
            }
    finally:
        process.terminate()
        process.wait(20)
    together = {k: [x for w in waits.values() for x in w[k]] for k in waits["en"]}
    overall = {k: scoring.spread(v) for k, v in together.items()}
    limits = settings["latency"]["claim"]
    factor = max(x["real_time_factor_as_file"] for x in languages.values())
    checks = {
        "median_subtitle_s": overall["final_subtitle"]["median"]
        <= limits["median_subtitle_s"],
        "p95_subtitle_s": overall["final_subtitle"]["p95"] <= limits["p95_subtitle_s"],
        "median_first_text_s": overall["first_text"]["median"]
        <= limits["median_first_text_s"],
        "real_time_factor": factor < limits["real_time_factor"],
    }
    write(
        root,
        "latency",
        {
            "machine": machine(),
            "targets": list(TARGETS),
            "before": before,
            "idle": idle.summary(),
            "load_models_seconds": round(loading, 1),
            "overall_waits_seconds": overall,
            "languages": languages,
            "claim": {
                "limits": limits,
                "met": checks,
                "near_real_time": all(checks.values()),
            },
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    run(args.root, args.port)


if __name__ == "__main__":
    main()
