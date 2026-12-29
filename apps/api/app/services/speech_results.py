"""Collects the tracked result files of the speech study into one answer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.schemas.live import SpeechResults


def _read(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text("utf-8")) if path.is_file() else None


def speech_results(folder: Path) -> SpeechResults | None:
    """None before anything was measured. Parts that are missing stay empty."""
    recognition = _read(folder / "test-recognition.json")
    chosen = next(iter(recognition["scores"]), None) if recognition else None
    candidates = []
    for path in sorted((folder / "dev").glob("timing-*.json")):
        timing = _read(path)
        name = timing["checkpoint"]
        score = _read(folder / "dev" / f"recognition-{name}-greedy.json")
        if score is None:
            continue
        final = timing["seconds"]["final"]
        candidates.append(
            {
                "checkpoint": name,
                "mean_wer": score["mean_wer"],
                "median_seconds": final["median"],
                "p95_seconds": final["p95"],
                "peak_megabytes": timing["peak_megabytes"],
                "file_megabytes": timing["file_megabytes"],
                "chosen": name == chosen,
            }
        )
    if not candidates and not recognition:
        return None
    return SpeechResults.model_validate(
        {
            "candidates": sorted(candidates, key=lambda c: c["file_megabytes"]),
            "recognition": [
                score | {"checkpoint": name, "language": language, "chosen": name == chosen}
                for name, languages in (recognition or {"scores": {}})["scores"].items()
                for language, score in languages.items()
            ],
            **_translation(folder),
            "latency": _latency(_read(folder / "latency.json")),
        }
    )


def _translation(folder: Path) -> dict[str, list]:
    written = _read(folder / "test-translation.json")
    live = (_read(folder / "test-stream.json") or {"scores": {}})["scores"]
    rows = []
    for pair, score in (written or {"scores": {}})["scores"].items():
        source, target = pair.split("-")
        heard = live.get(source, {}).get(target)
        extra = {}
        if heard:
            extra = {
                "live": heard["live"],
                "true_transcript": heard["from_true_transcript"],
                "live_minus_true_transcript": heard["live_minus_true_transcript"],
            }
        rows.append({"source": source, "target": target, "written": score, **extra})
    streams = [
        {
            "language": language,
            "language_correct": score["language_correct"],
            "without_text": score["without_text"],
            **{k: score["recognition"][k] for k in ("wer", "interval_95", "recordings")},
        }
        for language, score in live.items()
    ]
    return {"translation": rows, "streams": streams}


def _latency(value: dict[str, Any] | None) -> dict[str, Any] | None:
    if value is None:
        return None
    each = lambda pick: {name: pick(x) for name, x in value["languages"].items()}
    return {
        "chip": value["machine"]["chip"],
        "memory_gb": value["machine"]["memory_gb"],
        "waits_seconds": value["overall_waits_seconds"],
        "limits": value["claim"]["limits"],
        "near_real_time": value["claim"]["near_real_time"],
        "real_time_factor": each(lambda x: x["real_time_factor_as_file"]),
        "cpu_mean": each(lambda x: x["load_live"]["cpu_mean"]),
        "gpu_mean": each(lambda x: x["load_live"]["gpu_mean"]),
        "gpu_idle": value["idle"]["gpu_mean"],
        "memory_max_mb": each(lambda x: x["load_live"]["memory_max_mb"]),
    }
