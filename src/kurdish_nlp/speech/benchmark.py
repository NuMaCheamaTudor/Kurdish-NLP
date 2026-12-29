"""Benchmarks of the speech study (docs/research/speech-protocol.md).

    python -m kurdish_nlp.speech.benchmark timing <checkpoint> [setting]
    python -m kurdish_nlp.speech.benchmark recognition <checkpoint> [setting]
    python -m kurdish_nlp.speech.benchmark partial <window>
    python -m kurdish_nlp.speech.benchmark translation <checkpoint>
    python -m kurdish_nlp.speech.benchmark translation-timing <checkpoint>
    python -m kurdish_nlp.speech.benchmark stream <milliseconds>
    python -m kurdish_nlp.speech.benchmark noise
    python -m kurdish_nlp.speech.benchmark select          # writes the lock
    python -m kurdish_nlp.speech.benchmark test recognition|translation|stream

Every step appends to a file of predictions and continues after an interruption.
``test`` works only with the committed lock, and only once per part.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from kurdish_nlp.corpora.releases import encoded

from . import data, scoring
from .checkpoints import directory, sha256, verify
from .engines import Nllb, SileroVad, WhisperCpp
from .segmenter import SAMPLE_RATE, SegmenterConfig
from .session import LANGUAGES, TARGETS, LiveSession, SessionConfig

CONFIG = Path("configs/speech/live-v1.json")
LOCK = Path("configs/speech/selection-v1.lock.json")
RUNS = Path("artifacts/speech/runs")
RESULTS = Path("docs/research/results/speech")
VAD = "silero-vad-v6.3"
# Code whose change would change a prediction.
CODE = (
    "engines",
    "nllb",
    "segmenter",
    "session",
    "agreement",
    "audio",
    "scoring",
    "data",
)


def config(root: Path) -> dict:
    return json.loads((root / CONFIG).read_text("utf-8"))


def write(root: Path, name: str, value: dict) -> None:
    path = root / RESULTS / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded(value))
    print(json.dumps(value, ensure_ascii=False)[:1500])


def order(seed: int, value: object) -> bytes:
    return hashlib.sha256(f"{seed}:{value}".encode()).digest()


def one_per_sentence(records: list[dict], count: int | None, seed: int) -> list[dict]:
    """One recording of each of ``count`` sentences, by seeded hash order."""
    chosen: dict[int, dict] = {}
    for record in sorted(records, key=lambda r: order(seed, r["id"])):
        chosen.setdefault(record["flores_line"], record)
    lines = sorted(chosen, key=lambda line: order(seed, line))
    return [chosen[line] for line in lines[:count]]


def predict(
    path: Path, items: Iterable[dict], work: Callable[[dict], dict]
) -> list[dict]:
    """Results in the order of ``items``. Finished ones are read, not repeated."""
    items = list(items)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if path.is_file():
        done = {
            r["id"]: r for r in map(json.loads, path.read_text("utf-8").splitlines())
        }
    with path.open("a", encoding="utf-8") as out:
        for item in items:
            if item["id"] not in done:
                done[item["id"]] = {"id": item["id"], **work(item)}
                out.write(json.dumps(done[item["id"]], ensure_ascii=False) + "\n")
                out.flush()
    return [done[item["id"]] for item in items]


def whisper(root: Path, name: str, setting: dict, window: str = "short") -> WhisperCpp:
    (file,) = verify(name, root).glob("*.bin")
    size = config(root)["recognition"]["partial_windows"][window]
    engine = WhisperCpp(
        file,
        beam=setting["beam"],
        reduced=tuple(setting["reduced"]),
        partial_window=tuple(size) if size else None,
    )
    engine.transcribe(np.zeros(SAMPLE_RATE, np.float32), "en")  # Compiles the GPU code.
    return engine


def score_recognition(root, records, texts, language, settings) -> dict:
    clean = scoring.normalizer(language, root)
    return scoring.wer(
        [r["flores_line"] for r in records],
        [r["text"] for r in records],
        texts,
        clean,
        samples=settings["bootstrap"],
        seed=settings["seed"],
    )


def recognition(root: Path, name: str, setting: str = "greedy") -> dict:
    settings = config(root)
    options = settings["recognition"]["settings"][setting]
    engine, scores = None, {}
    for language in LANGUAGES:
        records = one_per_sentence(
            data.speech(root, language, "dev"),
            settings["recognition"]["sentences"],
            settings["seed"],
        )

        def work(record: dict) -> dict:
            nonlocal engine
            engine = engine or whisper(root, name, options)
            audio = data.recording(root, record)
            final = engine.transcribe(audio, record["language"])
            partial = engine.transcribe(audio, record["language"], partial=True)
            return {
                "text": final.text,
                "confidence": final.confidence,
                "partial": partial.text,
            }

        path = root / RUNS / f"recognition-{name}-{setting}-{language}-dev.jsonl"
        found = predict(path, records, work)
        scores[language] = {
            kind: score_recognition(
                root, records, [f[key] for f in found], language, settings
            )
            for kind, key in (("final", "text"), ("partial", "partial"))
        }
    mean = sum(s["final"]["wer"] for s in scores.values()) / len(scores)
    value = {
        "checkpoint": name,
        "setting": setting,
        "split": "dev",
        "mean_wer": round(mean, 2),
    }
    write(root, f"dev/recognition-{name}-{setting}", value | {"scores": scores})
    return value


def partial(root: Path, window: str) -> None:
    """Partial text of the chosen checkpoint with another encoder window (A1)."""
    from .resources import gpu_percent

    settings, chosen, busy = config(root), current(root), gpu_percent()
    name, setting = chosen["recognition"], chosen["recognition_setting"]
    options = settings["recognition"]["settings"][setting]
    engine, scores, seconds = None, {}, []
    for language in LANGUAGES:
        records = one_per_sentence(
            data.speech(root, language, "dev"),
            settings["recognition"]["sentences"],
            settings["seed"],
        )

        def work(record: dict) -> dict:
            nonlocal engine
            engine = engine or whisper(root, name, options, window)
            audio = data.recording(root, record)
            started = time.perf_counter()
            text = engine.transcribe(audio, record["language"], partial=True).text
            return {"partial": text, "seconds": time.perf_counter() - started}

        path = root / RUNS / f"partial-{name}-{window}-{language}-dev.jsonl"
        found = predict(path, records, work)
        seconds += [f["seconds"] for f in found]
        scores[language] = {
            "partial": score_recognition(
                root, records, [f["partial"] for f in found], language, settings
            )
        }
    write(
        root,
        f"dev/partial-{name}-{window}",
        {
            "checkpoint": name,
            "setting": setting,
            "window": window,
            "split": "dev",
            "gpu_percent_before": busy,
            "seconds": scoring.spread(seconds),
            "scores": scores,
        },
    )


def timing(root: Path, name: str, setting: str = "greedy") -> dict:
    """Seconds per call and memory. Run on a quiet machine, one model per process."""
    from .resources import footprint, gpu_percent, machine

    settings = config(root)
    low, high = settings["timing"]["seconds"]
    before, busy = footprint()["megabytes"], gpu_percent()
    started = time.perf_counter()
    engine = whisper(root, name, settings["recognition"]["settings"][setting])
    loading = time.perf_counter() - started
    times: dict[str, list[float]] = {"final": [], "partial": [], "detect": []}
    audio_seconds = 0.0
    for language in LANGUAGES:
        records = [
            r
            for r in one_per_sentence(
                data.speech(root, language, "dev"), None, settings["seed"]
            )
            if low <= r["samples"] / SAMPLE_RATE <= high
        ][: settings["timing"]["recordings"]]
        for record in records:
            audio = data.recording(root, record)
            audio_seconds += len(audio) / SAMPLE_RATE
            for kind, call in (
                ("final", lambda a=audio, x=language: engine.transcribe(a, x)),
                (
                    "partial",
                    lambda a=audio, x=language: engine.transcribe(a, x, partial=True),
                ),
                ("detect", lambda a=audio: engine.detect(a)),
            ):
                started = time.perf_counter()
                call()
                times[kind].append(time.perf_counter() - started)
    value = {
        "checkpoint": name,
        "setting": setting,
        "machine": machine(),
        "gpu_percent_before": busy,
        "load_seconds": round(loading, 2),
        "seconds": {k: scoring.spread(v) for k, v in times.items()},
        "real_time_factor_final": round(sum(times["final"]) / audio_seconds, 3),
        "peak_megabytes": round(footprint()["peak_megabytes"] - before),
        "file_megabytes": round(
            sum(p.stat().st_size for p in directory(name, root).iterdir()) / 1e6
        ),
    }
    # The rule for checkpoints uses greedy search. Other settings are only reported.
    file = (
        f"timing-{name}" if setting == "greedy" else f"setting-timing-{name}-{setting}"
    )
    write(root, f"dev/{file}", value)
    return value


def score_translation(records, found, settings) -> dict:
    scores = {}
    for source in LANGUAGES:
        for target in TARGETS:
            scores[f"{source}-{target}"] = scoring.translation(
                [r[target] for r in records],
                [f[f"{source}-{target}"] for f in found],
                seed=settings["seed"],
            )
    return scores


def translate_all(
    root: Path, name: str, beam: int, records: list[dict], path: Path
) -> list:
    engine = None

    def work(record: dict) -> dict:
        nonlocal engine
        engine = engine or Nllb(verify(name, root), beam=beam)
        return {
            f"{source}-{target}": text
            for source in LANGUAGES
            for target, text in engine.sentence(
                record[source], source, tuple(TARGETS)
            ).items()
        }

    return predict(path, records, work)


def translation(root: Path, name: str) -> None:
    settings = config(root)
    records = sorted(
        data.rows(root, data.PARALLEL, "dev"),
        key=lambda r: order(settings["seed"], r["id"]),
    )[: settings["translation"]["sentences"]]
    for beam in settings["translation"]["beams"]:
        path = root / RUNS / f"translation-{name}-beam{beam}-dev.jsonl"
        found = translate_all(root, name, beam, records, path)
        scores = score_translation(records, found, settings)
        mean = sum(s["chrf"] for s in scores.values()) / len(scores)
        write(
            root,
            f"dev/translation-{name}-beam{beam}",
            {
                "checkpoint": name,
                "beam": beam,
                "split": "dev",
                "mean_chrf": round(mean, 2),
                "scores": scores,
            },
        )


def translation_timing(root: Path, name: str) -> None:
    """Seconds per sentence into both languages, and memory. Needs a quiet machine."""
    from .resources import footprint, gpu_percent, machine

    settings = config(root)
    before, busy = footprint()["megabytes"], gpu_percent()
    engine = Nllb(verify(name, root))
    engine.translate("Good morning.", "en", tuple(TARGETS))
    records = data.rows(root, data.PARALLEL, "dev")[
        : settings["timing"]["recordings"] * 2
    ]
    seconds: dict[str, list[float]] = {}
    for beam in settings["translation"]["beams"]:
        for record in records:
            for source in LANGUAGES:
                started = time.perf_counter()
                engine.sentence(record[source], source, tuple(TARGETS), beam)
                seconds.setdefault(f"beam{beam}", []).append(
                    time.perf_counter() - started
                )
    write(
        root,
        f"dev/translation-timing-{name}",
        {
            "checkpoint": name,
            "machine": machine(),
            "gpu_percent_before": busy,
            "seconds_per_sentence_two_languages": {
                k: scoring.spread(v) for k, v in seconds.items()
            },
            "peak_megabytes": round(footprint()["peak_megabytes"] - before),
        },
    )


# Streams -------------------------------------------------------------------


def make_stream(
    root: Path, records: list[dict], settings: dict
) -> tuple[np.ndarray, list]:
    """Recordings one after another with pauses of quiet noise, and where each lies."""
    random = np.random.default_rng(settings["seed"])
    low, high = settings["segmentation"]["gap_seconds"]
    parts, spans, at = [], [], 0

    def pause() -> None:
        nonlocal at
        size = int(random.uniform(low, high) * SAMPLE_RATE)
        parts.append(random.normal(0, 3e-4, size).astype(np.float32))  # About -70 dBFS.
        at += size

    pause()
    for record in records:
        audio = data.recording(root, record)
        parts.append(audio)
        spans.append((at, at + len(audio)))
        at += len(audio)
        pause()
    return np.concatenate(parts), spans


def play(audio: np.ndarray, session: LiveSession, asr, mt) -> list[dict]:
    """The live pipeline as fast as it can go, with every step in one thread."""
    events, step = [], SAMPLE_RATE // 10

    def work() -> None:
        while (job := session.next_asr()) or (more := session.next_mt()):
            if job:
                language = job.language or session.choose_language(
                    job.segment, asr.detect(job.audio), len(job.audio)
                )
                session.finish_asr(
                    job,
                    language,
                    asr.transcribe(job.audio, language, partial=job.kind == "partial"),
                )
            else:
                session.finish_mt(more, mt(more.text, more.language, more.targets))
        events.extend(session.take())

    for start in range(0, len(audio), step):
        session.feed(start, audio[start : start + step])
        work()
    session.finish()
    work()
    return events


def assign(events: list[dict], spans: list[tuple[int, int]]) -> list[dict]:
    """The recognized text, language and translations that belong to each recording."""
    rows = [
        {"text": [], "languages": [], "segments": 0, **{t: [] for t in TARGETS}}
        for _ in spans
    ]
    owner = {}
    for event in events:
        if event["type"] == "final":
            middle = (event["start"] + event["end"]) / 2
            nearest = min(
                range(len(spans)),
                key=lambda i: max(spans[i][0] - middle, middle - spans[i][1]),
            )
            owner[event["segment"]] = row = rows[nearest]
            row["text"].append(event["text"])
            row["languages"].append(event["language"])
            row["segments"] += 1
        elif event["type"] == "translation":
            owner[event["segment"]][event["target"]].append(event["text"] or "")
    return [
        {k: " ".join(v) if k == "text" or k in TARGETS else v for k, v in row.items()}
        for row in rows
    ]


def run_stream(
    root, asr, mt, records, silence: int, settings, path: Path
) -> list[dict]:
    """One stream per ten sentences, so that an interruption costs little."""
    vad_file = verify(VAD, root) / "silero_vad.onnx"
    chunks = [records[i : i + 10] for i in range(0, len(records), 10)]

    def work(item: dict) -> dict:
        audio, spans = make_stream(root, item["records"], settings)
        session = LiveSession(
            SileroVad(vad_file),
            source="auto",
            targets=tuple(TARGETS),
            config=SessionConfig(
                SegmenterConfig(min_silence_ms=silence), partials=False
            ),
        )
        started = time.perf_counter()
        events = play(audio, session, asr, mt.translate)
        return {
            "rows": assign(events, spans),
            "audio_seconds": len(audio) / SAMPLE_RATE,
            "seconds": time.perf_counter() - started,
            "discarded": [e["reason"] for e in events if e["type"] == "discard"],
        }

    items = [{"id": c[0]["id"], "records": c} for c in chunks]
    return predict(path, items, work)


def summarize_stream(
    root, records, found, language, settings
) -> tuple[dict, list[dict]]:
    rows = [row for part in found for row in part["rows"]]
    heard = [x for row in rows for x in row["languages"]]
    return {
        "recognition": score_recognition(
            root, records, [r["text"] for r in rows], language, settings
        ),
        "segments": len(heard),
        "language_correct": round(
            100 * sum(x == language for x in heard) / max(1, len(heard)), 2
        ),
        "without_text": sum(not r["text"] for r in rows),
        "real_time_factor": round(
            sum(p["seconds"] for p in found) / sum(p["audio_seconds"] for p in found), 3
        ),
        "discarded": sum(len(p["discarded"]) for p in found),
    }, rows


def current(root: Path) -> dict:
    """The choices made so far, from the published development results."""
    return choose(root, partly=True)


def stream(root: Path, silence: int) -> None:
    """Judged by agreement with the translation of the true transcript. The Kurdish
    references of these sentences belong to devtest and stay closed."""
    settings, chosen = config(root), current(root)
    asr = whisper(
        root,
        chosen["recognition"],
        settings["recognition"]["settings"][chosen["recognition_setting"]],
        chosen["partial_window"],
    )
    mt = Nllb(verify(chosen["translation"], root), beam=chosen["translation_beam"])
    scores, agreements = {}, []
    for language in LANGUAGES:
        records = one_per_sentence(
            data.speech(root, language, "dev"),
            settings["segmentation"]["sentences"],
            settings["seed"],
        )
        gold = predict(
            root / RUNS / f"transcript-translation-{language}-dev.jsonl",
            records,
            lambda r, lang=language: mt.translate(r["text"], lang, tuple(TARGETS)),
        )
        path = root / RUNS / f"stream-{silence}-{language}-dev.jsonl"
        found = run_stream(root, asr, mt, records, silence, settings, path)
        scores[language], rows = summarize_stream(
            root, records, found, language, settings
        )
        for target in TARGETS:
            agreement = scoring.translation(
                [g[target] for g in gold],
                [r[target] for r in rows],
                seed=settings["seed"],
            )
            scores[language][f"agreement_{target}"] = agreement
            agreements.append(agreement["chrf"])
    write(
        root,
        f"dev/stream-{silence}",
        {
            "min_silence_ms": silence,
            "split": "dev",
            "mean_agreement_chrf": round(sum(agreements) / len(agreements), 2),
            "scores": scores,
        },
    )


def noises(seconds: int, seed: int) -> dict[str, np.ndarray]:
    random, size = np.random.default_rng(seed), seconds * SAMPLE_RATE
    clock = np.arange(size) / SAMPLE_RATE
    white = random.normal(0, 1, size)
    spectrum = np.fft.rfft(white)
    pink = np.fft.irfft(
        spectrum / np.sqrt(np.maximum(1, np.arange(len(spectrum)))), size
    )
    clicks = np.zeros(size)
    for at in random.integers(0, size - 800, seconds * 4):
        clicks[at : at + 800] += np.exp(-np.arange(800) / 80) * random.normal(0, 1, 800)
    chords = sum(np.sin(2 * np.pi * f * clock) for f in (220, 277.2, 329.6, 440))
    chords = chords * (0.6 + 0.4 * np.sin(2 * np.pi * 0.5 * clock))
    level = lambda x, db: (x / np.sqrt(np.mean(x**2)) * 10 ** (db / 20)).astype(
        np.float32
    )
    return {
        "silence": np.zeros(size, np.float32),
        "white noise": level(white, -35),
        "pink noise": level(pink, -25),
        "mains hum": level(
            sum(np.sin(2 * np.pi * 50 * k * clock) / k for k in (1, 2, 3)), -30
        ),
        "key clicks": level(clicks, -35),
        "chords": level(chords, -25),
    }


def noise(root: Path) -> None:
    """False subtitles in one minute of sound without speech."""
    settings, chosen = config(root), current(root)
    options = settings["recognition"]["settings"][chosen["recognition_setting"]]
    asr = whisper(root, chosen["recognition"], options)
    vad_file, rows = verify(VAD, root) / "silero_vad.onnx", {}
    for name, sound in noises(60, settings["seed"]).items():
        session = LiveSession(SileroVad(vad_file), config=SessionConfig(partials=False))
        events = play(sound, session, asr, lambda *_: {})
        # Without the voice detector, as a comparison.
        bare = asr.transcribe(sound[: 14 * SAMPLE_RATE], "en")
        rows[name] = {
            "segments": sum(e["type"] == "speech" and e["speaking"] for e in events),
            "false_subtitles": [e["text"] for e in events if e["type"] == "final"],
            "whisper_alone_writes": bare.text,
            "whisper_alone_confidence": round(bare.confidence, 2),
        }
    write(root, "dev/noise", {"seconds_each": 60, "sounds": rows})


# Selection -----------------------------------------------------------------


def choose(root: Path, *, partly: bool = False) -> dict:
    """Apply the registered rules to the published development results."""
    settings, folder = config(root), root / RESULTS / "dev"
    read = lambda name: json.loads((folder / f"{name}.json").read_text("utf-8"))
    rules, chosen = settings["recognition"], {}
    table = []
    for position, name in enumerate(rules["candidates"]):
        time_, score = read(f"timing-{name}"), read(f"recognition-{name}-greedy")
        table.append(
            {
                "checkpoint": name,
                "position": position,
                "mean_wer": score["mean_wer"],
                "megabytes": time_["file_megabytes"],
                "eligible": time_["seconds"]["final"]["p95"]
                <= rules["limits"]["p95_seconds"]
                and time_["peak_megabytes"] <= rules["limits"]["peak_megabytes"],
            }
        )
    allowed = [r for r in table if r["eligible"]]
    best = min(r["mean_wer"] for r in allowed)
    near = [r for r in allowed if r["mean_wer"] <= best + rules["tie_wer"]]
    chosen["recognition"] = min(near, key=lambda r: r["megabytes"])["checkpoint"]
    chosen["recognition_table"] = table

    files = {
        s: folder / f"recognition-{chosen['recognition']}-{s}.json"
        for s in rules["settings"]
    }
    if all(f.is_file() for f in files.values()):
        scores = {
            s: json.loads(f.read_text("utf-8"))["mean_wer"] for s, f in files.items()
        }
        # From the fastest to the slowest.
        speed = ("greedy-reduced", "greedy", "beam5")
        limit = min(scores.values()) + rules["tie_settings_wer"]
        chosen["recognition_setting"] = next(s for s in speed if scores[s] <= limit)
        chosen["setting_scores"] = scores
    elif partly:
        chosen["recognition_setting"] = "greedy"

    # Amendment A1. The short window was scored together with the chosen setting.
    windows = list(rules["partial_windows"])
    files = {
        w: folder
        / (
            f"recognition-{chosen['recognition']}-{chosen['recognition_setting']}.json"
            if w == "short"
            else f"partial-{chosen['recognition']}-{w}.json"
        )
        for w in windows
    }
    if all(f.is_file() for f in files.values()):
        scores = {}
        for window, file in files.items():
            found = json.loads(file.read_text("utf-8"))["scores"].values()
            scores[window] = round(
                sum(s["partial"]["wer"] for s in found) / len(found), 2
            )
        limit = min(scores.values()) + rules["tie_partial_wer"]
        # From the shortest to the longest.
        chosen["partial_window"] = next(w for w in windows if scores[w] <= limit)
        chosen["partial_window_scores"] = scores
    elif not partly:
        raise SystemExit("Score every window for partial text first")

    rules = settings["translation"]
    options = [
        (read(f"translation-{name}-beam{beam}")["mean_chrf"], name, beam)
        for name in rules["candidates"]
        for beam in rules["beams"]
        if not partly or (folder / f"translation-{name}-beam{beam}.json").is_file()
    ]
    limit = max(o[0] for o in options) - rules["tie_chrf"]
    # Greedy search before beam search, then the smaller file.
    size = rules["candidates"].index
    _, name, beam = min(
        (o for o in options if o[0] >= limit), key=lambda o: (o[2], size(o[1]))
    )
    chosen |= {"translation": name, "translation_beam": beam}
    chosen["translation_table"] = [
        {"checkpoint": n, "beam": b, "mean_chrf": c} for c, n, b in options
    ]
    if partly:
        return chosen
    rules = settings["segmentation"]
    agreement = {
        ms: read(f"stream-{ms}")["mean_agreement_chrf"]
        for ms in rules["min_silence_ms"]
    }
    limit = max(agreement.values()) - rules["tie_chrf"]
    chosen["min_silence_ms"] = min(
        ms for ms, value in agreement.items() if value >= limit
    )
    chosen["silence_agreement"] = agreement
    return chosen


def code_hashes() -> dict[str, str]:
    here = Path(__file__).parent
    return {name: sha256(here / f"{name}.py") for name in CODE}


def select(root: Path) -> None:
    if (root / LOCK).exists():
        raise SystemExit("The selection is already locked")
    value = {
        "format": 1,
        "config_sha256": sha256(root / CONFIG),
        "checkpoints_sha256": sha256(root / "configs/speech/checkpoints.lock.json"),
        "code_sha256": code_hashes(),
        "chosen": choose(root),
        "test_evaluated_before_lock": False,
    }
    (root / LOCK).write_bytes(encoded(value))
    print(json.dumps(value["chosen"], indent=1))


def locked(root: Path) -> dict:
    if not (root / LOCK).is_file():
        raise SystemExit("Test data stay closed until the selection is locked")
    lock = json.loads((root / LOCK).read_text("utf-8"))
    if (
        lock["config_sha256"] != sha256(root / CONFIG)
        or lock["code_sha256"] != code_hashes()
    ):
        raise SystemExit("Configuration or code changed after the lock")
    return lock["chosen"]


def test(root: Path, part: str) -> None:
    settings, chosen = config(root), locked(root)
    if (root / RESULTS / f"test-{part}.json").exists():
        raise SystemExit(f"The test results of {part} already exist")
    options = settings["recognition"]["settings"][chosen["recognition_setting"]]
    if part == "recognition":
        value: dict = {"split": "test", "scores": {}, "difference_to_reference": {}}
        names, texts = (chosen["recognition"], settings["test"]["reference"]), {}
        for name in names:
            value["scores"][name], engine = {}, whisper(root, name, options)
            for language in LANGUAGES:
                records = data.speech(root, language, "test")
                found = predict(
                    root / RUNS / f"recognition-{name}-{language}-test.jsonl",
                    records,
                    lambda r, e=engine: vars(
                        e.transcribe(data.recording(root, r), r["language"])
                    ),
                )
                texts[name, language] = [f["text"] for f in found]
                value["scores"][name][language] = score_recognition(
                    root, records, texts[name, language], language, settings
                )
        for language in LANGUAGES:
            records = data.speech(root, language, "test")
            value["difference_to_reference"][language] = scoring.wer_difference(
                [r["flores_line"] for r in records],
                [r["text"] for r in records],
                *(texts[name, language] for name in names),
                scoring.normalizer(language, root),
                samples=settings["bootstrap"],
                seed=settings["seed"],
            )
    elif part == "translation":
        records = data.rows(root, data.PARALLEL, "test")
        path = root / RUNS / "translation-test.jsonl"
        found = translate_all(
            root, chosen["translation"], chosen["translation_beam"], records, path
        )
        value = {
            "split": "devtest",
            "checkpoint": chosen["translation"],
            "beam": chosen["translation_beam"],
            "scores": score_translation(records, found, settings),
        }
    else:
        value = test_stream(root, settings, chosen, options)
    write(root, f"test-{part}", value)


def test_stream(root: Path, settings: dict, chosen: dict, options: dict) -> dict:
    """The live pipeline against human translations of what was read aloud."""
    asr = whisper(root, chosen["recognition"], options, chosen["partial_window"])
    mt = Nllb(verify(chosen["translation"], root), beam=chosen["translation_beam"])
    references = {r["line"]: r for r in data.rows(root, data.PARALLEL, "test")}
    value: dict = {
        "split": "test",
        "min_silence_ms": chosen["min_silence_ms"],
        "scores": {},
    }
    for language in LANGUAGES:
        records = one_per_sentence(
            data.speech(root, language, "test"),
            settings["test"]["stream_sentences"],
            settings["seed"],
        )
        path = root / RUNS / f"stream-{language}-test.jsonl"
        found = run_stream(
            root, asr, mt, records, chosen["min_silence_ms"], settings, path
        )
        summary, rows = summarize_stream(root, records, found, language, settings)
        gold = predict(
            root / RUNS / f"transcript-translation-{language}-test.jsonl",
            records,
            lambda r, lang=language: mt.translate(r["text"], lang, tuple(TARGETS)),
        )
        for target in TARGETS:
            wanted = [references[r["flores_line"]][target] for r in records]
            live, ideal = [r[target] for r in rows], [g[target] for g in gold]
            summary[target] = {
                "live": scoring.translation(wanted, live, seed=settings["seed"]),
                "from_true_transcript": scoring.translation(
                    wanted, ideal, seed=settings["seed"]
                ),
                "live_minus_true_transcript": scoring.translation_difference(
                    wanted, live, ideal, seed=settings["seed"]
                ),
            }
        value["scores"][language] = summary
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = {
        "timing": timing, "recognition": recognition, "partial": partial, "translation": translation, "translation-timing": translation_timing,
        "stream": lambda root, ms: stream(root, int(ms)), "noise": noise,
        "select": select, "test": test,
    }  # fmt: skip
    parser.add_argument("command", choices=commands)
    parser.add_argument("arguments", nargs="*")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    commands[args.command](args.root, *args.arguments)


if __name__ == "__main__":
    main()
