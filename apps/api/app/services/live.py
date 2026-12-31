"""Live speech translation: loads the local models and runs sessions on them.

Independent of the text analysis models: nothing here is imported, loaded or changed
until somebody opens a live session. A session's state lives on the event loop. The
models run in two threads of their own, one for speech and one for translation, because
MLX ties a model to the thread that loaded it.

Audio exists only in memory and only until its segment is transcribed. Neither audio nor
text is logged.
"""

from __future__ import annotations

import asyncio
import logging
import secrets
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Protocol

from kurdish_nlp.speech import checkpoints
from kurdish_nlp.speech.segmenter import SAMPLE_RATE, SegmenterConfig
from kurdish_nlp.speech.session import AsrJob, LiveSession, MtJob, SessionConfig, SessionError

logger = logging.getLogger("kurdish_nlp.api.live")

SELECTION = Path("configs/speech/selection-v1.lock.json")
VAD = "silero-vad-v6.3"
PACKAGES = ("pywhispercpp", "mlx", "onnxruntime", "sentencepiece")
ROLES = {
    "voice": "Voice activity",
    "recognition": "Speech recognition",
    "translation": "Translation",
}


class Recognizer(Protocol):
    def detect(self, audio) -> Any: ...
    def transcribe(self, audio, language: str, *, partial: bool = False) -> Any: ...


class Translator(Protocol):
    def translate(
        self, text: str, language: str, targets: tuple[str, ...], *, draft: bool = False
    ) -> dict[str, str]: ...


@dataclass(frozen=True)
class Engines:
    vad: Callable[[], Callable[[Any], float]]  # A new one per session: it has a memory.
    recognizer: Recognizer
    translator: Translator


class LiveService:
    MAX_SESSIONS = 2
    KEEP_SECONDS = 30.0  # How long a session waits for its client to come back.

    def __init__(
        self,
        root: Path,
        *,
        enabled: bool = True,
        engines: Engines | None = None,
        config: SessionConfig | None = None,
    ) -> None:
        self.root, self.enabled = root, enabled
        self.engines, self._config = engines, config
        self._fixed = engines is not None
        self._loading: asyncio.Lock | None = None
        self.speech = ThreadPoolExecutor(1, "speech")
        self.translation = ThreadPoolExecutor(1, "translation")
        self.runs: dict[str, LiveRun] = {}

    # What is installed -----------------------------------------------------

    def chosen(self) -> dict[str, Any]:
        """The checkpoints and settings that the evaluation selected."""
        return checkpoints_json(self.root / SELECTION)["chosen"]

    def names(self) -> dict[str, str]:
        chosen = self.chosen()
        return {
            "voice": VAD,
            "recognition": chosen["recognition"],
            "translation": chosen["translation"],
        }

    def unavailable_reason(self) -> str | None:
        if self._fixed:
            return None
        if not self.enabled:
            return "Live translation is switched off on this server."
        if absent := [name for name in PACKAGES if find_spec(name) is None]:
            return f"The server lacks these Python packages: {', '.join(absent)}."
        if not (self.root / SELECTION).is_file():
            return "No speech models have been selected yet."
        try:
            lock = checkpoints.load_lock(self.root)
            absent = [n for n in self.names().values() if checkpoints.missing(n, self.root, lock)]
        except (OSError, ValueError, KeyError):
            return "The register of speech models cannot be read."
        if absent:
            return f"These models are not installed: {', '.join(absent)}."
        return None

    def describe(self) -> list[dict[str, Any]]:
        """Models with their licenses, installed or not."""
        if self._fixed or not (self.root / SELECTION).is_file():
            return []
        lock = checkpoints.load_lock(self.root)
        rows = []
        for role, name in self.names().items():
            spec = checkpoints.entry(name, self.root, lock)
            origin = lock["checkpoints"].get(spec.get("derived_from", ""), spec)
            rows.append(
                {
                    "role": ROLES[role],
                    "id": name,
                    "title": spec["title"],
                    "license": spec["license"],
                    "commercial_use": spec["commercial_use"],
                    "publisher": origin["publisher"],
                    "url": origin["repository"],
                    "megabytes": round(sum(f["bytes"] for f in spec["files"].values()) / 1e6),
                }
            )
        return rows

    # Models ----------------------------------------------------------------

    @property
    def loaded(self) -> bool:
        return self.engines is not None

    async def load(self) -> Engines:
        self._loading = self._loading or asyncio.Lock()
        async with self._loading:
            if self.engines is None:
                loop, started = asyncio.get_running_loop(), time.perf_counter()
                (vad, recognizer), translator = await asyncio.gather(
                    loop.run_in_executor(self.speech, self._load_speech),
                    loop.run_in_executor(self.translation, self._load_translation),
                )
                self.engines = Engines(vad, recognizer, translator)
                logger.info("speech models loaded in %.1fs", time.perf_counter() - started)
            return self.engines

    def _load_speech(self) -> tuple[Callable, Recognizer]:
        import numpy as np
        from kurdish_nlp.speech.engines import SileroVad, WhisperCpp

        chosen, options = self.chosen(), self._options()
        vad_file = checkpoints.verify(VAD, self.root) / "silero_vad.onnx"
        (file,) = checkpoints.verify(chosen["recognition"], self.root).glob("*.bin")
        window = self._recognition()["partial_windows"][chosen["partial_window"]]
        recognizer = WhisperCpp(
            file,
            beam=options["beam"],
            reduced=tuple(options["reduced"]),
            partial_window=tuple(window) if window else None,
        )
        # The first call compiles the GPU programs. Do that before somebody speaks.
        silence = np.zeros(SAMPLE_RATE, np.float32)
        recognizer.transcribe(silence, "en")
        recognizer.transcribe(silence, "en", partial=True)
        shared = SileroVad.open(vad_file)
        return (lambda: SileroVad(vad_file, shared)), recognizer

    def _load_translation(self) -> Translator:
        from kurdish_nlp.speech.engines import Nllb

        chosen = self.chosen()
        folder = checkpoints.verify(chosen["translation"], self.root)
        translator = Nllb(folder, beam=chosen["translation_beam"])
        translator.translate("Good morning.", "en", ("ckb", "kmr"))
        return translator

    def _recognition(self) -> dict[str, Any]:
        return checkpoints_json(self.root / "configs/speech/live-v1.json")["recognition"]

    def _options(self) -> dict[str, Any]:
        return self._recognition()["settings"][self.chosen()["recognition_setting"]]

    def session_config(self) -> SessionConfig:
        if self._config:
            return self._config
        if self._fixed:
            return SessionConfig()
        return SessionConfig(SegmenterConfig(min_silence_ms=self.chosen()["min_silence_ms"]))

    # Sessions --------------------------------------------------------------

    async def open(self, *, source: str, targets: tuple[str, ...]) -> LiveRun:
        if len(self.runs) >= self.MAX_SESSIONS and not self._forget_abandoned():
            raise SessionError("busy", "Other live sessions are using the models. Try again later.")
        # Reserve the place before loading, so waiting clients cannot exceed the limit.
        name = secrets.token_urlsafe(16)
        run = self.runs[name] = LiveRun(self, name)
        try:
            engines = await self.load()
            run.session = LiveSession(
                engines.vad(),
                source=source,
                targets=targets,
                config=self.session_config(),
                clock=time.monotonic,
            )
        except BaseException:
            self.runs.pop(name, None)
            raise
        return run

    def _forget_abandoned(self) -> bool:
        """Make room by ending the oldest session without a connection, for example of a
        page that was reloaded. If its page returns, it starts a new session by itself."""
        for run in list(self.runs.values()):
            if run.abandoned:
                run.end()
                return True
        return False

    def resume(self, name: str) -> LiveRun:
        run = self.runs.get(name)
        if run is None or run.session is None:
            raise SessionError("unknown_session", "This session no longer exists.")
        return run

    def close(self) -> None:
        for run in list(self.runs.values()):
            run.end()
        self.speech.shutdown(wait=False, cancel_futures=True)
        self.translation.shutdown(wait=False, cancel_futures=True)


def checkpoints_json(path: Path) -> dict[str, Any]:
    import json

    return json.loads(path.read_text("utf-8"))


class LiveRun:
    """One session with its running jobs. It outlives a lost connection for a while."""

    def __init__(self, service: LiveService, name: str) -> None:
        self.service, self.name = service, name
        self.session: LiveSession | None = None
        self.changed = asyncio.Event()
        self.connection = 0  # Number of the connection that may use this session.
        self._jobs: set[asyncio.Task] = set()
        self._expiry: asyncio.TimerHandle | None = None
        self._started = time.monotonic()

    def attach(self) -> int:
        """A new connection takes over. An older one, perhaps half dead, loses its hold."""
        if self._expiry:
            self._expiry.cancel()
            self._expiry = None
        self.connection += 1
        self.changed.set()
        return self.connection

    def detach(self, connection: int) -> None:
        if connection == self.connection and self.name in self.service.runs and not self._expiry:
            loop = asyncio.get_running_loop()
            self._expiry = loop.call_later(self.service.KEEP_SECONDS, self.end)

    def end(self) -> None:
        if self.service.runs.pop(self.name, None) is None:
            return
        if self._expiry:
            self._expiry.cancel()
        for job in self._jobs:
            job.cancel()
        self.connection += 1
        self.changed.set()
        if self.session:
            logger.info(
                "live session ended after %.0fs with %.0fs of audio and %d events",
                time.monotonic() - self._started,
                self.session.received / SAMPLE_RATE,
                self.session.sequence,
            )

    @property
    def abandoned(self) -> bool:
        return self._expiry is not None

    @property
    def complete(self) -> bool:
        return self.session.finished and self.session.idle and not self.session.outbox

    def advance(self) -> None:
        """Start whatever can run now, and tell the sender to look for news."""
        if job := self.session.next_asr():
            self._start(self._recognize(job), job)
        if job := self.session.next_mt():
            self._start(self._translate(job), job)
        self.changed.set()

    def _start(self, work, job: AsrJob | MtJob) -> None:
        async def guarded() -> None:
            try:
                await work
            except asyncio.CancelledError:
                raise
            except Exception as error:  # noqa: BLE001 - one bad job must not end a session.
                logger.error("a %s job failed: %s", job.kind, type(error).__name__)
                self.session.fail(job)
            self.advance()

        task = asyncio.get_running_loop().create_task(guarded())
        self._jobs.add(task)
        task.add_done_callback(self._jobs.discard)

    async def _recognize(self, job: AsrJob) -> None:
        run = asyncio.get_running_loop().run_in_executor
        model, language = self.service.engines.recognizer, job.language
        if language is None:
            found = await run(self.service.speech, model.detect, job.audio)
            language = self.session.choose_language(job.segment, found, len(job.audio))
        result = await run(
            self.service.speech,
            lambda: model.transcribe(job.audio, language, partial=job.kind == "partial"),
        )
        self.session.finish_asr(job, language, result)

    async def _translate(self, job: MtJob) -> None:
        texts = await asyncio.get_running_loop().run_in_executor(
            self.service.translation,
            lambda: self.service.engines.translator.translate(
                job.text, job.language, job.targets, draft=job.kind == "draft"
            ),
        )
        self.session.finish_mt(job, texts)
