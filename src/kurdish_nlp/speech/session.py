"""One live translation session as a state machine without threads or sockets.

The caller feeds audio, asks for the next piece of work, runs it on a model and
hands the result back. The API does this with worker threads, the benchmarks in a
plain loop, and the tests with scripted results. All three run this same code.

Audio lives in one memory buffer, is dropped as soon as its segment is final, and is
never written anywhere.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from .agreement import LocalAgreement
from .segmenter import FRAME, SAMPLE_RATE, Closed, Segmenter, SegmenterConfig

LANGUAGES = {"en": "eng_Latn", "ro": "ron_Latn"}
TARGETS = {"ckb": "ckb_Arab", "kmr": "kmr_Latn"}
# Events that a client must not miss. They are sent again after a reconnection.
DURABLE = {"final", "translation", "discard"}


class SessionError(ValueError):
    """A request that breaks the rules of a session. The message is safe to show."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class SessionConfig:
    segmenter: SegmenterConfig = field(default_factory=SegmenterConfig)
    partials: bool = True
    first_partial_ms: int = 800  # Speech needed before the first transcription.
    partial_interval_ms: int = 600  # New audio needed before the next one.
    # In a pause the final text is near and must not wait for another partial one.
    partial_hold_ms: int = 200
    drafts: bool = True  # Translate unfinished sentences too.
    draft_min_words: int = 3
    detect_ms: int = 1000  # Speech needed to tell the languages apart.
    stay_probability: float = 0.7  # Prior that a speaker keeps the last language.
    max_backlog_s: float = 120.0
    # A final text is dropped if the recognizer itself does not believe it.
    min_confidence: float = 0.35
    max_repetition: float = 2.4


@dataclass(frozen=True)
class Transcript:
    text: str
    confidence: float  # Geometric mean of the token probabilities.
    repetition: float = 1.0  # Compression ratio; loops compress very well.


@dataclass(frozen=True)
class Detection:
    """Probabilities of the supported languages, and the best one of all."""

    probabilities: dict[str, float]
    top: str
    top_probability: float


@dataclass(frozen=True)
class AsrJob:
    kind: str  # partial or final
    segment: int
    start: int
    end: int
    audio: np.ndarray
    language: str | None  # None: detect first.


@dataclass(frozen=True)
class MtJob:
    kind: str  # draft or final
    segment: int
    revision: int
    text: str
    language: str
    targets: tuple[str, ...]


class Vad(Protocol):
    def __call__(self, frame: np.ndarray) -> float: ...


@dataclass
class _Segment:
    id: int
    start: int
    end: int | None = None
    reason: str = ""
    language: str | None = None
    language_from: int = 0  # How much audio the language decision is based on.
    detection: Detection | None = None
    revision: int = 0
    seen: int = 0  # Samples covered by the newest partial transcription.
    drafted: str = ""
    agreement: LocalAgreement = field(default_factory=LocalAgreement)
    targets: tuple[str, ...] = ()
    heard_at: float = 0.0  # When the end of its speech reached the session.


class LiveSession:
    def __init__(
        self,
        vad: Vad,
        *,
        source: str = "auto",
        targets: tuple[str, ...] = ("ckb",),
        config: SessionConfig | None = None,
        clock: Callable[[], float] = lambda: 0.0,
    ) -> None:
        self.config = config or SessionConfig()
        self.vad, self.clock = vad, clock
        self.segmenter = Segmenter(self.config.segmenter)
        self.source, self.targets = "auto", ("ckb",)
        self.configure(source=source, targets=targets)
        self.received = 0  # Next sample the session expects.
        self.finished = False
        self.last_language: str | None = None
        self.sequence = 0
        self.outbox: deque[dict[str, Any]] = deque()
        self.history: deque[dict[str, Any]] = deque(maxlen=2000)
        self._audio = np.zeros(0, np.float32)
        self._offset = 0  # Sample number of the first value in the buffer.
        self._segments: dict[int, _Segment] = {}
        self._drafts: dict[int, MtJob] = {}
        self._translations: deque[MtJob] = deque()
        self._running: set[tuple[str, int]] = set()
        self._heard_at: dict[
            int, float
        ] = {}  # Of segments that wait for a translation.
        self._arrivals: deque[tuple[int, float]] = deque()

    # Input -----------------------------------------------------------------

    def configure(
        self, *, source: str | None = None, targets: tuple[str, ...] | None = None
    ) -> None:
        """Takes effect with the next segment."""
        if source is not None:
            if source != "auto" and source not in LANGUAGES:
                raise SessionError("invalid_source", "The source language is unknown.")
            self.source = source
        if targets is not None:
            if not targets or any(t not in TARGETS for t in targets):
                raise SessionError(
                    "invalid_targets", "Choose Sorani, Kurmanji or both."
                )
            self.targets = tuple(t for t in TARGETS if t in targets)

    def feed(self, start: int, samples: np.ndarray) -> None:
        """Audio that begins at sample ``start``. Audio seen before is ignored.

        A client that reconnects sends its unconfirmed audio again, so overlaps are
        normal. A gap means lost audio and becomes silence, which keeps the time.
        """
        if self.finished:
            raise SessionError("finished", "The session has already ended.")
        skip = self.received - start
        if skip >= len(samples):
            return
        if skip > 0:
            samples = samples[skip:]
        elif skip < 0:
            if -skip > self.config.max_backlog_s * SAMPLE_RATE:
                raise SessionError(
                    "invalid_audio", "The audio position is too far ahead."
                )
            samples = np.concatenate([np.zeros(-skip, np.float32), samples])
        if self.backlog + len(samples) > self.config.max_backlog_s * SAMPLE_RATE:
            raise SessionError(
                "overloaded", "The server cannot keep up with the audio."
            )
        self._audio = np.concatenate([self._audio, samples.astype(np.float32)])
        self.received += len(samples)
        self._arrivals.append((self.received, self.clock()))
        self._listen()

    def pause(self) -> None:
        """End the open segment, so its text does not wait for more speech."""
        self._pad()
        self._handle(self.segmenter.flush())
        self._forget()

    def finish(self) -> None:
        if not self.finished:
            self.pause()
            self.finished = True

    def _pad(self) -> None:
        """Fill the last frame, so the end of the audio is judged too.

        Audio that follows a pause can lose these at most 32 ms.
        """
        rest = (self.received - self.segmenter.position) % FRAME
        if rest:
            self._audio = np.concatenate(
                [self._audio, np.zeros(FRAME - rest, np.float32)]
            )
            self.received += FRAME - rest
            self._listen()

    def _listen(self) -> None:
        while self.received - self.segmenter.position >= FRAME:
            at = self.segmenter.position
            frame = self._slice(at, at + FRAME)
            self._handle(self.segmenter.push(self.vad(frame)))
        self._forget()

    def _handle(self, changes) -> None:
        for change in changes:
            if isinstance(change, Closed):
                segment = self._segments[change.id]
                segment.end, segment.reason = change.end, change.reason
                segment.heard_at = self._arrival(change.speech_end)
                self._drafts.pop(change.id, None)
                self._emit("speech", speaking=False, segment=change.id)
            else:
                self._segments[change.id] = _Segment(
                    change.id,
                    change.start,
                    language=None if self.source == "auto" else self.source,
                    language_from=0 if self.source == "auto" else 1 << 40,
                    targets=self.targets,
                )
                self._emit("speech", speaking=True, segment=change.id)

    def _slice(self, start: int, end: int) -> np.ndarray:
        return self._audio[start - self._offset : end - self._offset].copy()

    def _forget(self) -> None:
        keep = self.processed
        if keep > self._offset:
            self._audio = self._audio[keep - self._offset :].copy()
            self._offset = keep
        while len(self._arrivals) > 1 and self._arrivals[0][0] <= self._offset:
            self._arrivals.popleft()

    def _arrival(self, sample: int) -> float:
        """When this sample arrived. Delays are counted from here, not from the
        moment the segmenter noticed the pause, which would hide its waiting time."""
        for received, moment in self._arrivals:
            if received >= sample:
                return moment
        return self.clock()

    @property
    def processed(self) -> int:
        """Everything before this sample is final or contained no speech."""
        waiting = [s.start for s in self._segments.values()]
        return min([self.segmenter.needed_from, *waiting])

    @property
    def backlog(self) -> int:
        return self.received - self.processed

    @property
    def idle(self) -> bool:
        return not (
            self._segments or self._translations or self._drafts or self._running
        )

    # Speech recognition ----------------------------------------------------

    def next_asr(self) -> AsrJob | None:
        """Finished segments first, in order; otherwise the open one, if it grew."""
        if any(kind == "asr" for kind, _ in self._running):
            return None  # One transcription at a time keeps finals in order.
        for segment in self._segments.values():
            if segment.end is not None:
                self._running.add(("asr", segment.id))
                # A language heard in the first second is checked again on all of it.
                sure = segment.language_from >= 3 * SAMPLE_RATE
                return AsrJob(
                    "final",
                    segment.id,
                    segment.start,
                    segment.end,
                    self._slice(segment.start, segment.end),
                    segment.language if sure else None,
                )
            if not self.config.partials:
                return None
            end = self.segmenter.position
            length, seen = end - segment.start, segment.seen
            wanted = (
                seen + self.config.partial_interval_ms * SAMPLE_RATE // 1000
                if seen
                else self.config.first_partial_ms * SAMPLE_RATE // 1000
            )
            hold = self.config.partial_hold_ms * SAMPLE_RATE // 1000
            if length < wanted or self.segmenter.silence >= hold:
                return None
            self._running.add(("asr", segment.id))
            segment.seen = length
            return AsrJob(
                "partial",
                segment.id,
                segment.start,
                end,
                self._slice(segment.start, end),
                segment.language,
            )
        return None

    def choose_language(self, segment_id: int, found: Detection, samples: int) -> str:
        """The likelier supported language, with a light preference for the last one."""
        segment = self._segments[segment_id]
        stay = self.config.stay_probability
        scores = {
            code: found.probabilities.get(code, 0.0)
            * (
                0.5
                if self.last_language is None
                else stay
                if code == self.last_language
                else 1 - stay
            )
            for code in LANGUAGES
        }
        chosen = max(scores, key=scores.__getitem__)
        if samples >= self.config.detect_ms * SAMPLE_RATE // 1000:
            segment.language, segment.language_from = chosen, samples
            segment.detection = found
        return chosen

    def finish_asr(self, job: AsrJob, language: str, result: Transcript) -> None:
        self._running.discard(("asr", job.segment))
        segment = self._segments.get(job.segment)
        if segment is None:
            return
        text = " ".join(result.text.split())
        if job.kind == "partial":
            if segment.end is not None or not text:
                return  # The final transcription is next; an older text would flicker.
            segment.revision += 1
            stable, rest = segment.agreement.update(text)
            shown = f"{stable} {rest}".strip()
            self._emit(
                "partial",
                segment=job.segment,
                revision=segment.revision,
                start=job.start,
                end=job.end,
                language=language,
                stable=stable,
                text=shown,
            )
            if (
                self.config.drafts
                and shown != segment.drafted
                and len(shown.split()) >= self.config.draft_min_words
            ):
                segment.drafted = shown
                # Only the newest text of a segment is worth translating.
                self._drafts[job.segment] = MtJob(
                    "draft",
                    job.segment,
                    segment.revision,
                    shown,
                    language,
                    segment.targets,
                )
            return
        del self._segments[job.segment]
        self._drafts.pop(job.segment, None)
        self._forget()
        reason = (
            "empty"
            if not any(c.isalnum() for c in text)
            else "uncertain"
            if result.confidence < self.config.min_confidence
            else "repetition"
            if result.repetition > self.config.max_repetition
            else None
        )
        if reason:
            self._emit("discard", segment=job.segment, reason=reason)
            return
        self.last_language = language
        found = segment.detection
        self._emit(
            "final",
            segment=job.segment,
            start=job.start,
            end=job.end,
            language=language,
            language_source="manual" if found is None else "detected",
            other_language=found.top
            if found and found.top not in LANGUAGES and found.top_probability > 0.5
            else None,
            text=text,
            confidence=round(result.confidence, 4),
            targets=list(segment.targets),
            delay_ms=self._since(segment.heard_at),
        )
        self._translations.append(
            MtJob(
                "final",
                job.segment,
                segment.revision + 1,
                text,
                language,
                segment.targets,
            )
        )
        self._heard_at[job.segment] = segment.heard_at

    # Translation -----------------------------------------------------------

    def next_mt(self) -> MtJob | None:
        if any(kind == "mt" for kind, _ in self._running):
            return None
        if self._translations:
            job = self._translations.popleft()
        elif self._drafts:
            job = self._drafts.pop(next(iter(self._drafts)))
        else:
            return None
        self._running.add(("mt", job.segment))
        return job

    def finish_mt(self, job: MtJob, texts: dict[str, str]) -> None:
        self._running.discard(("mt", job.segment))
        if job.kind == "draft":
            segment = self._segments.get(job.segment)
            if segment is None or segment.end is not None:
                return  # Too late: the final text is on its way.
            for target, text in texts.items():
                self._emit(
                    "draft",
                    segment=job.segment,
                    revision=job.revision,
                    target=target,
                    text=text,
                )
            return
        delay = self._since(self._heard_at.pop(job.segment, self.clock()))
        for target, text in texts.items():
            self._emit(
                "translation",
                segment=job.segment,
                target=target,
                text=text,
                delay_ms=delay,
            )

    def fail(self, job: AsrJob | MtJob) -> None:
        """A model failed on one job. The rest of the session goes on."""
        if isinstance(job, MtJob):
            self._running.discard(("mt", job.segment))
            if job.kind == "final":
                self._heard_at.pop(job.segment, None)
                for target in job.targets:
                    self._emit(
                        "translation",
                        segment=job.segment,
                        target=target,
                        text=None,
                        delay_ms=None,
                    )
            return
        self._running.discard(("asr", job.segment))
        if job.kind == "final" and self._segments.pop(job.segment, None):
            self._forget()
            self._emit("discard", segment=job.segment, reason="failed")

    # Output ----------------------------------------------------------------

    def _since(self, moment: float) -> int:
        return round((self.clock() - moment) * 1000)

    def _emit(self, kind: str, **values: Any) -> None:
        self.sequence += 1
        event = {"type": kind, "seq": self.sequence, **values}
        self.outbox.append(event)
        if kind in DURABLE:
            self.history.append(event)

    def take(self) -> list[dict[str, Any]]:
        events = list(self.outbox)
        self.outbox.clear()
        return events

    def replay(self, after: int) -> list[dict[str, Any]]:
        """Lasting events that a client with ``after`` as its last number has missed."""
        self.outbox.clear()
        return [e for e in self.history if e["seq"] > after]
