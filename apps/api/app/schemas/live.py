from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.common import StrictModel


class LiveModel(BaseModel):
    role: str
    id: str
    title: str
    license: str
    commercial_use: bool
    publisher: str
    url: str
    megabytes: int


class LiveLanguage(BaseModel):
    code: str
    nllb_code: str
    name: str
    direction: Literal["rtl", "ltr"]


class LiveStatus(BaseModel):
    available: bool
    reason: str | None = None
    loaded: bool = Field(description="False: the first session has to load the models.")
    models: list[LiveModel]
    sources: list[LiveLanguage]
    targets: list[LiveLanguage]
    sample_rate: int
    max_chunk_samples: int
    max_ahead_seconds: float = Field(description="How much unprocessed audio a client may send.")
    max_sessions: int
    stores_audio: Literal[False] = False


class Resume(StrictModel):
    session: str = Field(max_length=64)
    seq: int = Field(ge=0)


class Start(StrictModel):
    type: Literal["start"]
    source: str = "auto"
    targets: list[str] = Field(default=["ckb"], max_length=4)
    resume: Resume | None = None


class Configure(StrictModel):
    type: Literal["configure"]
    source: str | None = None
    targets: list[str] | None = Field(default=None, max_length=4)


class Control(StrictModel):
    type: Literal["pause", "stop"]


# Published results of the speech study ---------------------------------------

Interval = tuple[float, float]


class SpeechCandidate(BaseModel):
    checkpoint: str
    mean_wer: float = Field(description="Development data, mean of English and Romanian.")
    median_seconds: float = Field(description="For one recording of 4 to 14 seconds.")
    p95_seconds: float
    peak_megabytes: int
    file_megabytes: int
    chosen: bool


class SpeechScore(BaseModel):
    checkpoint: str
    language: Literal["en", "ro"]
    wer: float
    interval_95: Interval
    recordings: int
    chosen: bool


class TranslationScore(BaseModel):
    chrf: float
    interval_95: Interval
    bleu: float
    sentences: int


class Difference(BaseModel):
    difference: float
    interval_95: Interval


class TranslationResult(BaseModel):
    source: Literal["en", "ro"]
    target: Literal["ckb", "kmr"]
    written: TranslationScore = Field(description="Translation of the written sentence.")
    live: TranslationScore | None = Field(None, description="Translation of what was heard.")
    true_transcript: TranslationScore | None = None
    live_minus_true_transcript: Difference | None = None


class StreamResult(BaseModel):
    language: Literal["en", "ro"]
    wer: float
    interval_95: Interval
    language_correct: float
    without_text: int
    recordings: int


class Spread(BaseModel):
    count: int
    median: float
    p95: float
    max: float


class LatencyResult(BaseModel):
    chip: str
    memory_gb: int
    waits_seconds: dict[str, Spread]
    limits: dict[str, float]
    near_real_time: bool
    real_time_factor: dict[str, float]
    cpu_mean: dict[str, float] = Field(description="Percent of one core, by spoken language.")
    gpu_mean: dict[str, float] = Field(description="Percent, all programs together.")
    gpu_idle: float
    memory_max_mb: dict[str, float]


class SpeechResults(BaseModel):
    candidates: list[SpeechCandidate]
    recognition: list[SpeechScore]
    translation: list[TranslationResult]
    streams: list[StreamResult]
    latency: LatencyResult | None = None
    rated_by_people: Literal[False] = False
