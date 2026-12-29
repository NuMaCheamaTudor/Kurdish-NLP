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
