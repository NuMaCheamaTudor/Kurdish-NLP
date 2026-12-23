from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Interval(BaseModel):
    low: float
    high: float


class SystemScore(BaseModel):
    mean: float
    std: float | None
    seeds: dict[str, float]
    macro_f1_mean: float
    test_sampling_interval_95: Interval


class BaselineScore(BaseModel):
    headline: float
    interval: Interval


class Comparison(BaseModel):
    question: str
    task: str
    left: str
    right: str
    difference: float
    low: float
    high: float
    p_two_sided: float
    p_holm: float | None = None
    difference_by_seed: list[float]


class ExternalScore(BaseModel):
    headline: float
    boundary_only_f1: float
    confidence_interval_95: Interval


class BenchmarksResponse(BaseModel):
    """The tracked result file of the multitask-v1 study, unchanged."""

    split: Literal["dev", "test"] = Field(description="Which held-out data was scored.")
    missing_runs: list[str]
    scores: dict[str, dict[str, SystemScore]]
    classical: dict[str, dict[str, BaselineScore]]
    primary: list[Comparison]
    secondary: list[Comparison]
    external: dict[str, dict[str, ExternalScore]]
