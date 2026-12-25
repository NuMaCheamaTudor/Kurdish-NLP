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
    interval_with_seeds: Interval | None = None
    difference_by_seed: list[float]


class Ablation(BaseModel):
    variant: str
    seed: int
    task: str
    headline: float
    reference: str
    reference_headline: float
    difference: float
    low: float
    high: float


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
    against_baselines: list[Comparison] = []
    ablations: list[Ablation] = Field(
        default=[], description="Variants of the joint model on development data."
    )
    external: dict[str, dict[str, ExternalScore]]


class Dataset(BaseModel):
    release: str
    title: str
    task: str
    language: str
    script: str
    license: str
    reference: str
    label_quality: Literal["human", "corrected", "silver", "source"]
    labels_made_by: str
    caution: str
    records: dict[Literal["train", "dev", "test"], int]


class DatasetsResponse(BaseModel):
    datasets: list[Dataset]
