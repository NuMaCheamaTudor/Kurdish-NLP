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


class StudyScore(BaseModel):
    mean: float
    std: float | None
    seeds: dict[str, float]
    sampling_interval_95: Interval
    precision: float | None = None
    recall: float | None = None


class StudyComparison(BaseModel):
    question: str
    board: str
    left: str
    right: str
    difference: float
    low: float
    high: float
    p_holm: float
    interval_with_seeds: Interval
    difference_by_seed: list[float]


class Repeated(BaseModel):
    all: float
    false_person: float


class PropagationSystem(BaseModel):
    teacher_errors_repeated: Repeated
    false_words: dict[str, float]
    false_words_taught_by_the_labels: dict[str, float]


class Propagation(BaseModel):
    teacher: str
    systems: dict[str, PropagationSystem]


class ControlledArm(BaseModel):
    f1: float
    seeds: int
    false_person: float = Field(description="Error rate on word forms that were damaged.")
    wrong_type: float
    missing: float


class WithoutPunctuation(BaseModel):
    """AgaCKNER scores before and after punctuation loses its entity labels."""

    registered: float
    without_punctuation: float
    labelled_punctuation: float = Field(description="Punctuation marks labelled, per run.")
    person_precision: float
    person_recall: float


class DistillationResponse(BaseModel):
    """The tracked result files of the distillation study."""

    split: Literal["dev", "test"]
    missing_runs: list[str]
    scores: dict[str, dict[str, StudyScore]]
    comparisons: list[StudyComparison]
    propagation: Propagation | None = None
    controlled: dict[str, ControlledArm] = Field(
        default={}, description="Training on labels that were damaged on purpose."
    )
    punctuation: dict[str, WithoutPunctuation] = Field(
        default={}, description="Post hoc: added after the held-out results were known."
    )


class TypeScore(BaseModel):
    precision: float
    recall: float
    f1: float


class DataCentricResponse(BaseModel):
    """The tracked result file of the data-centric study."""

    missing_runs: list[str]
    selected: dict[str, str] = Field(description="Arm chosen per group, on development data.")
    scores: dict[str, dict[str, StudyScore]]
    comparisons: list[StudyComparison]
    by_type: dict[str, dict[str, dict[str, TypeScore]]] = Field(
        default={}, description="Data set, system, entity type."
    )


class ParserScores(BaseModel):
    upos: float
    ufeats: float
    uas: float
    las: float
    las_subtypes: float


class ParserSummary(BaseModel):
    mean: ParserScores
    interval: dict[str, tuple[float, float]] = Field(description="95%, over sentences.")


class ParserSystem(BaseModel):
    seeds: int
    all_words: ParserSummary
    without_punctuation: ParserSummary


class RelationScore(BaseModel):
    words: int
    las: float


class ParserResponse(BaseModel):
    """The tracked result file of the Sorani parser."""

    release: str
    sentences: int
    words: int
    systems: dict[str, ParserSystem]
    relations: dict[str, RelationScore]


class Dataset(BaseModel):
    release: str
    title: str
    task: str
    language: str
    script: str
    license: str
    reference: str
    label_quality: Literal["human", "corrected", "silver", "source", "derived", "none"]
    labels_made_by: str
    caution: str
    records: dict[Literal["train", "dev", "test"], int]


class DatasetsResponse(BaseModel):
    datasets: list[Dataset]
