from __future__ import annotations

import json
import logging
import time

from fastapi import APIRouter, Request

from app.errors import ApiError
from app.languages import LANGUAGES
from app.routes.deps import Service, run_inference
from app.schemas.analyze import AnalyzeRequest, AnalyzeResponse
from app.schemas.benchmarks import (
    BenchmarksResponse,
    ControlledArm,
    DataCentricResponse,
    DatasetsResponse,
    DistillationResponse,
    ParserResponse,
    WithoutPunctuation,
)
from app.schemas.common import ErrorResponse, LanguageDetail
from app.schemas.detect import DetectRequest, DetectResponse
from app.schemas.live import SpeechResults
from app.schemas.models import Limits, ModelsResponse
from app.services.speech_results import speech_results

DOCUMENTATION_URL = (
    "https://github.com/NuMaCheamaTudor/Kurdish-NLP/blob/main/docs/language-identification.md"
)

logger = logging.getLogger("kurdish_nlp.api")

router = APIRouter(
    prefix="/api/v1",
    responses={
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)


@router.get("/models", response_model=ModelsResponse, tags=["models"])
async def list_models(request: Request, service: Service) -> ModelsResponse:
    await run_inference(request, service.langid.ensure_loaded)
    return ModelsResponse(
        models=service.langid.describe() + service.task_model_infos(),
        tasks=service.tasks(),
        languages=[
            LanguageDetail(
                code=info.code,
                name=info.name,
                alt_name=info.alt_name,
                kurdish=info.kurdish,
                script=info.script,
                direction=info.direction,  # type: ignore[arg-type]
            )
            for info in LANGUAGES.values()
        ],
        limits=Limits(max_text_chars=service.max_text_chars),
        default_model=service.langid.default_model,
        documentation_url=DOCUMENTATION_URL,
    )


@router.get("/benchmarks", response_model=BenchmarksResponse, tags=["models"])
def benchmarks(request: Request) -> BenchmarksResponse:
    """Test results when they exist, otherwise development results."""
    folder = request.app.state.settings.results_dir
    for split in ("test", "dev"):
        path = folder / f"{split}.json"
        if path.is_file():
            result = BenchmarksResponse.model_validate_json(path.read_bytes())
            development = folder / "dev.json"
            if split == "test" and development.is_file():
                # Ablations are only ever scored on development data.
                other = BenchmarksResponse.model_validate_json(development.read_bytes())
                result.ablations = other.ablations
            return result
    raise ApiError(404, "no_benchmarks", "No benchmark results have been published yet.")


@router.get("/benchmarks/distillation", response_model=DistillationResponse, tags=["models"])
def distillation(request: Request) -> DistillationResponse:
    """Held-out results of the distillation study, otherwise development results."""
    folder = request.app.state.settings.results_dir / "distillation"
    path = next((p for s in ("test", "dev") if (p := folder / f"{s}.json").is_file()), None)
    if path is None:
        raise ApiError(404, "no_benchmarks", "No distillation results have been published yet.")
    value = json.loads(path.read_bytes())
    controlled = folder / "controlled-noise.json"
    if controlled.is_file():
        value["controlled"] = {
            # Damage at random positions has no typical words, so all words count.
            arm: damaged_label_result(entry, "all" if arm.startswith("rand-") else "damaged")
            for arm, entry in json.loads(controlled.read_bytes())["arms"].items()
        }
    posthoc = folder / "punctuation-posthoc.json"
    if value["split"] == "test" and posthoc.is_file():
        systems = json.loads(posthoc.read_bytes())["systems"]
        value["punctuation"] = {arm: without_punctuation(entry) for arm, entry in systems.items()}
    value["propagation"] = value.get("propagation") or None
    return DistillationResponse.model_validate(value)


@router.get("/benchmarks/data-centric", response_model=DataCentricResponse, tags=["models"])
def data_centric(request: Request) -> DataCentricResponse:
    """Held-out results of the data-centric study."""
    path = request.app.state.settings.results_dir / "datacentric" / "test.json"
    if not path.is_file():
        raise ApiError(404, "no_benchmarks", "No data-centric results have been published yet.")
    return DataCentricResponse.model_validate_json(path.read_bytes())


@router.get("/benchmarks/parser", response_model=ParserResponse, tags=["models"])
def parser(request: Request) -> ParserResponse:
    """Scores of the Sorani parser on the sentences that people verified."""
    path = request.app.state.settings.results_dir / "parsing" / "test.json"
    if not path.is_file():
        raise ApiError(404, "no_benchmarks", "No parser results have been published yet.")
    return ParserResponse.model_validate_json(path.read_bytes())


def without_punctuation(entry: dict) -> WithoutPunctuation:
    marks = list(entry["labelled_punctuation"].values())
    person = entry["by_type_without_punctuation"]["PER"]
    return WithoutPunctuation(
        registered=entry["registered"]["mean"],
        without_punctuation=entry["without_punctuation"]["mean"],
        labelled_punctuation=sum(marks) / len(marks),
        person_precision=person["precision"],
        person_recall=person["recall"],
    )


def damaged_label_result(entry: dict, words: str) -> ControlledArm:
    runs = list(entry["seeds"].values())
    rates = {
        kind: sum(r["errors"][f"{kind}/{words}"]["rate"] for r in runs) / len(runs)
        for kind in ("false_person", "wrong_type", "missing")
    }
    return ControlledArm(f1=entry["mean_f1"], seeds=len(runs), **rates)


@router.get("/benchmarks/speech", response_model=SpeechResults, tags=["models"])
def speech(request: Request) -> SpeechResults:
    """Recognition, translation and latency of the live speech study."""
    found = speech_results(request.app.state.settings.results_dir / "speech")
    if found is None:
        raise ApiError(404, "no_benchmarks", "No speech results have been published yet.")
    return found


@router.get("/datasets", response_model=DatasetsResponse, tags=["models"])
def datasets(request: Request) -> DatasetsResponse:
    """Size, license and label provenance of every corpus in the study."""
    path = request.app.state.settings.results_dir / "datasets.json"
    if not path.is_file():
        raise ApiError(404, "no_datasets", "No dataset information has been published yet.")
    return DatasetsResponse.model_validate_json(path.read_bytes())


@router.post("/detect", response_model=DetectResponse, tags=["language"])
async def detect(body: DetectRequest, request: Request, service: Service) -> DetectResponse:
    started = time.perf_counter()
    response = await run_inference(request, lambda: service.detect(body))
    # Metadata only: the submitted text is never logged.
    logger.info(
        "detect model=%s policy=%s chars=%d result=%s %.1fms",
        response.model.id,
        response.policy.name,
        response.input.characters,
        response.language.code,
        (time.perf_counter() - started) * 1000,
    )
    return response


@router.post("/analyze", response_model=AnalyzeResponse, tags=["analysis"])
async def analyze(body: AnalyzeRequest, request: Request, service: Service) -> AnalyzeResponse:
    started = time.perf_counter()
    response = await run_inference(request, lambda: service.analyze(body))
    logger.info(
        "analyze task=%s language=%s/%s chars=%d %.1fms",
        response.task,
        response.language.mode,
        response.language.code,
        len(body.text),
        (time.perf_counter() - started) * 1000,
    )
    return response
