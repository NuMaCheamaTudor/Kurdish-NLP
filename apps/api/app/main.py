"""FastAPI application factory.

Run locally with ``uvicorn app.main:app --app-dir apps/api --port 8000``.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import anyio
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.config import Settings
from app.errors import install_error_handlers
from app.middleware import BodySizeLimitMiddleware
from app.routes import health, live, v1
from app.services.analysis import AnalysisService, legacy_task_specs, sorani_v2_spec
from app.services.langid import LanguageIdService
from app.services.live import LiveService
from app.services.multitask_models import (
    UNIFIED_DEFAULTS,
    distilled_models,
    multitask_models,
    sorani_v3_models,
    unified_models,
)
from app.services.parser_model import ParserModel

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def build_service(settings: Settings) -> AnalysisService:
    unified = unified_models(settings.unified_model_path, settings.multitask_device)
    promoted = [model for model in unified if model.task in UNIFIED_DEFAULTS]
    return AnalysisService(
        LanguageIdService(settings.artifacts_dir, settings.default_model),
        [sorani_v2_spec(settings.ner_v2_model_path, settings.ner_device)]
        + legacy_task_specs(settings.ner_model_path, settings.grammar_model_path),
        max_text_chars=settings.max_text_chars,
        # Order is preference. v3 replaced v2 by a rule registered before its evaluation;
        # v2 stays as the fallback. The unified model replaced the joint model for Kurmanji
        # POS by a decision after the evaluation (docs/research/journal.md, milestone 13);
        # the joint model is the fallback. The experimental models come last.
        preferred_models=sorani_v3_models(settings.sorani_v3_model_path, settings.multitask_device)
        + promoted,
        extra_models=multitask_models(settings.multitask_model_path, settings.multitask_device)
        + distilled_models(settings.distilled_model_path, settings.multitask_device)
        + [model for model in unified if model not in promoted]
        + [ParserModel(settings.parser_model_path, settings.multitask_device)],
    )


def create_app(
    settings: Settings | None = None,
    service: AnalysisService | None = None,
    live_service: LiveService | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    analysis = service or build_service(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.inference_limiter = anyio.CapacityLimiter(settings.inference_concurrency)
        if settings.preload:
            await anyio.to_thread.run_sync(analysis.load)
        else:
            # Language ID loads on first use; spaCy availability is still checked
            # now so /models never reports an unchecked task as ready.
            for model in analysis.task_models:
                model.prepare()
        # The speech models load with the first live session, never here.
        yield
        app.state.live.close()

    app = FastAPI(
        title="Kurdish NLP API",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url=None,
    )
    app.state.analysis = analysis
    app.state.settings = settings
    app.state.live = live_service or LiveService(settings.speech_root, enabled=settings.live)
    install_error_handlers(app)
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_body_bytes)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        max_age=600,
    )
    app.include_router(health.router)
    app.include_router(v1.router)
    app.include_router(live.router)
    return app


app = create_app()
