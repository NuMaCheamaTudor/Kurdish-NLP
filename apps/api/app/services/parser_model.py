"""The Sorani parser behind the interface of the other task models."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from app.errors import ApiError
from app.schemas.analyze import GrammarResult, Sentence, Token
from app.schemas.models import Evaluation
from app.services.multitask_models import REPO_ROOT, MultitaskTaskModel, SharedBundle

logger = logging.getLogger("kurdish_nlp.api.parser")

TASK = "ckb-parse"
SERVED = {
    TASK: (
        "grammar",
        "ckb",
        "Sorani parser (experimental)",
        (
            "Universal POS tags, word features and a dependency tree for Sorani. "
            "Trained on labels written by an LLM. Non-commercial use only."
        ),
        "Human-verified labels",
    )
}


class ParserBundle(SharedBundle):
    """Same checks as for the shared models, with another registry and loader."""

    def _pinned(self) -> str:
        from kurdish_nlp.multitask.inference import BundleError
        from kurdish_nlp.parsing.inference import pinned_digest

        assert self.path is not None
        digest = pinned_digest(REPO_ROOT, self.path.name)
        if digest is None:
            raise BundleError("No released version of this model bundle is registered.")
        return digest

    def _open(self) -> Any:
        from kurdish_nlp.parsing.inference import SoraniParser

        return SoraniParser.load(self.path, device=self.device, pinned=self._pinned())


class ParserModel(MultitaskTaskModel):
    def __init__(self, path: Path | None, device: str = "cpu") -> None:
        super().__init__(ParserBundle(path, device), TASK, served=SERVED, model_id="sorani-parser")

    @property
    def reasons(self) -> list[str]:
        return self.bundle.reasons

    @property
    def evaluations(self) -> list[Evaluation]:
        if not self.available:
            return []
        assert self.bundle.manifest is not None
        return [
            Evaluation(
                dataset=self.bundle.manifest["training_release"],
                metric=result["headline_metric"],
                score=result["headline"],
                records=result["records"],
                labels=self.label_source,
            )
            for result in self.bundle.manifest["test"].values()
        ]

    def run(self, text: str) -> GrammarResult:
        try:
            with self.bundle.lock:
                found = self.bundle.tagger.parse(text)
        except Exception as error:
            logger.warning("%s inference failed: %s", self.spec.id, type(error).__name__)
            raise ApiError(
                503, "task_inference_failed", f"{self.spec.name} inference failed."
            ) from error
        return GrammarResult(
            model=self.ref(),
            sentences=[Sentence(**s) for s in found["sentences"]],
            tokens=[Token(index=i, **word) for i, word in enumerate(found["tokens"])],
        )
