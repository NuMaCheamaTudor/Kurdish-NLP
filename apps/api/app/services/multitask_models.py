"""Task models served from shared multitask bundles.

The bundles are the joint model, the same architecture trained with teachers, and two
models of the data-centric study with better training data. All tasks of a bundle share
one encoder, so its weights are verified and loaded once, on first use. Each task is
registered as its own model, which lets the routing in ``analysis`` treat it exactly like
a spaCy pipeline.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

from app.errors import ApiError
from app.schemas.analyze import EntitiesResult, Entity, GrammarResult, TaskModelRef, Token
from app.schemas.models import Evaluation
from app.services.spacy_models import TaskModelSpec, missing_packages

logger = logging.getLogger("kurdish_nlp.api.multitask")

REPO_ROOT = Path(__file__).resolve().parents[4]
# task -> (Studio task, language, display name, description, what the labels are)
SERVED = {
    "kmr-ner": (
        "entities",
        "kmr",
        "Kurmanji NER",
        "Persons, places, organizations and other names in Kurmanji.",
        "Manual labels",
    ),
    "ckb-ner": (
        "entities",
        "ckb",
        "Sorani NER (multitask)",
        (
            "Sorani entities from the shared model, trained on the same labels as "
            "Sorani NER v2 and with the same false persons."
        ),
        "Lexicon-generated labels",
    ),
    "ckb-pos": (
        "grammar",
        "ckb",
        "Sorani POS",
        "Eight coarse part-of-speech tags for Sorani. No lemmas or dependencies.",
        "Expert-corrected labels",
    ),
    "kmr-pos": (
        "grammar",
        "kmr",
        "Kurmanji POS (experimental)",
        "Universal POS tags for Kurmanji. Trained on very little Kurmanji: expect errors.",
        "Manual labels",
    ),
}

# The student has the same heads and data. Only its training targets differ.
DISTILLED = {
    task: (
        kind,
        language,
        f"{name.partition(' (')[0]} (distilled)",
        "Same architecture as the joint model, trained with four teacher models. Experimental.",
        labels,
    )
    for task, (kind, language, name, _, labels) in SERVED.items()
}

# Models of the data-centric study. Their Sorani entity types differ from v2.
# v3 met the condition that was registered for a new default (data-centric-protocol.md).
SORANI_V3 = {
    "ckb-ner-v3": (
        "entities",
        "ckb",
        "Sorani NER v3",
        (
            "Trained on human labels, with 15 types such as persons, places, dates and money. "
            "Far fewer false persons than Sorani NER v2."
        ),
        "Manual labels",
    )
}
UNIFIED = {
    "ckb-ner-v3": (
        "entities",
        "ckb",
        "Sorani NER (unified)",
        "The types of Sorani NER v3 from one model for all tasks. Experimental.",
        "Manual labels",
    ),
    **{
        task: (
            kind,
            language,
            f"{name.partition(' (')[0]} (unified)",
            "One model for all tasks, trained on better data. Experimental.",
            labels,
        )
        for task, (kind, language, name, _, labels) in SERVED.items()
        if task != "ckb-ner"
    },
    "kmr-pos": (
        "grammar",
        "kmr",
        "Kurmanji POS (unified)",
        (
            "Universal POS tags for Kurmanji, trained on more Kurmanji text than the joint "
            "model. On test text, one word in eight to one in five is wrong."
        ),
        "Manual labels",
    ),
}
# Tasks for which the unified model comes before the joint model. For its other tasks it
# has to be chosen.
UNIFIED_DEFAULTS = ("kmr-pos",)

PARTS = {"ud": "UD", "bezeyni": "Bezeyni"}
# Independent human labels, if the bundle was scored on them.
INDEPENDENT = {
    "ckb-ner": ("agackner", "sorani-ner-external-v1.0 (AgaCKNER)"),
    "ckb-ner-v3": ("agackner", "sorani-ner-external-v1.0 (AgaCKNER)"),
    "kmr-pos": ("morad2024", "Morad et al. (2024)"),
}


class SharedBundle:
    """Lazy, thread-safe owner of one ``Tagger``."""

    def __init__(self, path: Path | None, device: str = "cpu") -> None:
        self.path, self.device = path, device
        self.lock = threading.Lock()
        self.reasons: list[str] = []
        self.manifest: dict[str, Any] | None = None
        self.tagger: Any = None
        self.attempted = False

    def _pinned(self) -> str:
        from kurdish_nlp.multitask.inference import BundleError, pinned_digest

        assert self.path is not None
        digest = pinned_digest(REPO_ROOT, self.path.name)
        if digest is None:
            raise BundleError("No released version of this model bundle is registered.")
        return digest

    def prepare(self) -> None:
        """Check that the bundle is present without loading its weights."""
        from kurdish_nlp.multitask.inference import BundleError, inspect

        with self.lock:
            if self.manifest is not None or self.reasons:
                return
            if self.path is None:
                self.reasons = ["The multitask model is disabled in server settings."]
                return
            try:
                self.manifest = inspect(self.path, pinned=self._pinned())
            except (BundleError, OSError) as error:
                self.reasons = [str(error)]
                return
            self.reasons = missing_packages("torch", "transformers", "safetensors")

    def _open(self) -> Any:
        from kurdish_nlp.multitask.inference import Tagger

        return Tagger.load(self.path, device=self.device, pinned=self._pinned())

    def load(self) -> None:
        from kurdish_nlp.multitask.inference import BundleError

        self.prepare()
        with self.lock:
            if self.attempted or self.reasons:
                return
            self.attempted = True
            try:
                self.tagger = self._open()
            except ImportError:
                self.reasons = ["PyTorch and Transformers are not installed."]
            except BundleError as error:
                self.reasons = [str(error)]
            except Exception as error:  # noqa: BLE001 - reported as unavailable
                logger.warning("multitask bundle failed to load: %s", type(error).__name__)
                self.reasons = ["The model failed to load."]


class MultitaskTaskModel:
    """One task of the bundle, with the interface of ``SpacyTaskModel``."""

    framework = "PyTorch + XLM-RoBERTa"

    def __init__(
        self,
        bundle: SharedBundle,
        task: str,
        family: str = "multitask",
        served: dict = SERVED,
        model_id: str | None = None,
    ) -> None:
        kind, language, name, description, self.label_source = served[task]
        self.bundle, self.task = bundle, task
        self.spec = TaskModelSpec(
            id=model_id or f"{family}-{task}",
            task=kind,  # type: ignore[arg-type]
            name=name,
            description=description,
            languages=(language,),
            path=bundle.path,
            required_components=(),
            device=bundle.device,
        )

    @property
    def reasons(self) -> list[str]:
        if self.bundle.manifest is not None and self.task not in self.bundle.manifest["tasks"]:
            return ["The installed bundle does not include this task."]
        return self.bundle.reasons

    @property
    def available(self) -> bool:
        return self.bundle.manifest is not None and not self.reasons

    @property
    def ready(self) -> bool:
        return self.bundle.tagger is not None and self.available

    @property
    def version(self) -> str | None:
        manifest = self.bundle.manifest
        return manifest["bundle_id"].rsplit("-v", 1)[-1] if manifest else None

    @property
    def artifact_sha256(self) -> str | None:
        manifest = self.bundle.manifest
        return manifest["files"]["model.safetensors"] if manifest else None

    @property
    def evaluations(self) -> list[Evaluation]:
        if not self.available:
            return []
        assert self.bundle.manifest is not None
        results = self.bundle.manifest["test"]
        # The two Kurmanji POS varieties are never merged into one number.
        names = [n for n in results if n.startswith(f"{self.task}@")] or [self.task]
        found = [
            Evaluation(
                dataset=self.bundle.manifest["training_releases"][self.task]
                + (f" ({PARTS[name.split('@')[1]]})" if "@" in name else ""),
                metric=results[name]["headline_metric"],
                score=results[name]["headline"],
                records=results[name]["records"],
                labels=self.label_source,
            )
            for name in names
        ]
        key, dataset = INDEPENDENT.get(self.task, ("", ""))
        if key in results:
            found.append(
                Evaluation(
                    dataset=dataset,
                    metric=results[key]["headline_metric"],
                    score=results[key]["headline"],
                    records=results[key]["records"],
                    labels="Manual labels",
                )
            )
        return found

    def prepare(self) -> None:
        self.bundle.prepare()

    def load(self) -> None:
        self.bundle.load()

    def ref(self) -> TaskModelRef:
        return TaskModelRef(id=self.spec.id, name=self.spec.name, version=self.version)

    def run(self, text: str) -> EntitiesResult | GrammarResult:
        tagger = self.bundle.tagger
        try:
            with self.bundle.lock:
                if self.spec.task == "entities":
                    found = tagger.entities(text, self.task)
                else:
                    found = tagger.tokens(text, self.task)
        except Exception as error:
            logger.warning("%s inference failed: %s", self.spec.id, type(error).__name__)
            raise ApiError(
                503, "task_inference_failed", f"{self.spec.name} inference failed."
            ) from error
        if self.spec.task == "entities":
            labels = {x[2:] for x in tagger.manifest["tasks"][self.task] if x != "O"}
            return EntitiesResult(
                model=self.ref(), labels=sorted(labels), entities=[Entity(**e) for e in found]
            )
        tokens = [
            Token(
                index=i,
                text=word["text"],
                start=word["start"],
                end=word["end"],
                pos=word["label"],
                confidence=word["confidence"],
            )
            for i, word in enumerate(found)
        ]
        return GrammarResult(model=self.ref(), sentences=[], tokens=tokens)


def multitask_models(path: Path | None, device: str = "cpu") -> list[MultitaskTaskModel]:
    bundle = SharedBundle(path, device)
    return [MultitaskTaskModel(bundle, task) for task in SERVED]


def distilled_models(path: Path | None, device: str = "cpu") -> list[MultitaskTaskModel]:
    bundle = SharedBundle(path, device)
    return [MultitaskTaskModel(bundle, task, "distilled", DISTILLED) for task in DISTILLED]


def sorani_v3_models(path: Path | None, device: str = "cpu") -> list[MultitaskTaskModel]:
    bundle = SharedBundle(path, device)
    return [MultitaskTaskModel(bundle, "ckb-ner-v3", served=SORANI_V3, model_id="sorani-ner-v3")]


def unified_models(path: Path | None, device: str = "cpu") -> list[MultitaskTaskModel]:
    bundle = SharedBundle(path, device)
    return [MultitaskTaskModel(bundle, task, "unified", UNIFIED) for task in UNIFIED]
