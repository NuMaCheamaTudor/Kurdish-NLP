"""Runtime settings, read once from the environment.

Every model path comes from here; nothing in a request can point the server at a
file. Values can also be placed in ``apps/api/.env`` (simple ``KEY=VALUE`` lines);
variables already set in the environment take precedence.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

API_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = API_DIR.parent.parent

DEFAULT_ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "langid" / "experiments" / "baseline-v1"
DEFAULT_NER_MODEL = REPO_ROOT / "kurdish-ner-v1"
DEFAULT_NER_V2_MODEL = REPO_ROOT / "models" / "ner" / "sorani-ner-v2"
DEFAULT_MULTITASK_MODEL = REPO_ROOT / "models" / "multitask" / "kurdish-joint-v1"
DEFAULT_DISTILLED_MODEL = REPO_ROOT / "models" / "multitask" / "kurdish-distilled-v1"
DEFAULT_SORANI_V3_MODEL = REPO_ROOT / "models" / "multitask" / "sorani-ner-v3"
DEFAULT_UNIFIED_MODEL = REPO_ROOT / "models" / "multitask" / "kurdish-unified-v2"
DEFAULT_PARSER_MODEL = REPO_ROOT / "models" / "parsing" / "sorani-parser-v1"
DEFAULT_GRAMMAR_MODEL = REPO_ROOT / "kurdish-pos-output (1)" / "model-best"
DEFAULT_CORS_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173")


def load_env_file(path: Path) -> None:
    """Load ``KEY=VALUE`` lines without overriding the real environment."""

    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def _path(name: str, default: Path | None) -> Path | None:
    value = os.environ.get(name)
    if value is None:
        return default
    if not value.strip():
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path)


def _int(name: str, default: int, minimum: int, maximum: int) -> int:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    number = int(value)
    if not minimum <= number <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return number


def _bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _device(name: str) -> str:
    value = os.environ.get(name, "cpu").strip().lower()
    if value not in {"cpu", "mps", "cuda"}:
        raise ValueError(f"{name} must be cpu, mps or cuda")
    return value


def _origins(name: str) -> tuple[str, ...]:
    value = os.environ.get(name)
    if value is None:
        return DEFAULT_CORS_ORIGINS
    origins = tuple(item.strip() for item in value.split(",") if item.strip())
    if "*" in origins:
        raise ValueError(f"{name} must list explicit origins, not '*'")
    return origins


@dataclass(frozen=True, slots=True)
class Settings:
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR
    default_model: str = "tfidf_lr"
    ner_model_path: Path | None = DEFAULT_NER_MODEL
    ner_v2_model_path: Path | None = DEFAULT_NER_V2_MODEL
    ner_device: str = "cpu"
    grammar_model_path: Path | None = DEFAULT_GRAMMAR_MODEL
    multitask_model_path: Path | None = DEFAULT_MULTITASK_MODEL
    distilled_model_path: Path | None = DEFAULT_DISTILLED_MODEL
    sorani_v3_model_path: Path | None = DEFAULT_SORANI_V3_MODEL
    unified_model_path: Path | None = DEFAULT_UNIFIED_MODEL
    parser_model_path: Path | None = DEFAULT_PARSER_MODEL
    multitask_device: str = "cpu"
    live: bool = True
    speech_root: Path = REPO_ROOT  # Holds configs/speech and models/speech.
    results_dir: Path = REPO_ROOT / "docs" / "research" / "results"
    max_text_chars: int = 5000
    max_body_bytes: int = 64 * 1024
    inference_concurrency: int = 4
    preload: bool = True
    cors_origins: tuple[str, ...] = field(default=DEFAULT_CORS_ORIGINS)

    @classmethod
    def from_env(cls) -> Settings:
        load_env_file(API_DIR / ".env")
        max_text_chars = _int("KNLP_MAX_TEXT_CHARS", 5000, 1, 100_000)
        return cls(
            artifacts_dir=_path("KNLP_ARTIFACTS_DIR", DEFAULT_ARTIFACTS_DIR)
            or DEFAULT_ARTIFACTS_DIR,
            default_model=os.environ.get("KNLP_DEFAULT_MODEL", "tfidf_lr").strip(),
            ner_model_path=_path("KNLP_NER_MODEL_PATH", DEFAULT_NER_MODEL),
            ner_v2_model_path=_path("KNLP_NER_V2_MODEL_PATH", DEFAULT_NER_V2_MODEL),
            ner_device=_device("KNLP_NER_DEVICE"),
            grammar_model_path=_path("KNLP_GRAMMAR_MODEL_PATH", DEFAULT_GRAMMAR_MODEL),
            multitask_model_path=_path("KNLP_MULTITASK_MODEL_PATH", DEFAULT_MULTITASK_MODEL),
            distilled_model_path=_path("KNLP_DISTILLED_MODEL_PATH", DEFAULT_DISTILLED_MODEL),
            sorani_v3_model_path=_path("KNLP_SORANI_NER_V3_MODEL_PATH", DEFAULT_SORANI_V3_MODEL),
            unified_model_path=_path("KNLP_UNIFIED_MODEL_PATH", DEFAULT_UNIFIED_MODEL),
            parser_model_path=_path("KNLP_SORANI_PARSER_MODEL_PATH", DEFAULT_PARSER_MODEL),
            multitask_device=_device("KNLP_MULTITASK_DEVICE"),
            live=_bool("KNLP_LIVE", True),
            max_text_chars=max_text_chars,
            # Room for the JSON envelope and up to 4 UTF-8 bytes per character.
            max_body_bytes=_int(
                "KNLP_MAX_BODY_BYTES",
                max(64 * 1024, max_text_chars * 4 + 4096),
                1024,
                4 * 1024 * 1024,
            ),
            inference_concurrency=_int("KNLP_INFERENCE_CONCURRENCY", 4, 1, 64),
            preload=_bool("KNLP_PRELOAD", True),
            cors_origins=_origins("KNLP_CORS_ORIGINS"),
        )
