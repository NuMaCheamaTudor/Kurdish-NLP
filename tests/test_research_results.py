"""Scores in the written results must exist in the generated result files."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "docs/research"
PAGES = (
    "results-and-discussion.md",
    "distillation-results.md",
    "data-centric-results.md",
    "model-card-sorani-ner-v3.md",
    "model-card-kurdish-unified-v2.md",
    "parsing-results.md",
    "model-card-sorani-parser-v1.md",
    "model-card-kurdish-joint-v1.md",
    "model-card-distillation-teachers.md",
    "model-card-kurdish-distilled-v1.md",
    "inventory.md",
)
# These result files hold percent, seconds and chrF++ points, not fractions.
SPEECH_PAGES = (
    "speech-results.md",
    "model-card-whisper-live.md",
    "model-card-nllb-live.md",
)
NUMBER = re.compile(r"(?<![\d.,/])[+-]?\d+\.\d{2}(?![\d.])")


def leaves(value):
    if isinstance(value, dict):
        value = value.values()
    elif not isinstance(value, list):
        return [value] if isinstance(value, float) else []
    return [x for item in value for x in leaves(item)]


def published() -> set[str]:
    values = []
    for path in (RESEARCH / "results").rglob("*.json"):
        values += leaves(json.loads(path.read_text("utf-8")))
    lock = json.loads((ROOT / "configs/distillation/teachers-v1.lock.json").read_text())
    temperatures = {f"{t['temperature']:.2f}" for t in lock["teachers"].values()}
    return {f"{abs(100 * v):.2f}" for v in values} | temperatures


def published_speech() -> set[str]:
    """The lock holds the means that decided a choice."""
    files = [
        *(RESEARCH / "results/speech").rglob("*.json"),
        ROOT / "configs/speech/selection-v1.lock.json",
    ]
    values = [v for f in files for v in leaves(json.loads(f.read_text("utf-8")))]
    return {f"{abs(v):.2f}" for v in values}


@pytest.mark.parametrize("page", PAGES)
def test_every_score_is_in_a_generated_result_file(page):
    text = (RESEARCH / page).read_text("utf-8")
    found = [n.lstrip("+-") for n in NUMBER.findall(text)]
    assert found
    known = published()
    if page == "inventory.md":
        known |= published_speech()
    assert [n for n in found if n not in known] == []


@pytest.mark.parametrize("page", SPEECH_PAGES)
def test_every_speech_score_is_in_a_generated_result_file(page):
    text = (RESEARCH / page).read_text("utf-8")
    found = [n.lstrip("+-") for n in NUMBER.findall(text)]
    assert found
    known = published_speech()
    assert [n for n in found if n not in known] == []


@pytest.mark.parametrize("page", PAGES + SPEECH_PAGES + ("speech-architecture.md",))
def test_every_local_link_and_figure_exists(page):
    text = (RESEARCH / page).read_text("utf-8")
    links = re.findall(r"\]\(([^)#]+)", text)
    local = [link for link in links if "://" not in link]
    assert local and [x for x in local if not (RESEARCH / x).exists()] == []
