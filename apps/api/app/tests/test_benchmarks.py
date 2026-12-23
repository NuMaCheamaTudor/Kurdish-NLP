"""The benchmark endpoint serves tracked result files and never invents one."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.tests.helpers import make_settings

BOUNDS = {"low": 0.4, "high": 0.6, "samples": 2000}
RESULT = {
    "split": "dev",
    "missing_runs": ["joint-s7"],
    "scores": {
        "kmr-ner": {
            "joint": {
                "mean": 0.5,
                "std": None,
                "seeds": {"1729": 0.5},
                "macro_f1_mean": 0.4,
                "test_sampling_interval_95": BOUNDS,
            }
        }
    },
    "classical": {"kmr-ner": {"lexicon": {"headline": 0.3, "interval": BOUNDS}}},
    "primary": [],
    "secondary": [],
    "external": {},
}


def get(tmp_path):
    settings = make_settings(artifacts_dir=tmp_path / "none", results_dir=tmp_path)
    with TestClient(create_app(settings)) as client:
        return client.get("/api/v1/benchmarks")


def test_no_published_result_is_a_404(tmp_path) -> None:
    response = get(tmp_path)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "no_benchmarks"


def test_test_results_replace_development_results(tmp_path) -> None:
    (tmp_path / "dev.json").write_text(json.dumps(RESULT))
    body = get(tmp_path).json()
    assert body["split"] == "dev" and body["missing_runs"] == ["joint-s7"]
    assert body["scores"]["kmr-ner"]["joint"]["mean"] == 0.5
    (tmp_path / "test.json").write_text(json.dumps(RESULT | {"split": "test"}))
    assert get(tmp_path).json()["split"] == "test"


def test_tracked_results_match_the_schema() -> None:
    folder = Settings().results_dir
    if not any((folder / f"{split}.json").is_file() for split in ("dev", "test")):
        pytest.skip("No tracked results yet")
    assert get(folder).status_code == 200
