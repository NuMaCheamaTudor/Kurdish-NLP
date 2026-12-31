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


def get(tmp_path, name="benchmarks"):
    settings = make_settings(artifacts_dir=tmp_path / "none", results_dir=tmp_path)
    with TestClient(create_app(settings)) as client:
        return client.get(f"/api/v1/{name}")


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


def test_ablations_stay_visible_next_to_test_results(tmp_path) -> None:
    row = {
        "variant": "joint-uniform", "seed": 1, "task": "kmr-ner", "headline": 0.4,
        "reference": "joint", "reference_headline": 0.5, "difference": -0.1, "low": -0.2, "high": 0.0,
    }  # fmt: skip
    (tmp_path / "dev.json").write_text(json.dumps(RESULT | {"ablations": [row]}))
    (tmp_path / "test.json").write_text(json.dumps(RESULT | {"split": "test"}))
    body = get(tmp_path).json()
    assert body["split"] == "test" and body["ablations"] == [row]


def test_distillation_results_summarize_the_controlled_experiment(tmp_path) -> None:
    assert get(tmp_path, "benchmarks/distillation").status_code == 404
    folder = tmp_path / "distillation"
    folder.mkdir()
    score = {"mean": 0.5, "std": None, "seeds": {"1729": 0.5}, "sampling_interval_95": BOUNDS}
    result = {
        "split": "dev", "missing_runs": ["kd-s7"], "scores": {"kmr-ner": {"kd": score}},
        "comparisons": [], "propagation": {},
    }  # fmt: skip
    (folder / "dev.json").write_text(json.dumps(result))
    rate = {k: {"rate": v} for k, v in
            (("false_person/damaged", 0.2), ("wrong_type/damaged", 0.4), ("missing/damaged", 0.6))}  # fmt: skip
    other = {k: {"rate": 0.0} for k in rate}
    seeds = {"1": {"errors": rate}, "2": {"errors": other}}
    (folder / "controlled-noise.json").write_text(
        json.dumps({"arms": {"sys-ce": {"mean_f1": 0.7, "seeds": seeds}}})
    )
    entry = {
        "registered": {"mean": 0.3}, "without_punctuation": {"mean": 0.4},
        "labelled_punctuation": {"1": 10, "2": 20},
        "by_type_without_punctuation": {"PER": {"precision": 0.1, "recall": 0.2, "f1": 0.13}},
    }  # fmt: skip
    (folder / "punctuation-posthoc.json").write_text(json.dumps({"systems": {"joint": entry}}))
    body = get(tmp_path, "benchmarks/distillation").json()
    assert body["missing_runs"] == ["kd-s7"] and body["propagation"] is None
    assert body["punctuation"] == {}  # Held-out scores never appear beside development scores.
    (folder / "test.json").write_text(json.dumps(result | {"split": "test"}))
    assert get(tmp_path, "benchmarks/distillation").json()["punctuation"]["joint"] == {
        "registered": 0.3, "without_punctuation": 0.4, "labelled_punctuation": 15,
        "person_precision": 0.1, "person_recall": 0.2,
    }  # fmt: skip
    assert body["controlled"]["sys-ce"] == {
        "f1": 0.7, "seeds": 2, "false_person": 0.1, "wrong_type": 0.2, "missing": 0.3,
    }  # fmt: skip


def test_data_centric_results_are_served_once_published(tmp_path) -> None:
    name = "benchmarks/data-centric"
    assert get(tmp_path, name).json()["error"]["code"] == "no_benchmarks"
    score = {"mean": 0.5, "std": None, "seeds": {"1729": 0.5}, "sampling_interval_95": BOUNDS}
    kinds = {"PER": {"precision": 0.5, "recall": 0.4, "f1": 0.44}}
    arm = "datacentric/ner-original"
    result = {
        "missing_runs": [], "selected": {"ner": "ner-original"}, "comparisons": [],
        "scores": {"karim": {arm: score}}, "by_type": {"karim": {arm: kinds}},
    }  # fmt: skip
    (tmp_path / "datacentric").mkdir()
    (tmp_path / "datacentric/test.json").write_text(json.dumps(result))
    body = get(tmp_path, name).json()
    assert body["scores"]["karim"][arm]["mean"] == 0.5
    assert body["by_type"]["karim"][arm] == kinds


def test_parser_results_are_served_once_published(tmp_path) -> None:
    name = "benchmarks/parser"
    assert get(tmp_path, name).json()["error"]["code"] == "no_benchmarks"
    metrics = ("upos", "ufeats", "uas", "las", "las_subtypes")
    part = {
        "mean": dict.fromkeys(metrics, 0.5),
        "interval": {m: [0.4, 0.6] for m in metrics},
        "spread": {},
    }
    result = {
        "release": "treebank", "sentences": 5, "words": 50, "words_not_in_training": 2,
        "systems": {"parser": {"seeds": 3, "all_words": part, "without_punctuation": part}},
        "relations": {"nsubj": {"words": 7, "las": 0.9}},
    }  # fmt: skip
    (tmp_path / "parsing").mkdir()
    (tmp_path / "parsing/test.json").write_text(json.dumps(result))
    body = get(tmp_path, name).json()
    assert body["systems"]["parser"]["all_words"]["interval"]["las"] == [0.4, 0.6]
    assert body["relations"] == result["relations"]


def test_datasets_are_served_with_their_label_provenance(tmp_path) -> None:
    assert get(tmp_path, "datasets").json()["error"]["code"] == "no_datasets"
    body = get(Settings().results_dir, "datasets").json()["datasets"]
    by_name = {d["release"]: d for d in body}
    assert by_name["sorani-ner-v2.0"]["label_quality"] == "silver"
    assert by_name["sorani-ner-external-v1.0"]["records"]["train"] == 0
    assert by_name["kurmanji-pos-v2.1"]["records"] == {"train": 119, "dev": 46, "test": 759}


def test_tracked_results_match_the_schema() -> None:
    folder = Settings().results_dir
    if not any((folder / f"{split}.json").is_file() for split in ("dev", "test")):
        pytest.skip("No tracked results yet")
    assert get(folder).status_code == 200
    if any((folder / "distillation" / f"{split}.json").is_file() for split in ("dev", "test")):
        assert get(folder, "benchmarks/distillation").status_code == 200
    if (folder / "datacentric" / "test.json").is_file():
        assert get(folder, "benchmarks/data-centric").status_code == 200


def test_speech_results_appear_part_by_part(tmp_path) -> None:
    assert get(tmp_path, "benchmarks/speech").status_code == 404
    folder = tmp_path / "speech"
    (folder / "dev").mkdir(parents=True)

    def save(name, value):
        (folder / f"{name}.json").write_text(json.dumps(value))

    seconds = {"final": {"median": 0.3, "p95": 0.4}}
    save(
        "dev/timing-w",
        {"checkpoint": "w", "seconds": seconds, "peak_megabytes": 5, "file_megabytes": 4},
    )
    save("dev/recognition-w-greedy", {"mean_wer": 20.0})
    body = get(tmp_path, "benchmarks/speech").json()
    assert body["candidates"][0]["mean_wer"] == 20.0 and not body["candidates"][0]["chosen"]
    assert body["recognition"] == body["translation"] == [] and body["latency"] is None

    wer = {"wer": 9.0, "interval_95": [8, 10], "edits": 9, "words": 100, "recordings": 3}
    save("test-recognition", {"scores": {"w": {"en": wer}, "small": {"en": wer}}})
    chrf = {"chrf": 40.0, "interval_95": [39, 41], "bleu": 12.0, "sentences": 2}
    save("test-translation", {"scores": {"en-ckb": chrf, "ro-ckb": chrf}})
    gap = {"difference": -2.0, "interval_95": [-3, -1]}
    heard = {"live": chrf, "from_true_transcript": chrf, "live_minus_true_transcript": gap}
    stream = {"recognition": wer, "language_correct": 99.0, "without_text": 0, "ckb": heard}
    save("test-stream", {"scores": {"en": stream}})
    body = get(tmp_path, "benchmarks/speech").json()
    assert body["candidates"][0]["chosen"]
    assert [r["chosen"] for r in body["recognition"]] == [True, False]
    english, romanian = body["translation"]
    assert english["live_minus_true_transcript"]["difference"] == -2.0
    assert romanian["live"] is None and body["rated_by_people"] is False
