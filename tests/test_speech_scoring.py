"""Scores, statistics, the registered selection rules and the gate in front of test data."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from kurdish_nlp.speech import benchmark, checkpoints, scoring
from kurdish_nlp.speech.engines import PLAIN, repetition, sentences
from kurdish_nlp.speech.segmenter import SAMPLE_RATE

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/speech/live-v1.json").read_text("utf-8"))


@pytest.mark.parametrize(
    ("reference", "hypothesis", "expected"),
    [
        ("a b c", "a b c", 0),
        ("a b c", "a x c", 1),
        ("a b c", "a c", 1),
        ("a b", "a b c d", 2),
        ("", "a b", 2),
        ("a b", "", 2),
        ("a b c d", "b c d e", 2),
    ],
)
def test_edits_count_words(reference, hypothesis, expected):
    assert scoring.edits(reference.split(), hypothesis.split()) == expected


def test_wer_weights_words_and_keeps_recordings_of_a_sentence_together():
    result = scoring.wer(
        [1, 1, 2], ["a b c d", "a b c d", "x"], ["a b c d", "a b c z", "y"], str.split
    )
    assert (result["edits"], result["words"], result["wer"]) == (2, 9, 22.22)
    low, high = result["interval_95"]
    # Two groups: a sample holds only sentence 1 (1/8), only sentence 2 (1/1) or both.
    assert (low, high) == (12.5, 100.0)


def test_intervals_are_reproducible():
    rows = [np.array([i % 3, 10]) for i in range(50)]
    ratio = lambda s: 100 * s[0] / s[1]
    first = scoring.interval(rows, ratio, samples=500, seed=1)
    assert first == scoring.interval(rows, ratio, samples=500, seed=1)
    assert first[0] < 9.8 < first[1]


def test_a_system_compared_with_itself_differs_by_nothing():
    texts = ["a b c", "d e f"]
    result = scoring.wer_difference(
        [1, 2], texts, ["a b", "d"], ["a b", "d"], str.split
    )
    assert result == {"difference": 0.0, "interval_95": [0.0, 0.0]}


def test_translation_scores_and_paired_difference():
    pytest.importorskip("sacrebleu")
    truth = ["Ez diçim malê niha.", "Tu li ku derê yî îro?"]
    best = scoring.translation(truth, truth)
    assert best["chrf"] == 100.0 and best["sentences"] == 2
    gap = scoring.translation_difference(truth, truth, ["Ez diçim.", "Tu li ku?"])
    assert gap["difference"] > 0 and gap["interval_95"][0] > 0


def test_spread_of_nothing_is_not_zero_seconds():
    assert scoring.spread([]) == {"count": 0}
    assert scoring.spread([1, 2, 3])["median"] == 2


def test_sentences_are_split_but_not_at_abbreviations():
    split = sentences("Dr. Smith came at 5 p.m. He left. Did he? Yes.", "en")
    assert split[0].startswith("Dr. Smith came") and split[-2:] == ["Did he?", "Yes."]
    assert sentences("Str. Lungă nr. 5 este aici. Și acolo.", "ro") == [
        "Str. Lungă nr. 5 este aici.",
        "Și acolo.",
    ]
    assert sentences("  ", "en") == []


def test_quotes_unknown_to_the_translator_are_replaced():
    assert "„Da”, a zis – ’bine’…".translate(PLAIN) == "\"Da\", a zis - 'bine'..."


def test_loops_are_recognized():
    assert repetition("Mulțumim. " * 30) > 2.4 > repetition("O propoziție obișnuită.")
    assert repetition("") == 0


# Selection -------------------------------------------------------------------


def heard(wer, partial=30.0):
    scores = {x: {"partial": {"wer": partial}} for x in ("en", "ro")}
    return {"mean_wer": wer, "scores": scores}


@pytest.fixture
def study(tmp_path):
    """A copy of the study with invented development results."""
    shutil.copytree(ROOT / "configs/speech", tmp_path / "configs/speech")
    (tmp_path / benchmark.LOCK).unlink(missing_ok=True)
    folder = tmp_path / benchmark.RESULTS / "dev"
    folder.mkdir(parents=True)

    def save(name, value):
        (folder / f"{name}.json").write_text(json.dumps(value), "utf-8")

    for i, name in enumerate(CONFIG["recognition"]["candidates"]):
        seconds = {"final": {"p95": 0.5}}
        save(
            f"timing-{name}",
            {
                "seconds": seconds,
                "peak_megabytes": 900,
                "file_megabytes": 100 * (i + 1),
            },
        )
        save(f"recognition-{name}-greedy", heard(30.0 - i))
        for window in ("medium", "full"):
            save(f"partial-{name}-{window}", heard(30.0))
    for name in CONFIG["translation"]["candidates"]:
        for beam in CONFIG["translation"]["beams"]:
            save(f"translation-{name}-beam{beam}", {"mean_chrf": 40.0})
    for ms in CONFIG["segmentation"]["min_silence_ms"]:
        save(f"stream-{ms}", {"mean_agreement_chrf": 80.0})
    save("save", None)
    return tmp_path, save


def settings_scores(save, name, scores):
    for setting, value in scores.items():
        save(f"recognition-{name}-{setting}", heard(value))


def test_too_slow_or_too_large_checkpoints_cannot_win(study):
    root, save = study
    names = CONFIG["recognition"]["candidates"]
    slow = {
        "seconds": {"final": {"p95": 1.6}},
        "peak_megabytes": 900,
        "file_megabytes": 1,
    }
    save(f"timing-{names[-1]}", slow)
    big = {
        "seconds": {"final": {"p95": 0.5}},
        "peak_megabytes": 3001,
        "file_megabytes": 1,
    }
    save(f"timing-{names[-2]}", big)
    assert benchmark.choose(root, partly=True)["recognition"] == names[-3]


def test_within_the_tolerance_the_smaller_file_wins(study):
    root, save = study
    names = CONFIG["recognition"]["candidates"]
    save(f"recognition-{names[2]}-greedy", heard(23.5))  # Best is 23.0.
    assert benchmark.choose(root, partly=True)["recognition"] == names[2]
    save(f"recognition-{names[2]}-greedy", heard(23.51))
    assert benchmark.choose(root, partly=True)["recognition"] == names[-1]


def test_the_fastest_equivalent_settings_win(study):
    root, save = study
    best = CONFIG["recognition"]["candidates"][-1]
    settings_scores(save, best, {"greedy": 23.0, "greedy-reduced": 23.4, "beam5": 22.8})
    save("stream-400", {"mean_agreement_chrf": 78.9})
    name = CONFIG["translation"]["candidates"][1]
    save(f"translation-{name}-beam4", {"mean_chrf": 40.6})
    chosen = benchmark.choose(root)
    assert chosen["recognition_setting"] == "greedy"
    assert chosen["min_silence_ms"] == 600
    assert (chosen["translation"], chosen["translation_beam"]) == (name, 4)


def test_partial_text_gets_the_shortest_window_that_works(study):
    root, save = study
    best = CONFIG["recognition"]["candidates"][-1]
    settings_scores(save, best, {"greedy": 23.0, "greedy-reduced": 30, "beam5": 30})
    assert benchmark.choose(root)["partial_window"] == "short"
    save(f"recognition-{best}-greedy", heard(23.0, partial=170.0))
    save(f"partial-{best}-full", heard(0, partial=28.0))
    assert benchmark.choose(root)["partial_window"] == "medium"
    save(f"partial-{best}-full", heard(0, partial=27.9))
    assert benchmark.choose(root)["partial_window"] == "full"

    (root / benchmark.RESULTS / f"dev/partial-{best}-full.json").unlink()
    assert "partial_window" not in benchmark.choose(root, partly=True)
    with pytest.raises(SystemExit, match="every window"):
        benchmark.choose(root)


def test_test_data_stay_closed_without_a_valid_lock(study):
    root, save = study
    with pytest.raises(SystemExit, match="closed"):
        benchmark.test(root, "translation")
    best = CONFIG["recognition"]["candidates"][-1]
    settings_scores(save, best, {"greedy": 23.0, "greedy-reduced": 23.4, "beam5": 22.8})
    benchmark.select(root)
    with pytest.raises(SystemExit, match="already locked"):
        benchmark.select(root)
    path = root / benchmark.CONFIG
    path.write_text(
        path.read_text("utf-8").replace('"seed": 1729', '"seed": 1'), "utf-8"
    )
    with pytest.raises(SystemExit, match="changed after the lock"):
        benchmark.test(root, "translation")


# Streams ---------------------------------------------------------------------


def test_text_is_assigned_to_the_recording_it_overlaps():
    events = [
        {
            "type": "final",
            "segment": 0,
            "start": 0,
            "end": 90,
            "text": "a",
            "language": "en",
        },
        {
            "type": "final",
            "segment": 1,
            "start": 95,
            "end": 180,
            "text": "b",
            "language": "ro",
        },
        {
            "type": "final",
            "segment": 2,
            "start": 310,
            "end": 390,
            "text": "c",
            "language": "en",
        },
        {"type": "translation", "segment": 0, "target": "ckb", "text": "x"},
        {"type": "translation", "segment": 1, "target": "ckb", "text": "y"},
        {"type": "translation", "segment": 2, "target": "kmr", "text": None},
    ]
    first, empty, last = benchmark.assign(events, [(10, 200), (210, 290), (300, 400)])
    assert (first["text"], first["ckb"], first["segments"]) == ("a b", "x y", 2)
    assert (empty["text"], empty["segments"]) == ("", 0)
    assert (last["text"], last["kmr"]) == ("c", "")


def test_artificial_sounds_are_reproducible_and_not_clipped():
    first, second = benchmark.noises(2, 1), benchmark.noises(2, 1)
    assert first.keys() == second.keys() and len(first) == 6
    for name, sound in first.items():
        assert len(sound) == 2 * SAMPLE_RATE and np.abs(sound).max() < 1.0, name
        assert np.array_equal(sound, second[name])


def test_predictions_continue_after_an_interruption(tmp_path):
    calls = []

    def work(item):
        calls.append(item["id"])
        if item["id"] == "b" and calls.count("b") == 1:
            raise RuntimeError
        return {"value": item["id"] * 2}

    items = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    path = tmp_path / "runs" / "x.jsonl"
    with pytest.raises(RuntimeError):
        benchmark.predict(path, items, work)
    found = benchmark.predict(path, items, work)
    assert [f["value"] for f in found] == ["aa", "bb", "cc"]
    assert calls == ["a", "b", "b", "c"]


# Registry --------------------------------------------------------------------


def test_every_checkpoint_states_license_source_and_hashes():
    lock = checkpoints.load_lock(ROOT)
    for name, spec in (lock["checkpoints"] | lock["derived"]).items():
        assert spec["license"] and spec["license_url"].startswith("https://"), name
        assert isinstance(spec["commercial_use"], bool)
        assert spec["files"] and all(
            len(f["sha256"]) == 64 for f in spec["files"].values()
        )
    for name, spec in lock["checkpoints"].items():
        assert all(spec["revision"] in f["url"] for f in spec["files"].values()), name
    for spec in lock["derived"].values():
        # A converted model keeps the restrictions of its original.
        original = lock["checkpoints"][spec["derived_from"]]
        assert (spec["license"], spec["commercial_use"]) == (
            original["license"],
            original["commercial_use"],
        )
    assert not lock["checkpoints"]["nllb-200-distilled-600M"]["commercial_use"]


def test_damaged_and_missing_files_are_reported(tmp_path):
    import hashlib

    content = b"weights"
    spec = {
        "files": {"m.bin": {"sha256": hashlib.sha256(content).hexdigest(), "bytes": 7}}
    }
    lock = {"checkpoints": {"m": spec}, "derived": {}}
    with pytest.raises(checkpoints.CheckpointError, match="not installed"):
        checkpoints.verify("m", tmp_path, lock)
    folder = checkpoints.directory("m", tmp_path)
    folder.mkdir(parents=True)
    (folder / "m.bin").write_bytes(b"weighTs")
    assert not checkpoints.missing("m", tmp_path, lock)
    with pytest.raises(checkpoints.CheckpointError, match="differs"):
        checkpoints.verify("m", tmp_path, lock)
    (folder / "m.bin").write_bytes(content)
    assert checkpoints.verify("m", tmp_path, lock) == folder
    with pytest.raises(checkpoints.CheckpointError, match="not a registered"):
        checkpoints.verify("other", tmp_path, lock)


def test_numbers_are_compared_without_their_spelling():
    from kurdish_nlp.speech.posthoc import digits

    assert digits("In 2009, 1,200 people") == digits("لە ساڵی ٢٠٠٩ دا ١٢٠٠ کەس")
    assert digits("3 or 4") != digits("3 an 5")
    assert digits("nine") == []
