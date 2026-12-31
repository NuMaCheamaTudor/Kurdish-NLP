"""Raw-text segmentation, bundle integrity and tagging with a tiny random model."""

import json
from itertools import pairwise
from pathlib import Path

import pytest

from kurdish_nlp.multitask.tokenizer import segment


def words(text):
    return [text[a:b] for a, b in segment(text)]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("سڵاو 👋 لە هەولێر، ٣٫٥!", ["سڵاو", "👋", "لە", "هەولێر", "،", "٣٫٥", "!"]),
        ("Li Kurdistan'ê 10.5% (baş)...", ["Li", "Kurdistan'ê", "10.5", "%", "(", "baş", ")", "..."]),
        ("نه\u200cخێر \u200f، \u200c", ["نه\u200cخێر", "،"]),
        ("e\u0302 b", ["e\u0302", "b"]),
        (" \n\t", []),
    ],
)  # fmt: skip
def test_segmentation_keeps_marks_and_joiners_inside_words(text, expected):
    assert words(text) == expected


def test_offsets_are_ordered_and_never_overlap():
    text = "A-b c--d 1,2,3. 'x' 2016:"
    found = segment(text)
    assert all(a < b for a, b in found)
    assert all(left[1] <= right[0] for left, right in pairwise(found))
    assert "".join(words(text)) == text.replace(" ", "")


torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from safetensors.torch import save_file
from test_multitask import CPU, FakeTokenizer, tiny

from kurdish_nlp.multitask import experiment, inference
from kurdish_nlp.multitask.tasks import HEADS
from kurdish_nlp.ner.dataset import sha256


@pytest.fixture
def tagger():
    tasks = ["kmr-ner", "ckb-pos", "lid"]
    manifest = {
        "tasks": {t: list(HEADS[h]) for t, h in zip(tasks, ("ner_kmr", "pos_ckb", "lid"))},
        "max_subwords": 20,
    }  # fmt: skip
    return inference.Tagger(tiny(tasks), FakeTokenizer(), manifest, CPU)


def test_tagger_reports_exact_offsets_for_every_word(tagger):
    text = "Ez 👋 diçim\u200c Hewlêrê, " * 9  # Longer than one encoder window.
    found = tagger.tokens(text, "ckb-pos")
    assert [w["text"] for w in found] == words(text)
    assert all(text[w["start"] : w["end"]] == w["text"] for w in found)
    assert all(0 < w["confidence"] <= 1 for w in found)
    assert tagger.tokens("  ", "ckb-pos") == []
    with pytest.raises(inference.BundleError, match="no 'kmr-pos' head"):
        tagger.tokens(text, "kmr-pos")


def test_entities_join_words_and_keep_the_lowest_confidence(tagger, monkeypatch):
    labels = ["B-PER", "I-PER", "O", "B-LOC"]
    output = {"labels": labels, "confidence": [0.9, 0.6, 1.0, 0.8]}
    monkeypatch.setattr(tagger, "_predict", lambda tokens, task: output)
    assert tagger.entities("Leyla  Zana çû Amedê", "kmr-ner") == [
        {"text": "Leyla  Zana", "label": "PER", "start": 0, "end": 11, "confidence": 0.6},
        {"text": "Amedê", "label": "LOC", "start": 15, "end": 20, "confidence": 0.8},
    ]  # fmt: skip


def write_tokenizer(directory):
    """A small, real tokenizer in the file layout of XLM-RoBERTa."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    special = [("<s>", 0.0), ("<pad>", 0.0), ("</s>", 0.0), ("<unk>", 0.0)]
    letters = [(c, -2.0) for c in "▁abcdefghijklmnopqrstuvwxyzêîûçşLAZ"]
    tokenizer = Tokenizer(models.Unigram([*special, *letters], unk_id=3))
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
    tokenizer.decoder = decoders.Metaspace()
    tokenizer.save(str(directory / "tokenizer.json"))


def test_punctuation_is_no_entity_where_training_had_none(tagger, monkeypatch):
    output = {"labels": ["B-LOC", "I-LOC", "B-LOC"], "confidence": [0.9, 0.2, 0.3]}
    monkeypatch.setattr(tagger, "_predict", lambda tokens, task: output)
    place = {"text": "Hewlêr", "label": "LOC", "start": 0, "end": 6, "confidence": 0.9}
    assert tagger.entities("Hewlêr ، .", "ckb-ner") == [place]
    assert len(tagger.entities("Hewlêr ، .", "kmr-ner")) == 2  # Trained with it.


@pytest.fixture
def project(tmp_path, monkeypatch):
    encoder = tmp_path / "encoder"
    encoder.mkdir()
    model = tiny(["kmr-ner"])
    (encoder / "config.json").write_text(json.dumps(model.encoder.config.to_dict()))
    for name in inference.TOKENIZER_FILES:
        (encoder / name).write_text("{}")
    write_tokenizer(encoder)
    monkeypatch.setattr(experiment, "base_encoder", lambda root: encoder)
    run = experiment.run_directory(tmp_path, "arm", 1)
    run.mkdir(parents=True)
    save_file(model.state_dict(), run / "model.safetensors")
    config = {"train": {"kmr-ner": {}}, "max_subwords": 20}
    (run / "run.json").write_text(json.dumps({"identity": {"config": config}}))
    score = {"headline": 0.5, "headline_metric": "micro entity F1", "records": 3}
    (run / "test.json").write_text(json.dumps({"kmr-ner": score}))
    lock = tmp_path / experiment.LOCK
    lock.parent.mkdir(parents=True)
    entry = {"model_sha256": sha256(run / "model.safetensors")}
    lock.write_text(json.dumps({"runs": {"arm-s1": entry}}))
    return tmp_path, model


def test_bundle_round_trip_detects_any_change(project):
    root, model = project
    bundle = root / "models/demo-v1"
    manifest = inference.export(root, "arm", 1, bundle)
    digest = inference.manifest_digest(manifest)
    assert inference.inspect(bundle, verify_files=True, pinned=digest) == manifest
    with pytest.raises(FileExistsError):
        inference.export(root, "arm", 1, bundle)
    with pytest.raises(inference.BundleError, match="released version"):
        inference.inspect(bundle, pinned="0" * 64)

    # Nothing is replaced here: the bundle has to load on its own.
    restored = inference.Tagger.load(bundle, pinned=digest)
    found = restored.tokens("Leyla çû Amedê.", "kmr-ner")
    assert [w["text"] for w in found] == ["Leyla", "çû", "Amedê", "."]
    for name, value in model.state_dict().items():
        assert torch.equal(value, restored.model.state_dict()[name])

    with (bundle / "model.safetensors").open("ab") as stream:
        stream.write(b"x")
    (bundle / ".DS_Store").write_bytes(b"view settings of the Finder")
    inference.inspect(bundle)  # The cheap check does not hash weights.
    with pytest.raises(inference.BundleError, match="SHA-256"):
        inference.inspect(bundle, verify_files=True)
    (bundle / "extra.txt").write_text("x")
    with pytest.raises(inference.BundleError, match="unexpected"):
        inference.inspect(bundle)


def test_export_refuses_weights_outside_the_lock(project):
    root, _ = project
    with (experiment.run_directory(root, "arm", 1) / "model.safetensors").open(
        "ab"
    ) as f:
        f.write(b"x")
    with pytest.raises(inference.BundleError, match="selection lock"):
        inference.export(root, "arm", 1, root / "models/demo-v1")


def test_installed_bundle_repeats_the_evaluated_predictions():
    """The model that users get is the model that was evaluated."""
    root = Path(__file__).resolve().parents[1]
    bundle = root / "models/multitask/kurdish-joint-v1"
    recorded = experiment.run_directory(root, "joint", 1729)
    if not (bundle / "bundle.json").is_file() or not recorded.is_dir():
        pytest.skip("The released bundle or its training run is not on this machine.")
    pinned = inference.pinned_digest(root, bundle.name)
    tagger = inference.Tagger.load(bundle, pinned=pinned)
    path = recorded / "predictions-dev-kmr-pos.jsonl"
    expected = [json.loads(x)["labels"] for x in path.read_text("utf-8").splitlines()]
    rows = experiment.records(root, "kmr-pos", "dev")
    found = [tagger._predict(r["tokens"], "kmr-pos")["labels"] for r in rows]
    pairs = [(a, b) for x, y in zip(found, expected, strict=True) for a, b in zip(x, y)]
    # Another device and batch size may flip a rare close call.
    assert sum(a != b for a, b in pairs) <= len(pairs) * 0.005
