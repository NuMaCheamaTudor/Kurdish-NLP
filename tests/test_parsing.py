"""Sorani parser: exact trees, scoring, and one small run from labels to results."""

import itertools
import json
import random

import numpy as np
import pytest

from kurdish_nlp.parsing import data, evaluation, experiment, results
from kurdish_nlp.parsing.tree import decode


def is_tree(heads):
    """One word under the root and no cycle."""
    if heads.count(0) != 1:
        return False
    for node in range(1, len(heads) + 1):
        seen = set()
        while node:
            if node in seen:
                return False
            seen.add(node)
            node = heads[node - 1]
    return True


def value(scores, heads):
    return sum(scores[i, h] for i, h in enumerate(heads))


@pytest.mark.parametrize("size", [1, 2, 3, 4, 5])
def test_decoder_finds_the_best_of_all_trees(size):
    rng = np.random.default_rng(size)
    trees = [
        t for t in itertools.product(range(size + 1), repeat=size) if is_tree(list(t))
    ]
    assert len(trees) == size ** (size - 1)  # Cayley, with a free choice of root.
    for _ in range(60):
        scores = np.log(rng.dirichlet(np.ones(size + 1) / 2, size) + 1e-9)
        scores[np.arange(size), np.arange(1, size + 1)] = -1e9
        found = decode(scores)
        assert is_tree(found)
        assert value(scores, found) == pytest.approx(
            max(value(scores, t) for t in trees)
        )


def test_decoder_handles_long_sentences_with_many_cycles_and_roots():
    rng = np.random.default_rng(0)
    for strength in (0, 20):  # The second one wants every word under the root.
        scores = rng.normal(size=(110, 111)) * 5
        scores[:, 0] += strength
        found = decode(scores)
        assert is_tree(found) and all(h != i for i, h in enumerate(found, 1))


def record(number, size):
    """Words name their own analysis, so that a small model can learn them."""
    kinds = [random.Random(f"{number}:{i}").randrange(3) for i in range(size)]
    return {
        "id": f"s{number}",
        "tokens": ["abc"[k] for k in kinds],
        "labels": [("NOUN", "VERB", "PUNCT")[k] for k in kinds],
        "features": [("Number=Sing", "Tense=Past", "_")[k] for k in kinds],
        "heads": list(range(size)),
        "relations": [
            "root" if i == 0 else ("nmod:poss", "conj", "punct")[k]
            for i, k in enumerate(kinds)
        ],
    }


def test_metrics_by_hand():
    gold = {
        "id": "a",
        "tokens": ["a", "b", "."],
        "labels": ["NOUN", "VERB", "PUNCT"],
        "features": ["Number=Sing", "_", "_"],
        "heads": [2, 0, 2],
        "relations": ["nmod:poss", "root", "punct"],
    }
    guess = {
        "id": "a",
        "upos": ["NOUN", "NOUN", "PUNCT"],
        "features": ["Number=Plur", "_", "_"],
        "heads": [2, 0, 1],
        "relations": ["nmod", "root", "punct"],
    }
    found = evaluation.scores(evaluation.counts([gold], [guess]))
    assert found == {
        "upos": 2 / 3,
        "ufeats": 2 / 3,
        "uas": 2 / 3,
        "las": 2 / 3,
        "las_subtypes": 1 / 3,
    }
    wrong = evaluation.errors([gold], [[guess]])
    assert wrong["complete_trees"] == 0
    assert wrong["uas_by_distance"]["1"] == {"words": 2, "uas": 0.5}
    assert wrong["share_of_upos_errors"] == {"VERB read as NOUN": 1}
    unseen = evaluation.on_words([gold], [[guess]], lambda w: w in "b.")
    assert unseen["upos"] == 0.5 and unseen["las"] == 0.5
    table = evaluation.counts([gold], [guess], punctuation=False)
    assert table.tolist() == [[1, 1, 2, 2, 1, 2]]
    with pytest.raises(ValueError):
        evaluation.counts([gold], [{**guess, "id": "b"}])


def test_baseline_uses_the_most_frequent_analysis_and_a_neighbour():
    training = [record(i, 6) for i in range(20)]
    baseline = evaluation.Baseline(training)
    assert baseline.fit_direction(training) == -1
    guess = baseline.predict({"id": "x", "tokens": ["b", "new", "c"]})
    assert guess["heads"] == [0, 1, 2] and guess["relations"][0] == "root"
    assert guess["upos"][0] == "VERB" and guess["upos"][1] == baseline.common


def test_conllu_has_ten_columns_per_word():
    text = results.conllu([record(1, 3)])
    lines = [x for x in text.splitlines() if x and not x.startswith("#")]
    assert len(lines) == 3 and all(len(x.split("\t")) == 10 for x in lines)


@pytest.fixture
def project(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from test_multitask import FakeTokenizer, tiny

    from kurdish_nlp.multitask import experiment as study
    from kurdish_nlp.multitask import model as shared
    from kurdish_nlp.multitask import training

    parts = {
        "train": [record(i, 2 + i % 6) for i in range(64)],
        "dev": [record(100 + i, 2 + i % 6) for i in range(8)],
        "test": [record(200 + i, 2 + i % 6) for i in range(8)],
    }

    def load(root, release, split):
        return parts[split]

    monkeypatch.setattr(data, "load", load)
    monkeypatch.setattr(results, "load", load)
    monkeypatch.setattr(study, "base_encoder", lambda root: root)
    monkeypatch.setattr(study, "tokenizer_for", lambda root: FakeTokenizer())
    monkeypatch.setattr(shared, "load_encoder", lambda path: tiny(["kmr-pos"]).encoder)
    monkeypatch.setattr(training.shutil, "disk_usage", lambda _: type("D", (), {"free": 1e12}))  # fmt: skip
    config = {
        "defaults": {
            "epochs": 12, "batch_size": 8, "encoder_lr": 1e-3, "head_lr": 5e-3,
            "warmup_fraction": 0.1, "weight_decay": 0.01, "clip": 1.0, "dropout": 0.0,
            "max_subwords": 30, "save_every": 10, "log_every": 20,
        },
        "arms": {
            "parser": {"sentences": None, "seeds": [1, 2]},
            "parser-2k": {"sentences": 16, "seeds": [1]},
        },
    }  # fmt: skip
    (tmp_path / "configs/parsing").mkdir(parents=True)
    (tmp_path / experiment.CONFIG).write_text(json.dumps(config))
    experiment.write_inventory(tmp_path)
    return tmp_path


def test_small_study_from_training_to_results(project):
    for arm, seed in (("parser", 1), ("parser", 2), ("parser-2k", 1)):
        experiment.run(project, arm, seed, device="cpu")
    with pytest.raises(FileExistsError):
        experiment.run(project, "parser", 1, device="cpu")
    with pytest.raises(FileNotFoundError):
        experiment.test(project, "parser-s1", device="cpu")  # Not locked yet.
    locked = experiment.lock(project)
    assert len(locked["runs"]) == 3
    for name in locked["runs"]:
        experiment.test(project, name, device="cpu")
        with pytest.raises(FileExistsError):
            experiment.test(project, name, device="cpu")
    found = results.collect(project)
    learned = found["systems"]["parser"]["all_words"]["mean"]
    assert learned["upos"] > 0.95 and learned["ufeats"] > 0.95  # It learns the words.
    assert learned["las"] <= learned["uas"]
    assert "| baseline | 1 |" in results.markdown(found)
    gap = found["parser_minus_baseline"]["las"]
    baseline = found["systems"]["baseline"]["all_words"]["mean"]["las"]
    assert gap["difference"] == pytest.approx(learned["las"] - baseline)
    assert gap["low"] <= gap["difference"] <= gap["high"]
    for guess in experiment.read_predictions(
        project / experiment.RUNS / "parser-s1/predictions-test.jsonl"
    ):
        assert is_tree(guess["heads"])
        roots = [r == "root" for r in guess["relations"]]
        assert roots == [h == 0 for h in guess["heads"]]
        assert all(0 <= c <= 1 for v in guess["confidence"].values() for c in v)


def test_an_interrupted_run_ends_with_the_same_weights(project):
    import torch

    from kurdish_nlp.multitask.experiment import tokenizer_for

    labels, tokenizer = experiment.inventory(project), tokenizer_for(project)
    records = data.rows(project, "train")
    config = json.loads((project / experiment.CONFIG).read_text())
    config = experiment.resolve(config, "parser", 1)
    items = data.encode(tokenizer, records, 30, labels)

    def weights(folder, stops):
        for stop in stops:
            model = experiment.build(project, config, labels)
            (project / folder).mkdir(exist_ok=True)
            experiment.train(
                model, tokenizer, items, config, project / folder,
                device=torch.device("cpu"), identity={"a": 1}, stop=stop,
            )  # fmt: skip
        return model.state_dict()

    whole, resumed = weights("one", [None]), weights("two", [33, None])
    assert all(torch.equal(whole[k], resumed[k]) for k in whole)


def test_padding_does_not_change_the_analysis(project):
    from kurdish_nlp.multitask.experiment import tokenizer_for

    config = json.loads((project / experiment.CONFIG).read_text())
    labels = experiment.inventory(project)
    model = experiment.build(project, experiment.resolve(config, "parser", 1), labels)
    records = [record(1, 3), record(2, 20)]
    arguments = {"device": "cpu"}
    together = experiment.predict(
        model, tokenizer_for(project), records, labels, **arguments
    )
    for alone, expected in zip(records, together):
        found = experiment.predict(
            model, tokenizer_for(project), [alone], labels, **arguments
        )
        assert found[0]["heads"] == expected["heads"]
        assert found[0]["upos"] == expected["upos"]


def test_a_sentence_that_is_too_long_is_left_out_of_training_only(project):
    from kurdish_nlp.multitask.experiment import tokenizer_for

    tokenizer, records = tokenizer_for(project), [record(1, 3), record(2, 60)]
    assert data.encode(tokenizer, records, 30)[1] is None
    assert len(data.encode(tokenizer, records, 512)[1]["starts"]) == 60


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("من هاتم. تۆ چوویت؟ باشە", ["من هاتم .", "تۆ چوویت ؟", "باشە"]),
        ("د. ئازاد هات.", ["د . ئازاد هات ."]),
        ('وتی "هاتم." پاشان ڕۆیشت.', ['وتی " هاتم . "', "پاشان ڕۆیشت ."]),
        ("یەک\nدوو", ["یەک", "دوو"]),
        ("...", ["..."]),
        ("  ", []),
    ],
)
def test_raw_text_is_split_into_sentences(text, expected):
    from kurdish_nlp.parsing.inference import sentences

    found = [" ".join(text[a:b] for a, b in words) for words in sentences(text)]
    assert found == expected


def test_a_tested_run_becomes_a_bundle_that_parses_raw_text(project, monkeypatch):
    from test_multitask import FakeTokenizer, tiny

    from kurdish_nlp.multitask.inference import BundleError
    from kurdish_nlp.parsing import inference

    monkeypatch.setattr(inference, "load", results.load)
    config = tiny(["kmr-pos"]).encoder.config.to_dict()
    (project / "config.json").write_text(json.dumps(config))
    for name in inference.TOKENIZER_FILES:
        (project / name).write_text("{}")
    destination = project / "models/parsing/sorani-parser-v1"
    for arm, seed in (("parser", 1), ("parser", 2), ("parser-2k", 1)):
        experiment.run(project, arm, seed, device="cpu")
    experiment.lock(project)
    with pytest.raises(ValueError, match="tested"):
        inference.export(project, "parser", 1, destination)
    experiment.test(project, "parser-s1", device="cpu")
    manifest = inference.export(project, "parser", 1, destination)
    inference.register(project, manifest)
    assert set(manifest["test"]) == {"upos", "ufeats", "uas", "las"}

    import transformers

    monkeypatch.setattr(
        transformers.XLMRobertaTokenizerFast,
        "from_pretrained",
        lambda *_, **__: FakeTokenizer(),
    )
    pinned = inference.pinned_digest(project, "sorani-parser-v1")
    parser = inference.SoraniParser.load(destination, pinned=pinned)
    text = "a b\nb a c"
    found = parser.parse(text)
    assert [text[s["start"] : s["end"]] for s in found["sentences"]] == ["a b", "b a c"]
    assert [t["text"] for t in found["tokens"]] == list("abbac")
    for index, token in enumerate(found["tokens"]):
        assert (token["dep"] == "root") == (token["head"] == index)
        assert (token["head"] < 2) == (index < 2)  # Trees stay inside a sentence.
    assert found["tokens"][1]["morph"] == {"Tense": "Past"}
    assert parser.parse("")["tokens"] == []
    with pytest.raises(BundleError):
        inference.SoraniParser.load(destination, pinned="0" * 64)


def test_the_audit_compares_every_metric(monkeypatch, tmp_path):
    from kurdish_nlp.parsing import audit

    gold = [record(i, 5) for i in range(6)]
    guesses = [
        {
            "id": g["id"],
            "upos": g["labels"],
            "features": ["_"] * 5,
            "heads": g["heads"],
            "relations": [r.partition(":")[0] for r in g["relations"]],
        }
        for g in gold
    ]
    ours = evaluation.scores(evaluation.counts(gold, guesses))
    assert ours["las"] == 1 and ours["las_subtypes"] < 1 and ours["ufeats"] < 1
    perfect = {"UPOS": 1.0, "UAS": 1.0, "LAS": 1.0}
    monkeypatch.setattr(audit, "official", lambda *_: perfect)
    assert audit.compare(tmp_path, gold, guesses, ours) == []
    for name in evaluation.COLUMNS:
        wrong = {**ours, name: ours[name] - 0.001}
        assert len(audit.compare(tmp_path, gold, guesses, wrong)) == 1
    monkeypatch.undo()
    (tmp_path / "other.py").write_text("print()")
    with pytest.raises(ValueError, match="reviewed"):
        audit.official(tmp_path / "other.py", "", "")
