"""POS source preparation uses synthetic records; real data tests never run inference."""

import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from kurdish_nlp.pos import conllu, dataset

REPO = Path(__file__).resolve().parents[1]


def sentence(sid, form, document=None):
    return (
        (f"# newdoc id = {document}\n" if document else "")
        + f"# sent_id = {sid}\n# text = {form}.\n"
        + f"1\t{form}\t{form.casefold()}\tNOUN\tn\tNumber=Sing\t0\troot\t_\tSpaceAfter=No\n"
        + "2\t.\t.\tPUNCT\tsent\t_\t1\tpunct\t_\t_\n\n"
    )


@pytest.fixture
def source_world(tmp_path):
    root = tmp_path / "world"
    root.mkdir()
    sources = {
        "train": sentence("train:a:1", "Kitêb", "doc-a")
        + sentence("train:a:2", "Dar")
        + sentence("train:b:1", "Mirov", "doc-b")
        + sentence("train:b:2", "Av"),
        "test": sentence("test:c:1", "Zarok", "doc-c"),
    }
    lock = {
        "dataset_id": "synthetic-pos",
        "release": "synthetic",
        "license": "CC0-test-only",
        "archive": {"path": "source.tar.gz", "prefix": "synthetic"},
        "files": {},
        "archive_metadata": {},
    }
    with tarfile.open(root / "source.tar.gz", "w:gz") as stream:
        for split, text in sources.items():
            name = f"kmr-{split}.conllu"
            (root / name).write_text(text)
            payload = text.encode()
            lock["files"][split] = {
                "path": name,
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
            member = tarfile.TarInfo("synthetic/" + name)
            member.size = len(payload)
            stream.addfile(member, io.BytesIO(payload))
    lock["archive"]["sha256"] = dataset.sha256(root / "source.tar.gz")
    policy = json.loads((REPO / "configs/pos/policy-v2.json").read_text())
    return root, lock, policy


def test_lossless_records_retain_mwt_empty_nodes_features_and_surface_text():
    text = (
        "# newdoc id = source-a\n# sent_id = example:1\n# text = Jê re.\n"
        "1-2\tJê\t_\t_\t_\t_\t_\t_\t_\t_\n"
        "1\tJi\tji\tADP\tpr\tAdpType=Prep\t3\tcase\t_\t_\n"
        "2\twî\tew\tPRON\tprn\tCase=Acc\t3\tnmod\t_\t_\n"
        "2.1\tew\tew\tPRON\tprn\tCase=Nom\t_\t_\t3:nsubj\t_\n"
        "3\tre\tre\tNOUN\tn\tNumber=Sing\t0\troot\t_\tSpaceAfter=No\n"
        "4\t.\t.\tPUNCT\tsent\t_\t3\tpunct\t_\t_\n\n"
    )
    records, issues = conllu.parse(text)
    assert not issues
    record = records[0]
    assert record["text"] == "Jê re."
    assert record["rows"] == [
        line.split("\t")
        for line in text.splitlines()
        if line and not line.startswith("#")
    ]
    assert record["group"] == "document:source-a"
    stats = conllu.statistics(records)
    assert stats["syntactic_words"] == 4 and stats["surface_tokens"] == 3
    assert stats["multiword_tokens"] == 1 and stats["empty_nodes"] == 1
    assert stats["feature_value_counts"]["Case=Acc"] == 1


@pytest.mark.parametrize(
    "before,after",
    [
        ("NOUN\tn", "IZAFE\tn"),
        ("\t0\troot", "\t99\troot"),
        ("Number=Sing", "Number=Sing|Number=Plur"),
        ("Number=Sing", "Number=Sing,Sing"),
        ("\t1\tpunct", "\t2\tpunct"),
        ("1\tKitêb", "3\tKitêb"),
        ("\t0\troot", "\t0\tnsubj"),
        ("\t_\tSpaceAfter=No", "\t999:nsubj\tSpaceAfter=No"),
    ],
)
def test_invalid_records_are_reported_not_silently_accepted(before, after):
    _, issues = conllu.parse(sentence("id", "Kitêb").replace(before, after))
    assert any(issue["errors"] for issue in issues)


def test_bad_column_count_and_dependency_cycle():
    text = sentence("id", "Kitêb").replace("\tSpaceAfter=No", "")
    assert conllu.parse(text)[1][0]["errors"]
    cycle = (
        "# sent_id = cycle\n# text = a b c\n"
        "1\ta\ta\tNOUN\tn\t_\t0\troot\t_\t_\n"
        "2\tb\tb\tNOUN\tn\t_\t3\tdep\t_\t_\n"
        "3\tc\tc\tNOUN\tn\t_\t2\tdep\t_\t_\n\n"
    )
    assert (
        "cyclic or disconnected basic dependency tree"
        in conllu.parse(cycle)[1][0]["errors"]
    )


def test_document_groups_and_deterministic_train_only_split(source_world):
    root, lock, policy = source_world
    _, official, _ = dataset.audit(root, lock)
    train, dev = dataset.split_training(official["train"], policy)
    assert train and dev
    assert not {r["group"] for r in train} & {r["group"] for r in dev}
    assert (
        train + dev
        == dataset.split_training(official["train"], policy)[0]
        + dataset.split_training(official["train"], policy)[1]
    )
    assert len(train) + len(dev) == 4
    assert not {r["sent_id"] for r in train + dev} & {
        r["sent_id"] for r in official["test"]
    }


def test_snapshot_is_deterministic_immutable_and_preserves_original_bytes(
    source_world, tmp_path
):
    root, lock, policy = source_world
    before = dataset.tree_hashes(root)
    first, second = tmp_path / "v1", tmp_path / "v1-replay"
    one = dataset.prepare(root, lock, policy, first)
    two = dataset.prepare(root, lock, policy, second)
    assert one == two
    assert dataset.tree_hashes(first) == dataset.tree_hashes(second)
    assert dataset.verify(first) == one
    assert dataset.tree_hashes(root) == before
    assert (first / "sources/official-test.conllu").read_bytes() == (
        root / "kmr-test.conllu"
    ).read_bytes()
    with pytest.raises(FileExistsError, match="immutable"):
        dataset.prepare(root, lock, policy, first)
    with pytest.raises(ValueError, match="audit-only"):
        dataset.load_partition(first, "test")
    (first / "train.jsonl").write_text("corrupt")
    with pytest.raises(ValueError, match="snapshot files changed"):
        dataset.verify(first)


def test_changed_source_rejected_before_publication(source_world, tmp_path):
    root, lock, policy = source_world
    (root / "kmr-train.conllu").write_text("bad")
    destination = tmp_path / "snapshot"
    with pytest.raises(ValueError, match="SHA-256"):
        dataset.prepare(root, lock, policy, destination)
    assert not destination.exists()


def test_duplicate_detection_is_casefolded_and_preserves_source_records():
    train = conllu.parse(sentence("a", "Kitêb"))[0]
    test = conllu.parse(sentence("b", "KITÊB"))[0]
    result = dataset.duplicate_audit({"train": train, "test": test})
    assert result["cross_partition"]
    assert train[0]["rows"][0][1] == "Kitêb" and test[0]["rows"][0][1] == "KITÊB"


@pytest.mark.skipif(
    not (REPO / "data/langid/raw/ud/v2.18/kmr_kurmanji-r2.18.tar.gz").is_file(),
    reason="Local UD release archive absent",
)
def test_actual_pinned_ud_counts_and_historical_claim_are_not_reclassified():
    lock = json.loads((REPO / "configs/pos/source-v2.lock.json").read_text())
    report, partitions, _ = dataset.audit(REPO, lock)
    assert report == json.loads(
        (REPO / "docs/kurmanji-pos-v2-data-audit.json").read_text()
    )
    assert report["partitions"]["train"]["sentences"] == 20
    assert report["partitions"]["train"]["syntactic_words"] == 242
    assert report["partitions"]["test"]["sentences"] == 734
    assert report["partitions"]["test"]["syntactic_words"] == 10017
    assert report["partitions"]["test"]["multiword_tokens"] == 71
    assert not report["validation"]["train"] and not report["validation"]["test"]
    assert report["partitions"]["train"]["missing_upos"] == ["INTJ", "X"]
    assert not report["duplicates"]["cross_partition"]
    policy = json.loads((REPO / "configs/pos/policy-v2.json").read_text())
    train, dev = dataset.split_training(partitions["train"], policy)
    assert len(train) == 20 and dev == []
    assert dataset.readiness(train, dev, policy)["decision"] == "NO-GO"
    history = report["history"]
    assert history["official_test_reused_for_training"] is True
    assert history["recorded_93_55_percent"] is True
    assert history["historical_recipe_only"]["dev"]["sentences"] == 73
    assert history["historical_recipe_only"]["dev"]["syntactic_words"] == 953
    assert (
        history["claim_reproduced"] is False
        and history["model_inference_performed"] is False
    )
    assert not report["test_predictions_made"]
