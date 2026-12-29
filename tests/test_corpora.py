"""Synthetic fixtures only: no network, no real corpus text."""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import pytest

from kurdish_nlp.corpora import acquire, releases
from kurdish_nlp.corpora.readers import (
    read_agackner,
    read_conll_ner,
    read_morad_gold,
    read_sorani_pos,
)

ROOT = Path(__file__).resolve().parents[1]


def record(name, text, labels=None):
    tokens = text.split()
    return releases.finalize(
        {"id": name, "tokens": tokens, "labels": labels or ["X"] * len(tokens)}, "s"
    )


def workbook(path, rows):
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    strings, body = [], []
    for number, row in enumerate(rows, 1):
        cells = ""
        for column, value in zip("ABC", row):
            if value is not None:
                cells += f'<c r="{column}{number}" t="s"><v>{len(strings)}</v></c>'
                strings.append(value)
        body.append(f'<row r="{number}">{cells}</row>')
    with zipfile.ZipFile(path, "w") as archive:
        items = "".join(f"<si><t>{s}</t></si>" for s in strings)
        archive.writestr("xl/sharedStrings.xml", f"<sst {ns}>{items}</sst>")
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            f"<worksheet {ns}><sheetData>{''.join(body)}</sheetData></worksheet>",
        )


def test_sorani_reader_masks_bad_labels_and_splits_repeated_passages(tmp_path):
    path = tmp_path / "pos.xlsx"
    passage = [("ab", "ناو ", "ab cd"), ("cd", "#N/A", "ab cd")]
    workbook(
        path, [("Token", "POS", "Sentence"), *passage, *passage, ("e", "کار", "e")]
    )
    records, audit = read_sorani_pos(path)
    assert [r["tokens"] for r in records] == [["ab", "cd"], ["ab", "cd"], ["e"]]
    assert records[0]["labels"] == ["NOUN", None]  # padding stripped, junk masked
    assert audit["masked_labels"] == {"#N/A": 2}
    assert audit["restarted_passages"] == 1


def test_conll_reader_rejects_malformed_rows(tmp_path):
    path = tmp_path / "x.txt"
    path.write_text("A O O B-PER\n. O O O\n\nB O O O\n", "utf-8")
    assert [r["labels"] for r in read_conll_ner(path, "p")] == [["B-PER", "O"], ["O"]]
    path.write_text("A O O B-CITY\n", "utf-8")
    with pytest.raises(ValueError, match="unknown tag"):
        read_conll_ner(path, "p")
    path.write_text("A B-PER\n", "utf-8")
    with pytest.raises(ValueError, match="four columns"):
        read_conll_ner(path, "p")


def test_agackner_reader_repairs_only_orphan_inside_tags(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("a B-PER\nb I-PER \nc I-LOC\n. O\n\nd I-ORG\n. O\n", "utf-8")
    records, audit = read_agackner(path)
    assert [r["labels"] for r in records] == [
        ["B-PER", "I-PER", "B-LOC", "O"],
        ["B-ORG", "O"],
    ]
    assert audit == {"orphan_inside_tags_read_as_begin": 2}
    path.write_text("a B-NOPE\n", "utf-8")
    with pytest.raises(ValueError, match="malformed"):
        read_agackner(path)


def test_morad_reader_keeps_raw_text(tmp_path):
    path = tmp_path / "gold.tsv"
    path.write_text(
        "ab c.\n\t\nab\tNOUN\t\nc\tVERB\t\n.\tPUNCT  \t\n\t\nx\n\t\nx\tADJ\n"
    )
    first, second = read_morad_gold(path)
    assert (first["text"], first["labels"]) == ("ab c.", ["NOUN", "VERB", "PUNCT"])
    assert second["tokens"] == ["x"]


def test_isolate_never_touches_test_and_quarantines_overlap():
    words = "a b c d e f g h"
    splits = {
        "train": [record("t1", words + " z"), record("t2", "one two three four five")],
        "dev": [record("d1", "short"), record("d2", "q r s t u v")],
        "test": [record("e1", words), record("e2", "SHORT")],
    }
    clean, quarantine = releases.isolate(splits)
    assert [r["id"] for r in clean["test"]] == ["e1", "e2"]
    assert [r["id"] for r in clean["dev"]] == ["d2"]  # case-insensitive exact match
    assert [r["id"] for r in clean["train"]] == ["t2"]
    assert {r["id"]: r["overlaps"] for r in quarantine} == {"d1": "e2", "t1": "e1"}


def test_collapse_masks_only_disagreeing_labels():
    records = [record("a", "x y", ["N", "V"]), record("b", "x y", ["N", "N"])]
    merged, audit = releases.collapse_exact(records)
    assert len(merged) == 1
    assert merged[0]["labels"] == ["N", None]
    assert audit["duplicate_token_labels_disagreeing"] == 1


def test_groups_stay_whole_and_assignment_ignores_input_order():
    texts = [f"w{i} x{i} y{i} z{i} a{i} b{i} c{i} d{i} e{i}" for i in range(40)]
    records = [record(f"r{i:02d}", t) for i, t in enumerate(texts)]
    records += [record(f"s{i:02d}", t + " end") for i, t in enumerate(texts)]
    first = releases.assign_groups([dict(r) for r in records])
    second = releases.assign_groups([dict(r) for r in reversed(records)])
    where = {r["id"]: s for s, rs in first.items() for r in rs}
    assert all(where[f"r{i:02d}"] == where[f"s{i:02d}"] for i in range(40))
    assert where == {r["id"]: s for s, rs in second.items() for r in rs}
    assert all(first.values())


def fake_lock(payload, digest=None):
    return {
        "sources": {
            "s": {
                "directory": "data/x",
                "files": {
                    "f.txt": {
                        "url": "https://example.invalid/f.txt",
                        "sha256": digest or hashlib.sha256(payload).hexdigest(),
                    }
                },
            }
        }
    }


def test_fetch_authenticates_and_never_overwrites(tmp_path):
    def opener(url, timeout):
        return io.BytesIO(b"payload")

    with pytest.raises(ValueError, match="pinned SHA-256"):
        acquire.fetch(tmp_path, "s", fake_lock(b"", "0" * 64), opener)
    assert not (tmp_path / "data/x/f.txt").exists()
    lock = fake_lock(b"payload")
    assert acquire.fetch(tmp_path, "s", lock, opener)["downloaded"] == ["f.txt"]
    assert acquire.fetch(tmp_path, "s", lock, opener)["already_present"] == ["f.txt"]
    (tmp_path / "data/x/f.txt").write_text("edited")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        acquire.fetch(tmp_path, "s", lock, opener)
    with pytest.raises(ValueError, match="mismatch"):
        acquire.verify_source(tmp_path, "s", lock)


def test_tracked_lock_pins_revisions_and_donor_train_only():
    lock = json.loads((ROOT / "configs/corpora/sources.lock.json").read_text("utf-8"))
    for source in lock["sources"].values():
        assert source["license"].startswith("CC-BY")
        for spec in source["files"].values():
            # A manual source names a page with a version, not a pinned file.
            manual = source.get("access") == "manual"
            # An archive without a version in its address is pinned by its hash alone.
            by_hash = source.get("pinned_by") == "sha256" and len(spec["sha256"]) == 64
            assert manual or by_hash or source["revision"] in spec["url"]
    by_hash = {n for n, s in lock["sources"].items() if "pinned_by" in s}
    assert by_hash == {"flores-200"}
    for donor in ("ud-fa-seraji", "ud-tr-boun"):
        names = " ".join(lock["sources"][donor]["files"])
        assert "test" not in names and "dev" not in names


@pytest.mark.parametrize("name", releases.BUILDERS)
def test_real_release_integrity_when_present(name):
    if not releases.release_dir(ROOT, name).exists():
        pytest.skip("Release not built locally")
    manifest = releases.verify(ROOT, name)
    parts = {s: releases.load(ROOT, name, s) for s in releases.SPLITS}
    texts = {s: {r["text_sha256"] for r in rs} for s, rs in parts.items()}
    assert not texts["train"] & (texts["dev"] | texts["test"])
    assert not texts["dev"] & texts["test"]
    if name == "kurmanji-pos-v2.1":
        assert manifest["splits"]["test"]["by_source"]["ud-kmr-kurmanji"] == 734
        assert not any("ud-kmr-test" in r["id"] for r in parts["train"] + parts["dev"])
    if name == "kurmanji-ner-v1.0":
        assert len(parts["test"]) == 792
    if name == "sorani-ner-external-v1.0":
        assert not parts["train"] and not parts["dev"]


def test_build_is_deterministic_and_immutable(tmp_path):
    name = "sorani-pos-v1.0"
    if not releases.release_dir(ROOT, name).exists():
        pytest.skip("Sources not available locally")
    rebuilt = releases.build(ROOT, name, tmp_path / "copy")
    assert rebuilt["content_sha256"] == releases.verify(ROOT, name)["content_sha256"]
    with pytest.raises(FileExistsError):
        releases.build(ROOT, name, tmp_path / "copy")
    with (tmp_path / "copy/dev.jsonl").open("a") as stream:
        stream.write("{}\n")
    with pytest.raises(ValueError, match="files changed"):
        releases.verify(ROOT, name, tmp_path / "copy")
