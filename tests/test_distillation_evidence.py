"""Trust in given labels, teacher choice and the independent gold sets."""

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from kurdish_nlp.distillation import gold, noise
from kurdish_nlp.distillation.teachers import fit_temperature, reliability, soften
from kurdish_nlp.multitask.tasks import HEADS

LABELS = HEADS["ner_ckb"]


def judged(tokens, labels, referee, nominal):
    rows = [{"tokens": tokens, "labels": labels}]
    return noise.trust(rows, LABELS, np.array(referee, float), np.array(nominal, float))


def test_trust_follows_the_two_registered_rules():
    none, place, person = [1, 0, 0, 0], [0.1, 0, 0.9, 0], [0.2, 0.8, 0, 0]
    result = judged(
        ["Kurdistan", "zêde", "Trump", "Hewlêr", "dînar", "FIFA"],
        ["B-PER", "B-PER", "B-PER", "B-COUNTRY", "B-CURRENCY", "O"],
        [place, none, none, place, place, person],
        [1, 0.05, 1, 1, 0, 1],
    )
    assert result[0] == pytest.approx(0.1)  # The referee sees a place.
    assert result[1] == pytest.approx(0.05)  # Not a noun.
    assert result[2] == 1  # The referee's silence is no evidence.
    assert result[3] == 1  # Country and place are one group.
    assert result[4] == 1  # Nothing is known about currencies.
    assert result[5] == pytest.approx(0.2)  # Unlabelled, but it looks like a name.


def test_trust_is_averaged_over_all_uses_of_a_word():
    person, place = [0, 1, 0, 0], [0, 0, 1, 0]
    result = judged(["Wan", "Wan"], ["B-PER", "B-LOC"], [person, place], [1, 1])
    assert result == pytest.approx([0.5, 0.5])


def test_trust_needs_aligned_evidence():
    with pytest.raises(ValueError, match="not aligned"):
        judged(["a", "b"], ["O", "O"], [[1, 0, 0, 0]], [1, 1])


def test_temperature_recovers_a_known_overconfidence():
    rng = np.random.default_rng(0)
    honest = np.log(rng.dirichlet(np.ones(5), 20000))
    labels = np.array([rng.choice(5, p=np.exp(x)) for x in honest[:6000]])
    overconfident = soften(honest[:6000], 0.5)
    assert fit_temperature(overconfident, labels) == pytest.approx(2, abs=0.15)
    before = reliability(overconfident, labels)
    after = reliability(soften(overconfident, 2.0), labels)
    assert after["calibration_error"] < 0.03 < before["calibration_error"]
    assert after["loss"] < before["loss"] and after["accuracy"] == before["accuracy"]


def test_masked_words_do_not_count_for_calibration():
    scores = np.log(np.array([[0.9, 0.1], [0.1, 0.9]]))
    assert reliability(scores, np.array([0, -1]))["words"] == 1


def test_endings_are_joined_and_detached_particles_masked():
    record = {
        "id": "x",
        "text": "doza jîngehê, ya Kurdî ye.",
        "tokens": ["doz", "a", "jîngeh", "ê", ",", "ya", "Kurdî", "ye", "."],
        "labels": [
            "NOUN",
            "IZAFE",
            "NOUN",
            "DET",
            "PUNCT",
            "IZAFE",
            "ADJ",
            "AUX",
            "PUNCT",
        ],
    }
    assert gold.join_endings(record) == {
        "id": "x",
        "tokens": ["doza", "jîngehê", ",", "ya", "Kurdî", "ye", "."],
        "labels": ["NOUN", "NOUN", "PUNCT", None, "ADJ", "AUX", "PUNCT"],
    }
    assert gold.join_endings({**record, "text": "tiştekî din"}) is None


def workbook(path: Path, rows):
    shared = sorted({c for r in rows for c in r if c})
    main = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    cells = "".join(
        f'<row r="{n}">'
        + "".join(
            f'<c r="{c}{n}" t="s"><v>{shared.index(v)}</v></c>'
            for c, v in zip("ABC", r)
            if v
        )
        + "</row>"
        for n, r in enumerate(rows, 1)
    )
    with zipfile.ZipFile(path, "w") as z:
        items = "".join(f"<si><t>{s}</t></si>" for s in shared)
        z.writestr("xl/sharedStrings.xml", f"<sst {main}>{items}</sst>")
        z.writestr(
            "xl/worksheets/sheet1.xml",
            f"<worksheet {main}><sheetData>{cells}</sheetData></worksheet>",
        )


def test_downloaded_sorani_file_is_read_and_authenticated(tmp_path):
    path = tmp_path / "x.xlsx"
    workbook(path, [
        ("Sentence", "Word", "Tag"), ("1", "a", "B-Person"), ("", "b", "I-Person"),
        ("", "c", "B-Blood Type"), ("2", "d", "I-Location"), ("", "e", "O"),
    ])  # fmt: skip
    rows, audit = gold.read_karim(path)
    assert [r["labels"] for r in rows] == [["B-PER", "I-PER", "O"], ["B-LOC", "O"]]
    assert audit["orphan_inside_tags"] == 1
    source = {"karim2026": {"path": "x.xlsx", "sha256": "0" * 64}}
    (tmp_path / gold.SOURCES).parent.mkdir(parents=True)
    (tmp_path / gold.SOURCES).write_text(json.dumps(source))
    with pytest.raises(ValueError, match="not the published file"):
        gold.karim(tmp_path)
    path.unlink()
    assert gold.karim(tmp_path) is None
