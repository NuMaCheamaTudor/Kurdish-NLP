"""The blind form for native speakers: no leaks, reproducible, and scored correctly."""

import json
import re

import pytest

from kurdish_nlp.speech import human


@pytest.fixture
def sample():
    records = [
        {
            "id": f"r{i}",
            "en": f"Sentence {i} </script>",
            "ckb": f"ref {i}",
            "kmr": f"ref {i}",
        }
        for i in range(80)
    ]
    found = [
        {"id": f"r{i}", "en-ckb": f"sys {i}", "en-kmr": f"sys {i}"} for i in range(80)
    ]
    return human.draw(records, found, "ckb", 1729)


def test_the_sample_is_mixed_and_the_form_does_not_tell_who_wrote_what(sample):
    items, key = sample
    assert len(items) == human.COUNT == len({k["record"] for k in key.values()})
    first = sum(k["A"] == "system" for k in key.values())
    assert 15 <= first <= 35
    for item in items:
        side = "A" if key[item["item"]]["A"] == "system" else "B"
        assert item[side].startswith("sys")
    page = human.form(items, "ckb", 1729)
    assert 'p.dir="rtl"' in page
    assert "reference" not in page and "system" not in page.replace("system-ui", "")
    assert not re.search(r"r\d+\"", page)  # No record ids.
    assert page.count("</script>") == 1


def rating(value_a, value_b):
    return {"A meaning": value_a, "A fluency": 3, "B meaning": value_b, "B fluency": 3}


def test_ratings_follow_the_hidden_order():
    key = {
        "01": {"A": "system", "B": "reference"},
        "02": {"A": "reference", "B": "system"},
    }
    ratings = {"01": rating(2, 5), "02": rating(5, 4)}
    result = human.score([ratings], key, samples=200)
    assert (result["meaning"]["system"], result["meaning"]["reference"]) == (3.0, 5.0)
    assert result["meaning"]["difference"] == -2.0
    assert result["meaning"]["system_rated_4_or_better"] == 0.5
    assert result["fluency"]["interval_95"] == [0.0, 0.0]
    both = human.score([ratings, {"01": rating(5, 5)}], key, samples=200)
    assert (both["sentences"], both["meaning"]["raters_differ_by_at_most_1"]) == (
        1,
        0.5,
    )


def test_incomplete_rows_do_not_count_and_wrong_values_are_refused(tmp_path):
    path = tmp_path / "r.csv"
    head = "item,A meaning,A fluency,B meaning,B fluency,comment\n"
    path.write_text("\ufeff" + head + '"01",5,4,3,2,""\n"02",5,,3,2,""\n', "utf-8")
    assert list(human.read_ratings(path, {"01", "02"})) == ["01"]
    path.write_text(head + "01,6,4,3,2,\n", "utf-8")
    with pytest.raises(ValueError, match="invalid"):
        human.read_ratings(path, {"01"})
    with pytest.raises(ValueError, match="No sentence"):
        human.score([{}], json.loads("{}"))
