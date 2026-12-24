import pytest

from kurdish_nlp.multitask.consistency import conflicts, consistency


def test_counts_tokens_that_disagree_with_their_words_usual_status():
    rows = [{"tokens": ["got", "Amed"], "labels": ["O", "B-LOC"]}] * 9
    rows += [{"tokens": ["got", "Amed", "rare"], "labels": ["B-PER", "B-LOC", "B-LOC"]}]
    value = consistency(rows)
    assert value["frequent_words"] == 2  # "rare" occurs once.
    assert value["tokens_against_usual_status"] == pytest.approx(1 / 20)
    assert value["entity_tokens_on_usually_plain_words"] == pytest.approx(1 / 11)
    assert value["entity_words_with_mixed_status"] == pytest.approx(1 / 2)


def test_conflicts_find_words_that_only_the_silver_corpus_labels():
    silver = [{"tokens": ["got", "Amed", "Wan"], "labels": ["B-PER", "B-LOC", "O"]}] * 8
    silver += [{"tokens": ["got", "alone"], "labels": ["O", "B-PER"]}] * 2
    human = [{"tokens": ["got", "Amed", "Wan"], "labels": ["O", "B-LOC", "B-LOC"]}] * 5
    value = conflicts(silver, human)
    assert value["silver_entity_tokens_judged"] == 16  # "alone" is not in both.
    assert value["on_words_people_leave_unlabelled"] == pytest.approx(0.5)
    assert value["by_type"]["PER"] == {"judged": 8, "share": 1.0}
    assert value["by_type"]["LOC"] == {"judged": 8, "share": 0.0}
    missed = value["human_entity_tokens_on_words_silver_leaves_unlabelled"]
    assert missed == {"LOC": {"judged": 10, "share": 0.5}}
    assert value["most_frequent"] == [
        {"word": "got", "silver": {"PER": 8, "O": 2}, "human": {"O": 5}}
    ]


def test_person_labels_on_places_are_counted_apart():
    silver = [{"tokens": ["Kurdistan", "Azad"], "labels": ["B-PER", "B-PER"]}] * 6
    human = [{"tokens": ["Kurdistan", "Azad"], "labels": ["B-LOC", "B-PER"]}] * 5
    value = conflicts(silver, human)
    assert value["person_tokens"] == {
        "all": 12,
        "judged": 12,
        "on_words_people_leave_unlabelled": 0,
        "on_words_people_give_another_type": 6,
    }
    assert value["person_tokens_on_words_people_give_another_type"] == {
        "share": 0.5,
        "most_frequent": {"kurdistan": 6},
    }
