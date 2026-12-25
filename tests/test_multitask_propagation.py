from kurdish_nlp.multitask import propagation


def test_false_entities_are_traced_to_the_training_labels():
    train = [
        {"tokens": ["got", "Amed", "çû"], "labels": ["B-PER", "B-COUNTRY", "O"]}
    ] * 3
    train += [{"tokens": ["got", "çû"], "labels": ["O", "B-DAY"]}]
    usual = propagation.usual_types(train)
    assert usual == {"got": "PER", "amed": "LOC", "çû": "O"}
    rows = [
        {"tokens": ["got", "çû", "Wan", "Amed"], "labels": ["O", "O", "B-LOC", "B-ORG"]}
    ]
    guess = [["B-PER", "B-PER", "B-PER", "B-LOC"]]
    value = propagation.origins(rows, guess, usual)
    assert value["PER"]["false_by_origin"] == {
        "taught by the training labels": 1,
        "training labels differ": 1,
        "not in training": 1,
    }
    assert value["PER"]["words_labelled"] == 3
    assert value["LOC"]["share_taught"] == 1.0 and value["LOC"]["false"] == 1
    assert value["ORG"]["false"] == 0 and value["ORG"]["share_taught"] is None


def test_a_word_without_a_majority_type_teaches_nothing():
    rows = [
        {"tokens": ["a"], "labels": [label]}
        for label in ("B-PER", "B-ORG", "O", "B-PER")
    ]
    assert propagation.usual_types(rows) == {"a": None}


def test_every_system_is_judged_by_its_own_training_pool():
    assert propagation.pool("released-v2") == "ckb-ner-full"
    assert propagation.pool("linear-ckb-ner-full") == "ckb-ner-full"
    assert (
        propagation.pool("lexicon-ckb-ner") == propagation.pool("joint-s7") == "ckb-ner"
    )
