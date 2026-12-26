"""Readers and builders of the data-centric study. Synthetic text only."""

import json

import pytest
from test_corpora import ROOT, workbook

from kurdish_nlp.corpora import acquire, darbest, kurcorpus, releases, wikipedia
from kurdish_nlp.corpora.karim import read_karim
from kurdish_nlp.corpora.multicast import align, read_multicast, upos
from kurdish_nlp.corpora.orthography import normalize_sorani


@pytest.mark.parametrize(
    ("published", "expected"),
    [
        ("ئه\u200cو", "ئەو"),
        ("له", "لە"),
        ("ڕووداوه", "ڕووداوە"),
        ("پـۆلیس", "پۆلیس"),
        ("كوردي", "کوردی"),
        ("\u202e0750\u202c", "0750"),
        ("شاه", "شاه"),  # A real h after a long a stays.
        ("هەر", "هەر"),
        ("ـ", "ـ"),
        ("ه", "ه"),
        ("\u200c", "\u200c"),  # Never an empty token.
        ("AB+", "AB+"),
    ],
)
def test_one_spelling_per_sorani_letter(published, expected):
    assert normalize_sorani(published) == expected
    assert normalize_sorani(expected) == expected


def test_karim_reader_marks_automatic_copies(tmp_path):
    path = tmp_path / "karim.xlsx"
    header = ("Sentence", "Word", "Tag")
    rows = [
        ("Sentence 0", "a", "B-per"), ("Sentence 0", "b", "I-per"),
        ("Sentence 0", "c", "I-geo"), ("Sentence 1", "d", "O"),
        ("Sentence 0_AUG_SWAP", "x", "B-per"), ("Sentence 0_AUG_SWAP", "c", "O"),
    ]  # fmt: skip
    workbook(path, [header, *rows])
    records, audit = read_karim(path)
    assert [r["id"] for r in records] == ["karim-0", "karim-1", "karim-0-swap"]
    assert records[0]["labels"] == ["B-PER", "I-PER", "B-GEO"]
    assert records[2]["copy_of"] == "karim-0"
    assert audit["automatic_copies_in_file"] == 1
    assert audit["orphan_inside_tags_read_as_begin"] == 1
    workbook(path, [header, *rows, ("Sentence 1", "e", "O")])
    with pytest.raises(ValueError, match="interrupted"):
        read_karim(path)
    workbook(path, [header, ("Sentence 5_AUG_SWAP", "x", "O")])
    with pytest.raises(ValueError, match="without an original"):
        read_karim(path)


@pytest.mark.parametrize(
    ("word", "gloss", "graid", "tag"),
    [
        ("mal-a", "house-EZ", "np:p", "NOUN"),
        ("Mihemed", "Mihemed", "pn_np.h:s", "PROPN"),
        ("wî", "3SG.OBL", "rn_pro.h:poss", "PRON"),
        ("xwe", "REFL", "refl:poss", "PRON"),
        ("wê", "DEM.OBL", "ln_dem", "DET"),
        ("ye", "COP.3SG", "cop", "AUX"),
        ("di-k-e", "IND-do.PRS-3SG", "v:pred", "VERB"),
        ("da", "POP", "pop_adp", "ADP"),
        ("zengîn", "rich", "other:pred", "ADJ"),
        ("du", "two", "ln_num", "NUM"),
        ("û", "and", "other", "CCONJ"),
        ("jî", "too", "other", "PART"),
        # Not settled by the annotation: masked, never guessed.
        ("ê", "FUT", "aux", None),
        ("mêze", "looking", "other", None),
        ("wexta", "when", "other", None),
        ("heye", "exist.PRS.3SG", "other:predex", None),
    ],
)
def test_glosses_give_a_tag_only_where_they_settle_it(word, gloss, graid, tag):
    assert upos(word, gloss, graid) == tag


def test_running_text_is_aligned_with_the_analysis():
    items = [
        ("mal-a", "house-EZ", "np"), ("wî", "3SG.OBL", "rn_pro:poss"),
        ("rind", "good", "other:pred"), ("=e", "COP.3SG", "=cop"),
    ]  # fmt: skip
    assert align("Mala wî, rinde!", items) == {
        "tokens": ["Mala", "wî", ",", "rinde", "!"],
        "labels": ["NOUN", "PRON", "PUNCT", "ADJ", "PUNCT"],
    }
    assert align("Mala min rinde", items) is None


def test_multicast_reader_uses_the_modern_alphabet(tmp_path):
    path = tmp_path / "utterances.csv"
    path.write_text(
        "ID,Text_ID,Primary_Text,Analyzed_Word,Gloss,graid\n"
        "u1,t1,Paša çû.,#\tpaša\t0\tçû,#\tpasha\t0_he\tgo.PST.3SG,##\tnp:s\t0.h:s\tv:pred\n"
        "u2,t1,Tišt,paša,pasha,np\n",
        "utf-8",
    )
    records, audit = read_multicast(path)
    assert records[0]["tokens"] == ["Paşa", "çû", "."]
    assert records[0]["labels"] == ["NOUN", "VERB", "PUNCT"]
    assert audit["utterances_text_and_analysis_differ"] == 1


def sentence(name, *rows):
    lines = [f"# sent_id = {name}", "# text = " + " ".join(r[0] for r in rows)]
    lines += [
        f"{i}\t{form}\t{form}\t{tag}\t_\t{feats}\t{head}\t{relation}\t_\t_"
        for i, (form, tag, feats, head, relation) in enumerate(rows, 1)
    ]
    return "\n".join(lines) + "\n\n"


def test_darbest_reader_keeps_morphology_and_trees(tmp_path):
    path = tmp_path / "x.conllu"
    good = sentence(
        "a",
        ("ئەو", "PRON", "Person=3", 2, "nsubj"),
        ("هات", "VERB", "Tense=Past", 0, "root"),
    )
    path.write_text(good, "utf-8")
    (record,) = darbest.read_darbest(path, "d")
    assert record["labels"] == ["PRON", "VERB"]
    assert record["features"] == ["Person=3", "Tense=Past"]
    assert (record["heads"], record["relations"]) == ([2, 0], ["nsubj", "root"])


def lock_with(tmp_path, **source):
    file = {"a.txt": {"url": "https://example.org/a", "sha256": "0" * 64}}
    entry = {"directory": "data/a", "citation": "https://example.org", "files": file}
    return {"sources": {"a": entry | source, "b": entry}}


def test_sources_that_need_a_person_are_not_fetched(tmp_path):
    def opener(*_, **__):
        raise AssertionError("no request may be sent")

    lock = lock_with(tmp_path, access="manual")
    assert acquire.defaults(lock) == ["b"]
    result = acquire.fetch(tmp_path, "a", lock, opener)
    assert "https://example.org/a" in result["download_by_hand"][0]
    with pytest.raises(FileNotFoundError, match="by hand"):
        acquire.verify_source(tmp_path, "a", lock)
    with pytest.raises(ValueError, match="request access"):
        acquire.fetch(tmp_path, "a", lock_with(tmp_path, access="restricted"), opener)


def test_every_new_source_states_license_and_annotation():
    lock = json.loads((ROOT / "configs/corpora/sources.lock.json").read_text("utf-8"))
    for name in (
        "karim2026",
        "multicast-kmr",
        "ud-zza-zsd",
        "kurcorpus",
        "darbest",
        "wikipedia-kmr",
        "wikipedia-ckb",
        "ckl",
    ):
        source = lock["sources"][name]
        assert source["license"] and source["annotation"] and source["citation"]
        assert all(len(f["sha256"]) == 64 for f in source["files"].values())


KARIM = "sorani-ner-karim-v1.0"


@pytest.mark.skipif(
    not releases.release_dir(ROOT, KARIM).is_dir(), reason="corpora are not in Git"
)
def test_karim_release_keeps_copies_and_overlap_out_of_the_held_out_parts():
    parts = {s: releases.load(ROOT, KARIM, s) for s in releases.SPLITS}
    held = parts["dev"] + parts["test"]
    assert not any("copy_of" in r or None in r["labels"] for r in held)
    clean, leaking = releases.screen(parts["train"], held)
    assert not leaking and len(clean) == len(parts["train"])
    groups = {s: {r.get("group") for r in rows} for s, rows in parts.items()}
    assert not groups["test"] & (groups["train"] | groups["dev"])
    protected = releases.load(ROOT, "sorani-ner-external-v1.0", "test")
    assert not releases.screen(parts["train"], protected)[1]


def test_wikipedia_sample_is_deterministic_varied_and_limited():
    def article(number, *texts):
        return [
            {
                "id": f"w-{number}-{i}",
                "article": str(number),
                "revision": "1",
                "tokens": text.split(),
                "labels": [None] * len(text.split()),
                "usable": wikipedia.usable(text, text.split()),
            }
            for i, text in enumerate(texts)
        ]

    pages = [
        article(n, f"Gund{n} , gundekî Kurdistanê ye û li bakur e .") for n in range(9)
    ]
    pages.append(
        article(
            99,
            "Ev kurt e .",
            "Ew di sala borî de hat malê .",
            "Zarok li ber çem bi hev re dilîzin .",
            "Wî pirtûka xwe da hevalê xwe yê kevn .",
            "Hevoka bê xal ku li vir diqede tune",
        )
    )
    kept, audit = wikipedia.sample(pages, 100)
    assert audit["usable_sentences"] == 12
    assert sum(r["article"] == "99" for r in kept) == wikipedia.PER_ARTICLE
    assert sum("gundekî" in r["tokens"] for r in kept) == wikipedia.PER_PATTERN
    assert all("usable" not in r and set(r["labels"]) == {None} for r in kept)
    assert wikipedia.sample(pages[::-1], 100)[0] == kept
    assert len(wikipedia.sample(pages, 3)[0]) == 3


def test_kurcorpus_audit_counts_scripts_and_badini():
    lines = ["ئەم کتێبە زۆر باشە.\n", "ئەو ژ مالێ هات\n", "Ez diçim malê\n", "123\n"]
    value = kurcorpus.audit(line.encode() for line in lines)
    assert value["lines"] == 4 and value["lines_in_latin_script"] == 1
    assert value["lines_with_a_badini_function_word"] == 1
    assert value["parts"][0]["without_final_mark"] == 0.75


@pytest.mark.parametrize("name", ["kurmanji-text-v1.0", "sorani-text-v1.0"])
def test_text_releases_hold_no_labels_and_no_held_out_text(name):
    if not releases.release_dir(ROOT, name).is_dir():
        pytest.skip("corpora are not in Git")
    rows = releases.load(ROOT, name, "train")
    assert {label for r in rows for label in r["labels"]} == {None}
    language = "kmr" if name.startswith("kurmanji") else "ckb"
    assert not releases.screen(rows, releases.held_out(ROOT, language, added=True))[1]


@pytest.mark.skipif(
    not releases.release_dir(ROOT, KARIM).is_dir(), reason="corpora are not in Git"
)
def test_held_out_text_does_not_depend_on_registered_tasks():
    def names(**options):
        return [r["id"] for r in releases.held_out(ROOT, "ckb", **options)]

    before = names()
    import kurdish_nlp.datacentric.tasks  # noqa: F401  # Registers more tasks.

    assert names() == before
    added = {r["id"] for s in ("dev", "test") for r in releases.load(ROOT, KARIM, s)}
    assert added <= set(names(added=True)) and not added & set(before)


DARBEST = "sorani-ud-darbest-v1.0"


@pytest.mark.skipif(
    not releases.release_dir(ROOT, DARBEST).is_dir(), reason="corpora are not in Git"
)
def test_darbest_release_tests_only_on_verified_sentences():
    parts = {s: releases.load(ROOT, DARBEST, s) for s in releases.SPLITS}
    assert {s: len(r) for s, r in parts.items()} == {
        "train": 54810,
        "dev": 6866,
        "test": 500,
    }
    assert all(r["id"].startswith("darbest-verified-") for r in parts["test"])
    assert not releases.screen(parts["dev"], parts["test"])[1]
    for row in parts["test"]:
        assert row["heads"].count(0) == 1 and max(row["heads"]) <= len(row["tokens"])
        assert len(row["features"]) == len(row["relations"]) == len(row["tokens"])
