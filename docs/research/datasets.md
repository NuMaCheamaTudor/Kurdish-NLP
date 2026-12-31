# Dataset cards

Sources are pinned by revision and SHA-256 in `configs/corpora/sources.lock.json`.
Built releases are pinned by content hash in `configs/corpora/releases.lock.json`.
Text is never committed. Rebuild with:

```bash
python -m kurdish_nlp.corpora fetch
python -m kurdish_nlp.corpora build
python -m kurdish_nlp.corpora verify
```

| Release | Task | Train / dev / test records | Test tokens | Labels made by |
| --- | --- | ---: | ---: | --- |
| `sorani-ner-v2.0` | Sorani NER, 15 types | 17,396 / 2,058 / 2,145 | see its own card | **Lexicon**; 30% manually validated |
| `sorani-ner-external-v1.0` | Sorani NER, 5 types | 0 / 0 / 2,533 | 64,406 | Two linguists |
| `kurmanji-ner-v1.0` | Kurmanji NER, 4 types | 6,223 / 783 / 792 | 23,199 | Native speakers |
| `sorani-pos-v1.0` | Sorani POS, 8 tags | 4,023 / 511 / 501 | 11,044 | CRF pre-tags corrected by two experts |
| `kurmanji-pos-v2.1` | Kurmanji POS, 17 UPOS | 119 / 46 / 759 | 10,157 | UD annotators |
| `ud-donors-v1.0` | Persian and Turkish POS | 12,601 / 0 / 0 | - | UD treebanks |
| `sorani-ner-karim-v1.0` | Sorani NER, 15 other types | 20,173 / 1,370 / 1,396 | 22,459 | Authors and two linguists; 8,910 training records are **automatic copies** |
| `kurmanji-pos-glossed-v1.0` | Kurmanji POS, UPOS **derived** from glosses | 327 / 130 / 0 | - | Linguists wrote the glosses, our rules the tags |
| `ud-relatives-v1.0` | Mukri Sorani and Zazaki POS | 230 / 0 / 0 | - | UD annotators |
| `sorani-ud-darbest-v1.0` | Sorani UPOS, morphology, dependencies | 54,810 / 6,866 / 500 | 8,509 | **LLM** with expert correction; the test part was verified by people |
| `kurmanji-text-v1.0`, `sorani-text-v1.0` | Text without labels | 8,000 / 0 / 0 each | - | Nobody |
| `speech-fleurs-v1.0` | Speech recognition, English and Romanian | 0 / 781 / 1,530 recordings | - | Speakers who read given sentences |
| `translation-flores200-v1.0` | Translation between English, Romanian, Sorani and Kurmanji | 0 / 997 / 1,012 | - | Professional translators |
| `dataset-v1` | Language ID, 7 classes | see `docs/language-identification.md` | - | Source-derived |

Rules shared by all releases:

- Published test files are never repartitioned. If a training or dev record overlaps a
  test record, the training or dev record is quarantined.
- Overlap means the same normalized token sequence, or at least 50% containment of
  5-token shingles.
- Unusable labels are masked. They are never guessed and never scored.

## sorani-ner-v2.0 (Adyan)

Frozen before this study; full card in [`docs/sorani-ner-v2.md`](../sorani-ner-v2.md).
CC BY 4.0, DOI 10.17632/6gffcrcj75.2. The local source file has the same SHA-256 as the
published `Adyan_Kurdish.txt` (checked 2026-12-25).

**Label quality.** The authors matched each token, after optional affix stripping,
against a lexicon of 12,030 entities, then manually validated a random 30%. The released
files do not say which records were validated. These are silver labels. A model can score
well by relearning the lexicon: the counting baseline in this project reaches 85.84 dev F1
against 87.84 for XLM-R v2.

**Systematic errors in the person labels.** We compared Adyan (train and dev) with the human
labels of AgaCKNER on the 1,710 words that occur at least five times in both. These words
cover 18,781 of Adyan's 33,655 PER tokens.

| PER tokens on words that the linguists usually | Tokens | Of the judged | Of all PER |
| --- | ---: | ---: | ---: |
| leave unlabelled | 7,453 | 39.7% | 22.1% |
| give another type | 5,398 | 28.7% | 16.0% |

The last column is the cautious figure: it counts every PER token that could not be judged
as correct. Names are often rare, so the judged words over-represent ordinary words.

- **Ordinary words.** زیاتر ("more") is PER in 1,034 of 1,055 occurrences, گوتی ("said") in 827 of
  892, تەنیا ("only") in 810 of 835. The human corpus has one PER label on these three words.
- **Places.** کوردستان ("Kurdistan") is PER 2,469 times and LOC 237 times. The linguists label it as
  LOC, ORG or MISC. Some other cases are real ambiguity: سلێمانی is a city and a surname.
- LOC, COUNTRY, DAY, MONTH, CURRENCY and SPORT have almost no labels on words that people leave
  unlabelled (at most one token each); ORG has 3.1%. POSITION has 32.1%, but AgaCKNER has no
  such type, so that is a difference in guidelines.
- In the other direction, 64.5% of the human ORG tokens fall on words that Adyan usually
  leaves unlabelled, against 22.9% for LOC and 2.7% for PER.
- The errors are consistent, not random: only 2.5% of Adyan's tokens differ from their word's
  usual status, against 4.0% in KuNER and 3.5% in AgaCKNER. A model learns them easily, and
  Adyan's own test set rewards it for that.

This is a word-level estimate, not a corrected annotation. Guidelines and topics differ
between the corpora, and a native speaker should confirm the examples. Reproduce it with
`python -m kurdish_nlp.multitask.consistency`.

## sorani-ner-external-v1.0 (AgaCKNER)

CC BY 4.0 according to the DataCite record of 10.17632/b3wvj6jgx8.2. The GitHub
repository used for download states no license itself, and we did not compare its file with
the Mendeley copy. Its 64,563 tokens match the paper.

- Evaluation only. Three sentences that overlap Adyan train or dev were removed.
- 13 inside tags that continued nothing were read as entity beginnings.
- 2,462 of the 2,533 token sequences are distinct; repeats were kept as published.
- One news outlet (Rudaw), late 2023 to early 2024.

## kurmanji-ner-v1.0 (KuNER)

CC BY 4.0, [akam-ot/kuNER](https://github.com/akam-ot/kuNER). News text in the Latin
(Hawar) alphabet. Types LOC, MISC, ORG, PER. The official test file is unchanged; 112
training and 9 dev sentences were quarantined as near-duplicates of held-out text.

## sorani-pos-v1.0 (Kurdish_POS)

CC BY 4.0, DOI 10.57967/hf/9940. Eight coarse tags, not UPOS: there is no AUX, ADP,
CCONJ or PROPN.

- 2,636 of 7,687 passages were exact repeats and were merged. Across 39,622 repeated
  token pairs, 43 labels disagreed and are masked.
- Splits are ours: seeded, by near-duplicate group, 80/10/10. They are not comparable with
  splits used by others.
- The test part has only 4 NUM tokens, so macro F1 is unstable for that tag.
- 10 unusable label values in the source (misspellings, `#N/A`, blanks) are masked.

## kurmanji-pos-v2.1 (UD Kurmanji and Bezeyni)

UD Kurmanji r2.18 (CC BY-SA 4.0) and the UD Bezeyni development branch (pinned commit).

- **The core problem:** UD Kurmanji has 734 official test sentences but only 20 training
  sentences. The test file is not used for training here, unlike in Morad et al. (2024) and
  in this project's historical POS v1.
- Train is 119 Bezeyni sentences (602 tokens), a small spoken variety. Dev is the 20
  official UD training sentences plus 26 Bezeyni sentences: 389 tokens, so dev scores are
  very noisy.
- UD and Bezeyni test scores are always reported separately.

## ud-donors-v1.0

Training files only of UD Persian Seraji and UD Turkish BOUN. They give the UPOS head
enough data to learn from. Persian is a related language in Arabic script; Turkish is
unrelated but shares the Latin alphabet and long contact with Kurmanji.

## sorani-ner-karim-v1.0

Karim (2026), CC BY 4.0, DOI 10.17632/8xvxmpwrv6.1. The file must be downloaded in a browser. Its SHA-256 matches the one Mendeley publishes.
The authors report annotation by themselves and two linguists with a Cohen's kappa of 0.86. We checked the file before using it:

| Finding | Number | What we do |
| --- | --- | --- |
| Automatic copies of other sentences with swapped entities, marked `_AUG_SWAP` in the file but **not mentioned** in the description | 12,011 of 26,365 sentences | Never in development or test. In training only with their original, marked `copy_of` |
| Passages that occur twice | 113 | Merged |
| Words of those passages with two different labels | 76 of 1,089 (7.0%) | Masked; such sentences are training only |
| Inside tags that continue nothing | 1,601 | Read as the beginning of an entity |
| Words that spell ە as heh with a non-joiner | 17.2% | Kept in the release; models read one spelling |
| Punctuation | Almost none | Noted; matters for text with punctuation |

- The 7.0% is our only direct measurement of label noise. It is far above Kurdish_POS (0.1%).
- عێراق ("Iraq") is unlabelled about 1,045 times. Guidelines differ from AgaCKNER, where countries are places.
- The authors say that part of the text was written by an LLM and reviewed by native speakers. The file does not mark it.
- Splits are ours, by near-duplicate group. Types include ATTACK, THANKS and BLOOD_TYPE, so many sentences come from a few text kinds.
- No sentence overlaps AgaCKNER.

## kurmanji-pos-glossed-v1.0 (Multi-CAST)

Three traditional narratives by two speakers, CC BY 4.0, from Haig, Vollmer and Thiele (2023). Linguists annotated word-by-word glosses and grammatical
functions, not parts of speech. `corpora/multicast.py` derives UPOS from them by fixed rules and leaves a word unlabelled when the gloss does not decide:
19% of the training words. **These are not gold UPOS labels.** 98 of 555 utterances whose text and analysis differ are left out. One narrative is
development data. There is no test part. Tags follow UD Kurmanji practice, but we could not check them with a speaker.

## ud-relatives-v1.0

Training files only of UD Central Kurdish Mukri (92 sentences) and UD Zazaki ZSD (138 sentences of one spoken interview), CC BY-SA 4.0. Mukri is a Sorani variety in Latin
transcription. Zazaki is a related language, not Kurmanji.

## sorani-ud-darbest-v1.0

Abdullah and Nabi (2026), version 3, **CC BY-NC 4.0**: research and other non-commercial use only. A Sorani treebank of 69,000 sentences in Universal Dependencies format. Downloaded by hand
in a browser; all five files match the published SHA-256.

- **Who made the labels.** Two linguists annotated 100 seed sentences. An LLM annotated the rest, with repeated annotation of uncertain cases and *targeted* expert
  correction. People verified 500 sentences. We treat the training and development parts as silver labels.
- **The error rate of the LLM labels is not known.** The 500 verified sentences are part of the official test file, which already holds their verified labels (all 8,509 tags are identical).
  The files therefore do not show what the LLM had written.
- **Only the 500 verified sentences are test data here.** The authors chose their LLM on them. The other 6,400 test sentences have silver labels and are not used.
- 424 training and development sentences are left out because they overlap held-out text or each other; 212 of them overlap Adyan's held-out parts and 7 overlap AgaCKNER.
  Three verified sentences overlap Adyan's training text, none overlaps Kurdish_POS or Karim.
- All 69,000 trees are well-formed. The spelling is clean: 0.2 to 0.3% of the words change under our normalization, against 17% in Karim.

## kurmanji-text-v1.0 and sorani-text-v1.0

8,000 Wikipedia sentences per language, CC BY-SA 4.0, from the dumps already pinned for language identification. `corpora/wikipedia.py` picks them by a seeded hash,
never by a model: 6 to 45 tokens, a final mark, at most two sentences per article and two per sentence pattern, because bots wrote many pages.
An article is dropped if any of its sentences overlaps a held-out set. This removed 15,173 of 46,142 sampled Kurmanji articles and 4,097 of 39,740 Sorani ones, almost
all because the language ID data came from the same dumps. Any label on this text comes from a model and is never reported as an annotation.

## speech-fleurs-v1.0 (FLEURS)

[FLEURS](https://huggingface.co/datasets/google/fleurs) (Conneau et al. 2022, Google), CC BY 4.0, revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`. People read sentences of FLORES aloud. We use the development
and test parts of English and Romanian, and never the training part. Build: `python -m kurdish_nlp.speech.data build`.

| Part | Recordings | Different sentences | Hours | Recordings labelled female |
| --- | ---: | ---: | ---: | ---: |
| English dev | 394 | 150 | 1.0 | 245 |
| English test | 647 | 350 | 1.8 | 412 |
| Romanian dev | 387 | 147 | 1.1 | 0 |
| Romanian test | 883 | 348 | 2.5 | 0 |

- **No Romanian speaker in these parts is labelled female.** Error rates for women can differ, and we cannot measure it.
- Every sentence was recorded by up to three speakers. Intervals are therefore computed over sentences, not over recordings.
- **All 500 English and 495 Romanian sentences belong to FLORES devtest**, also those of FLEURS dev. Each recording therefore has a human translation into both dialects.
- Read speech, mostly from quiet rooms. It says little about conversation.

## translation-flores200-v1.0 (FLORES-200)

[FLORES-200](https://arxiv.org/abs/2207.04672) (NLLB Team 2022, Meta), CC BY-SA 4.0. English sentences from Wikinews, Wikijunior and Wikivoyage with professional translations. We use four of its languages: `eng_Latn`, `ron_Latn`, `ckb_Arab` and `kmr_Latn`.
The archive has no version in its address, so it is pinned by its SHA-256.

- 997 development sentences for choices, 1,012 devtest sentences for results. It has no training part, and we train nothing on it.
- The makers of NLLB used the development part while building their model. Scores on it can be too high.
- One reference per sentence. A different and equally good translation gets a lower score.
- It is not used in any other study of this project.

## Considered and not used

- **KurCorpus 2B** (Rawf et al. 2025, CC BY 4.0). Downloaded and read completely (155,307,417 lines): `python -m kurdish_nlp.corpora.kurcorpus`,
  [counts](results/datacentric/kurcorpus-audit.json). It is described as multidialectal, but **no line is in Latin script** and only 0.02% contain a common Badini function
  word. From line 40 million on, 76 to 79% of the lines have no final mark, and lines average nine words. The samples we read look like
  machine-translated English books cut into lines, and the first 30 million lines like translated product reviews. That is our reading, not a statement of the authors.
  We therefore did not train on it.
- **CKL Corpus** (Al-Raghefy et al. 2026, CC BY-NC-SA 4.0): manual Sorani POS with 86 tags. Zenodo gives access on request only.
- **UD Hawrami**: only a test file, with automatic pre-annotation. Test files are not used for training.

## Evaluation only: Morad et al. (2024)

136 Kurmanji sentences with part-of-speech labels, CC BY-SA 4.0, pinned as `morad2024`. Used only to score locked models in the
[distillation study](distillation-protocol.md#data), after conversion to UPOS: 127 sentences and 2,051 scored words. Its tagset
differs from UPOS, for example a separate izafe tag, so absolute scores are not comparable with UD.
