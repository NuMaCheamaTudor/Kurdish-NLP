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

## Considered and not used

- **Darbest** (Mendeley): the download sits behind a browser challenge that we did not
  bypass. Its labels are mostly LLM-generated.
- **Morad et al. gold set** (136 sentences): acquired and pinned as `morad2024`. Its tagset
  differs from UPOS, for example a separate izafe tag.
