# Model card: Sorani NER v2

| | |
| --- | --- |
| Task | Named entities in Sorani (Arabic script), 15 types |
| Architecture | spaCy transition-based NER on a fine-tuned XLM-RoBERTa base encoder |
| Training data | `sorani-ner-v2.0`, built from the Adyan corpus |
| Release | run `sorani-ner-v2-t4-continued-20261029-114426-eccc900a`, update 800 of 1,400, selected on dev F1 |
| Size | 1.1 GB installed |
| Availability | Private export; not hosted publicly |
| State | Fallback for Sorani entities in the Studio. [Sorani NER v3](model-card-sorani-ner-v3.md) is the default since 2026-12-27 |

## Results

Entity-level scores from the release manifest. The test set was not evaluated again here.

| Split | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Development | | | 87.84 |
| Test | 91.09 | 83.09 | 86.90 |

| Type | Test F1 | Type | Test F1 | Type | Test F1 |
| --- | --- | --- | --- | --- | --- |
| DAY | 96.34 | LOC | 91.87 | MONTH | 77.61 |
| CURRENCY | 94.86 | PER | 85.05 | POSITION | 69.92 |
| SPORT | 93.10 | MISC | 84.81 | POLITICAL_PARTY | 57.14 |
| COUNTRY | 92.41 | ORG | 81.63 | RELIGION | 25.00 |

EQUIPMENT, EVENT and SEASON score 0. Do not rely on these three types, or on RELIGION.

## What the score means

The corpus was labelled automatically from a lexicon, and its authors validated a random 30%.
The F1 measures agreement with those labels. On development data, memorizing the training
mentions alone reaches 85.84. The model adds 2.00 points to that.

On human labels it is much worse. AgaCKNER was labelled by two linguists; scores are for the three
types that both corpora share.

| Test data | F1 | PER | LOC | ORG |
| --- | ---: | ---: | ---: | ---: |
| Adyan test | 87.41 | | | |
| AgaCKNER | 33.99 | 21.43 | 55.76 | 10.97 |

Of the words that it wrongly gave a type on AgaCKNER, 87.6% carry the same type in its training labels.
Part of the gap comes from different guidelines and texts. See the
[discussion](results-and-discussion.md#sorani-ner-judged-by-people-rq5).

## Limitations

- **Wrong person labels in the training data.** The corpus labels common words such as گوتی
  ("said") and زیاتر ("more") as PER almost every time, and کوردستان ("Kurdistan") as PER more often
  than as a place. At least 22% of its PER tokens are on words that linguists leave unlabelled
  ([details](datasets.md#sorani-ner-v20-adyan)). Expect false persons in ordinary text: on
  human labels, 84 of 100 persons that it reports are wrong.
- One training run. Variation between seeds is unknown.
- The corpus has no article identifiers, so parts of one article may be in both training and test.
- Recall is lower than precision: the model misses more entities than it invents.
- It is meant for Sorani only. Kurmanji input has not been evaluated.
- The corpus is CC BY 4.0 (DOI 10.17632/6gffcrcj75.2). The local file is byte-identical to the
  published one. Redistributed weights should credit its authors.

## Intended use

Research, teaching and assisted annotation with human review. Do not use it for decisions
about people, such as screening or surveillance.

See [installation](../sorani-ner-v2-deployment.md) and [data preparation](../sorani-ner-v2.md).
