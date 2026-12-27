# Model card: Kurdish joint model v1

| | |
| --- | --- |
| Tasks | Sorani NER (15 types), Kurmanji NER (4 types), Sorani POS (8 tags), Kurmanji POS (17 UPOS tags), language ID (7 classes) |
| Architecture | One XLM-RoBERTa base encoder with one linear layer per label set |
| Run | `joint`, seed 1729; the seed was fixed before the test evaluation |
| Training data | See the [dataset cards](datasets.md); 3 passes over each corpus |
| Size | 1.1 GB, one file of weights for all tasks |
| Integrity | Digest pinned in `configs/multitask/deployment-v1.lock.json`; the server checks it before loading |
| Availability | Local export; not hosted publicly |
| State | Default for Kurmanji NER and Sorani POS in the Studio. **Fallback for Kurmanji POS**: since 2026-12-28 the [unified model](model-card-kurdish-unified-v2.md) comes first. Sorani entities come from [Sorani NER v3](model-card-sorani-ner-v3.md), language ID from TF-IDF |

## Results

Test scores of exactly these weights. The mean of three seeds is in the
[results](results-and-discussion.md).

| Task | Score | Metric | Labels made by |
| --- | ---: | --- | --- |
| Kurmanji NER | 84.23 | Micro F1 | Native speakers |
| Sorani NER | 80.62 | Micro F1 | **Lexicon** |
| Sorani NER, three types, AgaCKNER | 33.42 | Micro F1 | Two linguists |
| Sorani POS | 93.93 | Accuracy | CRF, corrected by experts |
| Kurmanji POS, UD | 79.00 | Accuracy | UD annotators |
| Kurmanji POS, Bezeyni (25 sentences) | 80.00 | Accuracy | UD annotators |
| Language ID | 99.02 | Accuracy | Source of the text |

## Limitations

- **Do not rely on its Sorani persons.** Precision on human labels is 16.49. It marks ordinary words such
  as گوتی ("said") as persons, because its training data does.
- **Sorani NER and punctuation.** The Sorani training data has no punctuation, and the raw model labels
  punctuation marks as entities. The inference code removes punctuation from the edges of Sorani
  entities. The scores above were measured without this step. It cannot change the Adyan score,
  because that test set has no punctuation either.
- **Kurmanji POS is experimental.** It learned from 119 Kurmanji sentences plus Persian and Turkish. About
  one word in five is wrong. The [unified model](model-card-kurdish-unified-v2.md) makes fewer errors.
- **Confidence values are not calibrated probabilities.** Use them to compare words, not as a chance of
  being right.
- Both NER corpora are news. Entities in other kinds of text were not tested.
- Lemmas, morphology and dependencies are not available.

## Intended use

Research, teaching and assisted annotation with human review. Do not use it for decisions about people,
such as screening or surveillance.

## Licenses of the training data

Adyan, KuNER and Kurdish_POS are CC BY 4.0. The UD treebanks (Kurmanji, Bezeyni, Persian, Turkish) are
CC BY-SA 4.0. Credit the authors, and check the share-alike terms, before redistributing the weights.
