# Model card: Kurdish unified model v2 (experimental)

| | |
| --- | --- |
| Tasks | Sorani NER (the 15 types of [v3](model-card-sorani-ner-v3.md)), Kurmanji NER, Sorani POS, Kurmanji POS, language ID |
| Architecture | One XLM-RoBERTa base encoder with one linear layer per label set |
| Run | `unified-cross`, seed 1729. Arm and seed were fixed before the held-out evaluation |
| Training data | Human-labelled Sorani NER (Karim 2026) with automatic copies, KuNER, Kurdish_POS, UD Kurmanji, glossed Kurmanji narratives, UD Mukri, Zazaki, Persian and Turkish, language ID sentences; see the [dataset cards](datasets.md) |
| Teachers | Each Kurdish sentence is also labelled by the models of the other task in its dialect (weight 0.5) |
| Size | 1.1 GB, one file of weights for all tasks |
| Integrity | Digest pinned in `configs/datacentric/deployment-v1.lock.json`; the server checks it before loading |
| Availability | Local export; not hosted publicly |
| State | **Experimental.** An option in the Studio, not the default |

## Results

Scores of exactly these weights beside the installed joint model with the same seed. Means of three seeds are in the [results](data-centric-results.md).

| Task | Unified v2 | Joint v1 | Metric |
| --- | ---: | ---: | --- |
| Sorani NER, AgaCKNER, 3 types | **57.62** | 33.69 | Micro F1 without punctuation |
| Sorani NER, Karim test, 15 types | 83.92 | - | Micro F1 without punctuation |
| Kurmanji NER | 84.23 | 84.23 | Micro F1 |
| Sorani POS | 94.60 | 93.93 | Accuracy |
| Kurmanji POS, UD | **87.50** | 79.00 | Accuracy |
| Kurmanji POS, Morad et al. | 82.06 | 79.57 | Accuracy |
| Kurmanji POS, Bezeyni (25 sentences) | 78.57 | 80.00 | Accuracy |
| Language ID | 99.08 | 99.02 | Accuracy |

## When to use it

- When one model must serve all tasks: it matches or beats the joint model on everything but the tiny Bezeyni set.
- **For Kurmanji parts of speech** it is the best model in the Studio.
- For Sorani entities alone, [Sorani NER v3](model-card-sorani-ner-v3.md) is better by 1.74 points (mean of three seeds).

Two variants with Wikipedia text scored higher on independent news (60.45 and 60.99). They were not chosen, because the rule for the choice was fixed earlier and used other data.

## Limitations

- About one Kurmanji word in eight gets a wrong part of speech on UD text, and nearly one in five on the independent set. The sets are small.
- The limitations of [Sorani NER v3](model-card-sorani-ner-v3.md#limitations) apply to its Sorani entities.
- The Sorani POS tags are eight coarse classes.
- Confidence values are not calibrated.

## Intended use and licenses

Research, teaching and assisted annotation with human review, not decisions about people. Karim, KuNER, Kurdish_POS and the narratives are CC BY 4.0; the UD treebanks are CC BY-SA 4.0. Credit the authors, and
check the share-alike terms, before redistributing the weights.
