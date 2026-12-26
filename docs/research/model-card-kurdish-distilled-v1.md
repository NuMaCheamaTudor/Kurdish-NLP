# Model card: Kurdish distilled model v1 (experimental)

| | |
| --- | --- |
| Tasks | The same as the [joint model](model-card-kurdish-joint-v1.md): Sorani and Kurmanji NER and POS, language ID |
| Architecture | The same: one XLM-RoBERTa base encoder with one linear layer per label set, 277.5 million parameters |
| Run | `kd-noise-aware-cross-task`, seed 1729. Arm and seed were fixed before the held-out evaluation |
| Training data | The same records as the joint model, plus soft labels of [four teachers](model-card-distillation-teachers.md) |
| Difference in training | Doubtful Sorani NER labels count less, and teachers also label the sentences of the other task in their dialect |
| Size | 1.1 GB, one file of weights for all tasks |
| Integrity | Digest pinned in `configs/distillation/deployment-v1.lock.json`; the server checks it before loading |
| Availability | Local export; not hosted publicly |
| State | **Experimental.** An option in the Studio, never the default |

## Results

Held-out scores of exactly these weights, beside the installed joint model with the same seed. Means of three seeds are in
the [results](distillation-results.md).

| Task | Distilled | Joint | Metric | Labels made by |
| --- | ---: | ---: | --- | --- |
| Kurmanji NER | 83.96 | 84.23 | Micro F1 | Native speakers |
| Sorani POS | 94.73 | 93.93 | Accuracy | CRF, corrected by experts |
| Kurmanji POS, UD | 82.60 | 79.00 | Accuracy | UD annotators |
| Kurmanji POS, Bezeyni (25 sentences) | 80.00 | 80.00 | Accuracy | UD annotators |
| Kurmanji POS, Morad et al. | 81.33 | 79.57 | Accuracy | People, not UD annotators |
| Sorani NER, three types, AgaCKNER | 33.13 | 33.42 | Micro F1 | Two linguists |
| Sorani NER, Adyan | 74.06 | 80.62 | Micro F1 | **Lexicon** |
| Language ID | 99.16 | 99.02 | Accuracy | Source of the text |

## When to use it

- **Part of speech:** better than the joint model in both dialects, clearly so for Kurmanji.
- **Kurmanji NER:** no measurable difference.
- **Sorani NER:** not better than the joint model on human labels, and poor in absolute terms. Its lower score on Adyan does not mean that
  it is worse. That test set contains the errors that this model partly ignores.

## Limitations

- **Do not rely on its Sorani persons.** Precision on human labels is 16.12 (mean of three seeds). It still marks ordinary words such as گوتی ("said") and زیاتر ("more")
  as persons.
- **Kurmanji POS is still experimental.** About one word in six is wrong.
- **Doubt about labels comes from other models, not from people.** No Sorani speaker has reviewed it yet.
- Confidence values are not calibrated probabilities.
- Both NER corpora are news. Entities in other kinds of text were not tested.

Unlike the joint model, it labelled no punctuation as a Sorani entity in the evaluation.

## Intended use and licenses

As for the [joint model](model-card-kurdish-joint-v1.md#intended-use): research, teaching and assisted annotation with human review, not decisions
about people. The training data and its licenses are the same.
