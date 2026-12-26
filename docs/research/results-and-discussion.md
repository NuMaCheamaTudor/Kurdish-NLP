# Results and discussion

All scores are on held-out test data unless marked *development*. They come from the generated
tables in [`results/test.md`](results/test.md) and [`results/dev.md`](results/dev.md). An automated
test checks that every score on this page occurs in those result files. The rules were fixed
before the first test prediction ([protocol](evaluation-protocol.md)). The training data, model
and statistics are described in the [methodology](methodology.md).

Each neural score is the mean of three training runs with different seeds. NER scores are
micro F1 over exact entities, POS and language ID scores are accuracy.

## Summary

| Question | Answer |
| --- | --- |
| RQ1. Can one model replace separate ones? | Yes for both NER tasks and Sorani POS: no measurable loss. On Kurmanji POS it loses 1.31 points, and longer training seems to make this worse |
| RQ2. Does Sorani POS data help Kurmanji POS? | Little. Persian and Turkish data help far more, and adding Sorani to them does not help |
| RQ3. Does the Sorani NER encoder help Kurmanji NER? | No. It hurts, most of all with little Kurmanji data (-7.98 points with 100 sentences) |
| RQ4. Does romanizing Sorani help transfer? | No effect found (-0.41, interval -0.87 to +0.05) |
| RQ5. How good is Sorani NER by human judgement? | Poor: 27.03 to 34.26 F1, against 80.28 to 87.41 on the corpus's own labels |

The last answer matters most. It limits what every Sorani NER score in this project can mean.

## One model or several (RQ1)

| Task | Joint | Separate | Difference | 95% interval | Holm p |
| --- | ---: | ---: | ---: | --- | ---: |
| Sorani NER | 80.64 | 80.62 | +0.03 | -0.36 to +0.42 | 1.0000 |
| Kurmanji NER | 84.49 | 84.86 | -0.37 | -1.02 to +0.33 | 0.8592 |
| Sorani POS | 93.81 | 93.86 | -0.05 | -0.24 to +0.14 | 1.0000 |
| Kurmanji POS (UD) | 79.42 | 80.73 | -1.31 | -1.94 to -0.66 | 0.0016 |

![Joint model minus separate model](results/figures/joint-vs-single-test.png)

One encoder serves both dialects, both scripts and all tasks. For three tasks the interval
includes zero and stays within about one point. This is not proof that the models are equal. It
bounds the likely loss.

The loss on Kurmanji POS is statistically clear for the models we trained: all three seeds
show it. If the choice of seeds is also resampled, the interval widens to -2.66 to +0.20. A
new training run could therefore show a smaller loss or none.

On no task did the joint model measurably beat a separate one. The practical gain is one set of
weights instead of four, not higher accuracy.

**Language identification** does not need the encoder. The joint model reaches 98.99. TF-IDF with
logistic regression reaches 99.70 and fastText 99.53. Those two were trained on far more data
than the 400 examples per class that the joint model saw.

## Kurmanji POS with almost no training data (RQ2, RQ4)

![Kurmanji POS by training data](results/figures/kurmanji-pos-arms-test.png)

Only 119 Kurmanji training sentences exist, all from Bezeyni, a small spoken variety.

| Training data | UD Kurmanji | Bezeyni |
| --- | ---: | ---: |
| Kurmanji (Bezeyni) only | 55.43 | 81.43 |
| + Sorani | 58.62 | 81.43 |
| Persian + Turkish, no Kurmanji | 78.71 | 48.57 |
| Persian + Turkish + Kurmanji | 80.73 | 79.76 |
| Persian + Turkish + Kurmanji + Sorani | 80.00 | 79.29 |

- **Related languages with the same tag set carry the task.** Persian and Turkish alone give 78.71
  without one Kurmanji example. The linear baseline, trained on the Kurmanji sentences, reaches 43.97.
- **Sorani adds little,** although it is the closest relative. Added to the two donors it changes
  the score by -0.73 (interval -1.10 to -0.38). This does not show that Sorani is a poor donor.
  Its corpus has eight coarse tags of its own, so it trains a separate output layer. Language
  and tag set cannot be told apart here.
- **Romanizing Sorani** makes no measurable difference (-0.41, interval -0.87 to +0.05).
- **Bezeyni needs its own data.** Without it, accuracy is 48.57. The Bezeyni test set has only 25
  sentences, so small differences in that column mean nothing.

## Transfer from Sorani NER to Kurmanji NER (RQ3)

![Kurmanji NER learning curve](results/figures/kurmanji-ner-learning-curve-test.png)

| Kurmanji sentences | From XLM-R | From Sorani NER v2 | Difference | 95% interval |
| ---: | ---: | ---: | ---: | --- |
| 100 | 72.14 | 64.16 | -7.98 | -9.42 to -6.55 |
| 500 | 78.98 | 76.58 | -2.39 | -3.42 to -1.34 |
| 2,000 | 82.85 | 82.05 | -0.81 | -1.59 to -0.03 |
| 6,223 | 84.86 | 84.51 | -0.34 | -1.06 to +0.35 |

We expected the opposite. A model that already knows entities in one dialect should help the
other, most of all when data is scarce. Instead it hurts, and the damage fades as Kurmanji data
grows. On development data with 100 sentences, the transferred model adds more spurious
entities and gives more wrong types ([error table](results/errors-dev.md)).

A likely reason is what the encoder learned. The Sorani corpus was labelled by dictionary
lookup, so the encoder was rewarded for recognizing listed words rather than for using context.
This study does not prove that cause. The test would be the same experiment with a Sorani
encoder trained on human labels, for which there is not enough data yet.

100 Kurmanji sentences and a general multilingual encoder already reach 72.14. That is close
to a linear model trained on all 6,223 sentences (74.82).

## Neural models and simple baselines

| Task | Best separate or joint model | Lexicon | Linear | CRF |
| --- | ---: | ---: | ---: | ---: |
| Sorani NER | 80.64 | 82.40 | 83.48 | 81.74 |
| Kurmanji NER | 84.86 | 69.22 | 74.82 | 76.83 |
| Sorani POS | 93.86 | 93.39 | 94.87 | 94.16 |
| Kurmanji POS (UD) | 80.73 | 41.47 | 43.97 | 40.64 |

With equal training data, neural models win clearly on Kurmanji and lose to a linear model on
Sorani. Two things explain the difference.

**The Sorani NER test hardly asks for generalization.** Of its 7,024 entities, 622 do not occur in
the training data. In Kurmanji it is 703 of 2,394. New names are where the neural model is
better:

| Recall on | Separate neural model | Linear | CRF |
| --- | ---: | ---: | ---: |
| known Kurmanji names | 90.40 | 87.88 | 85.27 |
| new Kurmanji names | 72.83 | 33.57 | 45.38 |
| known Sorani names | 86.03 | 86.14 | 82.36 |
| new Sorani names | 20.69 | 10.93 | 19.77 |

Low recall on new Sorani names is partly a property of the labels: a name that is missing from the
dictionary is also missing from the corpus labels.

**Three passes over the data were too few for Sorani,** as the next section shows.

## How much training is enough

*Development data, seed 1729, exploratory.* After the development scores were known, we repeated five
models with ten passes over the data instead of three. The runs were registered before they started, are
not used on test data, and change none of the results above.

| Task | Separate, 3 | Separate, 10 | Joint, 3 | Joint, 10 | Joint minus separate at 10 |
| --- | ---: | ---: | ---: | ---: | --- |
| Sorani NER | 81.63 | 85.70 | 81.46 | 85.14 | -0.55 (-1.16 to +0.03) |
| Kurmanji NER | 85.56 | 85.72 | 84.71 | 84.93 | -0.79 (-1.88 to +0.35) |
| Sorani POS | 93.27 | 94.37 | 93.14 | 94.48 | +0.11 (-0.22 to +0.45) |
| Kurmanji POS (UD) | 81.40 | 82.64 | 75.62 | 68.60 | -14.05 (-20.00 to -7.11) |

- **Sorani was undertrained, Kurmanji NER was not.** With ten passes the Sorani models gain 4.06 (NER)
  and 1.10 points (POS). They then match the linear baseline but do not beat it: +0.60 (interval -0.19 to
  +1.36) and +0.18 (interval -0.22 to +0.59). So the budget explains most of their deficit in the
  registered comparison, and the main point stands: on these labels a neural network has no clear advantage.
- **The answer to RQ1 holds for three tasks.** With ten passes, all three intervals still include zero.
- **Kurmanji POS gets worse in the joint model.** It drops while the separate model does not. The loss on
  the 119 Kurmanji training sentences falls to almost zero, which suggests memorization. Treat the size
  of the drop with caution: it rests on one seed and on 20 sentences with 242 words. With three passes, this
  development set also showed a larger gap than the test set did.

A longer budget should be chosen on development data in a new study, not adopted here after the fact.

## What matters inside the joint model

*Development data, one seed, exploratory.* Each variant changes one thing in the joint model. These
runs were made before the test evaluation and influenced no choice.

| Change | Sorani NER | Kurmanji NER | Sorani POS | Kurmanji POS (UD) |
| --- | ---: | ---: | ---: | ---: |
| Learned task weights | +0.12 | -0.40 | -0.07 | -1.24 |
| Equal number of batches per task | -5.46 | -0.84 | -0.44 | -0.83 |
| No language identification | +0.45 | +0.67 | +0.09 | -2.48 |

Only one of these differences is clearly larger than the noise on NER: equal batches take training time
away from Sorani NER, which then loses 5.46 points (interval -6.23 to -4.69). The amount of training per
task matters more than how the losses are weighted.

## Cost

| | Joint model | Four separate models |
| --- | --- | --- |
| Weights | 1.1 GB | 4.4 GB |
| Training updates | 4,806, including language ID | 4,281 |
| Training time, seed 1729 | 29 minutes | 26 minutes |
| Time per Sorani sentence, CPU | about 32 ms | about 33 ms |

The joint model saves storage and memory, not time. Training still needs every task's own examples, and
one sentence passes through the same encoder either way. Times are medians over 100 development
sentences of 29 words on average, one at a time, on the laptop described in the
[methodology](methodology.md#hardware-and-software). Kurmanji sentences of the same length take about
24 ms, because they split into fewer subwords ([measurements](results/latency-cpu.json)).

## Sorani NER judged by people (RQ5)

![Sorani NER on lexicon labels and on human labels](results/figures/sorani-ner-external-test.png)

Adyan, the Sorani training corpus, was labelled automatically. AgaCKNER was labelled by two
linguists. We scored every Sorani NER system on both, on the three types they share: persons,
places and organizations.

| System | Adyan test | AgaCKNER | 95% interval |
| --- | ---: | ---: | --- |
| Sorani NER v2 | 87.41 | 33.99 | 32.61 to 35.42 |
| Linear, all data | 86.32 | 32.64 | 31.30 to 34.07 |
| Lexicon, all data | 84.62 | 33.70 | 32.30 to 35.16 |
| Separate model, seed 1729 | 80.72 | 32.89 | 31.58 to 34.29 |
| Joint model, seed 1729 | 80.68 | 33.42 | 32.18 to 34.75 |

**A better score on Adyan does not mean a better system.** Scores on Adyan range from 80.28 to
87.41. On human labels, 13 of the 14 systems lie between 30.61 and 34.26. The lowest system
on Adyan is the highest on human labels. A dictionary lookup and a neural model of 278 million
parameters perform alike.

**The errors come from the training labels.** For each word that a system wrongly gave a type, we
looked up how the training corpus labels that word. For Sorani NER v2, 87.6% of these words carry
the same wrong type in the training data. For the separate models it is 73.8% to 76.4%. This analysis
was registered before any system had predicted on AgaCKNER.

**Persons are the main problem.** Sorani NER v2 reaches a precision of 15.56 and a recall of 34.42 on
persons, against an F1 of 55.76 on places. Its most frequent false persons are کوردستان
("Kurdistan", 327 times), گوتی ("said", 115) and زیاتر ("more", 101). The
[label analysis](datasets.md#sorani-ner-v20-adyan) shows the same words mislabelled in Adyan.
Organizations are mostly missed (recall 6.51). This fits the same analysis: Adyan leaves most of
their words unlabelled.

**Not all of the gap is label error.** The two corpora follow different guidelines, for example on
where an entity ends and whether Kurdistan is a place or an organization. They also cover different
news. Even when types are ignored, Sorani NER v2 reaches only 36.75. We cannot say how
much each cause contributes.

**One defect belongs to the joint model.** Adyan contains no punctuation. The joint encoder learns about
punctuation from the other tasks, but nothing teaches the Sorani NER layer to ignore it. The three
joint runs labelled 2,380 to 5,312 punctuation marks as entities; no other system labelled more
than 38. This explains the outlier, seed 42 with 27.03. Without these labels it would score 34.05. We found this
after seeing the results, so the registered scores stand. The Studio removes such labels.

## What the study contributes

1. **Evidence that silver labels limit Sorani NER.** Systems from a dictionary lookup to a
   fine-tuned transformer reach the same low score on human labels, and most of their false entities
   can be traced to the training corpus. A benchmark on that corpus's own test set hides this.
2. **A word-level audit of Adyan** that finds a systematic error in its person labels and can be
   repeated for other automatically labelled corpora.
3. **A negative transfer result.** An encoder trained on silver Sorani NER hurts Kurmanji NER at small
   data sizes.
4. **A controlled comparison** of one joint model with separate models for NER, POS and language ID in
   two Kurdish dialects, with baselines, three seeds and rules fixed in advance.
5. **Open, checkable software**: pinned corpora, a gate that blocks early test access, an independent
   recomputation of every score, and a local web app.

We make no claim to be first; the [literature review](literature-review.md) was not exhaustive.

## Limitations

- **Sorani NER scores on Adyan are not accuracy.** They measure agreement with automatic labels.
- **Dialect, script and corpus are confounded.** Sorani and Kurmanji differ here in alphabet, source,
  label set and label quality at once. No difference between them can be put down to dialect alone.
- **Few seeds, small sets.** Three seeds describe the variation between runs but cannot measure it well.
  The Kurmanji POS development set has 389 tokens, and the Bezeyni test set 25 sentences.
- **One encoder, one learning rate, a short training budget, frozen word embeddings.** The learning rate was chosen
  on Kurmanji NER only. Larger or Kurdish-specific encoders were
  not tried.
- **Possible overlap.** The NER and Sorani POS corpora do not say which article a sentence is from. Near
  duplicates were removed, but parts of one article may be in both training and test data.
- **Read by machine, not by a native speaker.** The word-level findings about Adyan should be confirmed
  by a Sorani speaker before publication.
- **Hardware.** All runs used one Apple laptop. The code path for NVIDIA GPUs has not been run.

## What we would do next

A follow-up study has since tested teachers and noise-aware training on this joint model. It answers part of points 1 and
3 without new annotation: see [distillation results](distillation-results.md).

1. Correct or replace Adyan's person labels, then repeat RQ3 and RQ5.
2. Train on human-labelled Sorani news, with a new test set, because AgaCKNER serves as the test set here.
3. Annotate Kurmanji training sentences for POS. 119 sentences are too few.
4. Add punctuation to the Sorani NER training data.
