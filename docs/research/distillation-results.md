# Distillation: results and discussion

Can four specialist models teach the joint model, and what happens to the errors that a teacher learned
from wrong labels? The rules were registered first ([protocol](distillation-protocol.md)). All scores are on
held-out data unless marked *development*. They come from the generated tables in
[`test.md`](results/distillation/test.md) and [`dev.md`](results/distillation/dev.md), and an automated test
checks that every score on this page occurs in the result files.

**These results are exploratory.** The old test scores were known when this study was designed. One set is
new to the project: Kurmanji POS by Morad et al., which no model had seen before the students were locked.

Each score is the mean of three seeds. The student always has the size and number of updates of the
joint model.

## Summary

| Question | Answer |
| --- | --- |
| D1. Do teachers help the joint model? | No. Three tasks do not change measurably. Kurmanji POS loses 4.31 points |
| D2. Do the teacher's errors pass to the student? | Yes. The student repeats more of its teacher's false persons (+11.03 points) |
| D3. Does weighting by the teacher's confidence prevent that? | No. The teacher is confident when it is wrong |
| D4. Does noise-aware training bring Sorani NER closer to human labels? | Yes, by about 2.7 points, to a level that is still poor. Kurmanji POS suffers as in D1 |
| D5. Do teachers help on sentences of *other* tasks? | Yes. Kurmanji POS gains 7.64 points over plain distillation, Sorani POS 0.66 |
| D6. Do both improvements combine? | Only half. The POS gains stay. The Sorani NER gain disappears once punctuation is set aside |

![All systems on held-out data](results/distillation/figures/students-test.png)

The first panel shows the registered scores. They include punctuation that some systems label as entities; see
[Scores, and a trap](#scores-and-a-trap).

## Teachers on their own task add nothing (D1)

| Data | Four teachers | No teacher | Difference | 95% interval | Holm p |
| --- | ---: | ---: | ---: | --- | ---: |
| Sorani NER (Adyan) | 80.17 | 80.64 | -0.47 | -1.00 to +0.15 | 0.3432 |
| Kurmanji NER | 84.21 | 84.49 | -0.29 | -0.91 to +0.32 | 0.3656 |
| Sorani POS | 93.94 | 93.81 | +0.13 | -0.03 to +0.30 | 0.3432 |
| Kurmanji POS (UD) | 75.11 | 79.42 | -4.31 | -4.74 to -3.87 | 0.0020 |
| Kurmanji POS (Morad) | 74.71 | 79.42 | -4.71 | -5.83 to -3.56 | 0.0020 |

This is no surprise for three tasks. Each teacher repeats 98.57% to 99.50% of the labels of these same
sentences ([teacher card](model-card-distillation-teachers.md)), so its output says little that the
labels do not.

We do not know why Kurmanji POS loses. All three seeds show it, and on development data the loss affects known and
unknown words alike. One ablation with a lower temperature lost less, but with one seed and 20 development sentences
this is a hint and not an explanation.

## Teachers on other sentences help (D5)

In the cross-task arm, each Kurdish sentence is also labelled by the teacher of the *other* task in its
dialect. The Kurmanji POS teacher then labels 6,223 news sentences, in addition to its own 119.

| Data | Cross-task | Four teachers | Difference | 95% interval | Holm p |
| --- | ---: | ---: | ---: | --- | ---: |
| Kurmanji POS (UD) | 82.75 | 75.11 | +7.64 | +6.90 to +8.38 | 0.0020 |
| Kurmanji POS (Morad) | 81.47 | 74.71 | +6.76 | +5.11 to +8.46 | 0.0020 |
| Sorani POS | 94.60 | 93.94 | +0.66 | +0.45 to +0.88 | 0.0020 |
| Kurmanji NER | 84.67 | 84.21 | +0.47 | -0.07 to +1.00 | 0.1872 |
| Sorani NER (Adyan) | 80.16 | 80.17 | -0.01 | -0.36 to +0.35 | 0.9644 |

- **The student passes its teacher.** The Kurmanji POS teacher itself reaches 79.99 on UD and 80.98 on Morad. The student
  reaches 82.75 and 81.47. The three separate Kurmanji POS models average 80.73 and 80.77.
- **This removes the known weakness of the joint model.** It lost 1.31 points to a separate model on Kurmanji POS. With
  cross-task teachers, one model beats the separate models on both POS tasks and stays within half a point on both NER
  tasks. We compare means here. The registered comparison is the one with plain distillation.
- **Unlabelled text should work too.** The teacher needs sentences, not labels. We did not test this, but it is the
  cheapest next step for Kurmanji POS.
- On Sorani POS, a linear model trained on the same data still scores higher (94.87).

## Wrong labels: an experiment with a known answer

On Sorani text nobody knows exactly which labels are wrong. So we damaged the human labels of the Kurmanji NER
*training* data in a known way and scored on the clean development labels. *Same words* means that a
word is wrong nearly every time, as after a dictionary lookup. *Random* means the same amount of damage at random places.

| Training | F1, same words | False persons repeated | F1, random |
| --- | ---: | ---: | ---: |
| Undamaged labels | 85.35 | 0.00 | 85.35 |
| Cross-entropy | 66.07 | 97.29 | 73.49 |
| Robust loss (generalized cross-entropy) | 59.06 | 0.00 | 64.65 |
| Teacher | 66.70 | 97.76 | 73.66 |
| Teacher, weighted by confidence | 66.35 | 97.88 | 73.52 |
| Trust weights | 75.38 | 69.61 | not run |
| Trust weights and referee | 81.42 | 25.68 | 83.01 |
| Trust, referee and robust loss | 81.35 | 21.79 | not run |

![Results after training on damaged labels](results/distillation/figures/controlled-noise.png)

*False persons repeated*: how often an ordinary word that was damaged into a person is called a person on
clean text.

- **A model learns dictionary errors as facts.** It repeats 97.29% of the false persons. The same amount of random damage
  adds none, because the correct uses of a word outvote the wrong ones.
- **Distillation does not filter them.** The teacher learned the same errors and is sure of them. Its confidence
  therefore carries no warning.
- **The robust loss is no remedy.** It stops the false persons, but it misses so many entities that its F1 is the lowest.
- **A second opinion helps.** Judges that never saw the damaged labels recover most of the loss.

The registered expectations held as far as we tested them; trust weights alone were not run under random damage. Random
damage is not harmless either: the model then misses 29.08% of all entity words, against 4.00% with undamaged labels.

This experiment is kinder than reality. The referee was trained on 100 clean sentences of the *same* language and
reaches 73.65 alone. For Sorani, the referee is a Kurmanji model that finds less than a third of the places.
We also did not compare with simply training on those 100 clean sentences afterwards.

## Sorani NER on human labels (D2, D3, D4)

### Errors pass from teacher to student

We took the words of AgaCKNER that the Sorani NER teacher labels wrongly and counted how often each system gives the same
wrong type. The joint model never met this teacher, but it learned from the same corpus, so it shares many errors anyway.
Only the difference is due to the teacher.

| System | All errors repeated | False persons repeated |
| --- | ---: | ---: |
| No teacher | 83.85 | 70.23 |
| Four teachers | 85.01 | 81.25 |
| Confidence-weighted | 83.91 | 78.55 |
| Noise-aware | 74.56 | 54.10 |
| Cross-task | 86.14 | 75.87 |
| Noise-aware and cross-task | 81.70 | 65.86 |

Plain distillation adds +1.15 points of all errors (interval +0.66 to +1.68) and +11.03 of the false persons (+9.81 to +12.29).
Confidence weighting takes back only 2.71 of these. Noise-aware training goes 16.12 points below the joint model.

### Scores, and a trap

Adyan has no punctuation, so nothing teaches the Sorani NER layer to ignore it. The completed study found that the joint
model labels thousands of commas and full stops as entities. We therefore scored every system a second time without
labels on punctuation, as the Studio does. **This check was added after the results were known.** The registered
scores stand beside it.

| System | Registered F1 | Punctuation labelled per run | F1 without punctuation |
| --- | ---: | ---: | ---: |
| Noise-aware | 33.43 | 6,507 | **37.00** |
| No teacher | 30.75 | 3,367 | 34.29 |
| Both NER tasks, no teacher | 34.07 | 13 | 34.10 |
| Noise-aware and cross-task | 33.85 | 0 | 33.85 |
| Confidence-weighted | 29.76 | 6,863 | 33.32 |
| Four teachers | 29.42 | 6,893 | 33.30 |
| Separate models | 33.03 | 4 | 33.04 |
| Cross-task | 32.92 | 0 | 32.92 |

- **Noise-aware training helps, with or without punctuation.** Registered: +2.68 against the joint model (interval +2.14 to +3.20, Holm p
  = 0.0040), but the interval that also resamples seeds includes zero (-0.13 to +6.18), because punctuation makes the joint
  model unstable. Without punctuation: +2.71, and seeds no longer matter much (+1.25 to +4.26). All three seeds agree. It is
  also 3.96 points above the separate models.
- **The combined model's gain was punctuation.** Registered: +3.09 (Holm p = 0.0024). Without punctuation: -0.44 (interval -0.95 to +0.07).
  The registered number is correct, but it does not mean that this model finds names better.
- **Why the combination loses the gain.** Trust weights apply to the labels of the NER sentences. They do not apply to what the Sorani
  NER teacher says about the POS sentences. Its errors return on that path. The noise-aware model no longer
  labels زیاتر ("more") as a person. The combined model does so about 101 times per run, like the joint model. This is a flaw in our design.
- **The teacher adds nothing here.** The noise-aware ablation without any distillation reaches 35.54, against 35.94 with it (seed 1729).
  The improvement comes from the trust weights and the referee.

### What it costs

The noise-aware model scores 6.49 points *lower* on Adyan's own test set (74.15). That was expected: that test set contains the
errors which the model learned to ignore. **Whoever tunes a system on Adyan would reject the one that agrees best with people.**

The real cost is Kurmanji POS, 5.77 points below the joint model. Most of it comes with plain distillation (D1), which already loses 4.31.
The remaining difference of 1.46 changes sign between seeds.

### Still not a usable Sorani NER system

37.00 is the best score of this project on human labels, and it is poor. Four of five predicted persons are wrong
(precision 19.54, recall 44.20). Places reach 55.92 F1, organizations 17.22.

## The combined model (D6)

| Data | Combined | No teacher | Difference | 95% interval | Holm p |
| --- | ---: | ---: | ---: | --- | ---: |
| Kurmanji POS (UD) | 82.72 | 79.42 | +3.30 | +2.68 to +3.91 | 0.0024 |
| Kurmanji POS (Morad) | 81.39 | 79.42 | +1.97 | +0.68 to +3.28 | 0.0088 |
| Sorani POS | 94.66 | 93.81 | +0.85 | +0.62 to +1.09 | 0.0024 |
| Kurmanji NER | 84.61 | 84.49 | +0.12 | -0.50 to +0.74 | 0.6972 |
| Sorani NER (Adyan) | 74.41 | 80.64 | -6.23 | -6.93 to -5.55 | 0.0024 |

We gave this arm three seeds after seeing development results, before any held-out score. The gain on Morad is the strongest single
result of the study, because that set was new. The interval that also resamples seeds excludes zero (+0.25 to +3.73).

This model is installed in the Studio as an experimental option ([model card](model-card-kurdish-distilled-v1.md)). It was chosen before the
held-out evaluation. For Sorani NER alone, the noise-aware model would be the better choice.

## Ablations

*One seed.* Development scores of the variants of plain distillation:

| Variant | Sorani NER (Adyan) | Kurmanji NER | Sorani POS | Kurmanji POS (UD) |
| --- | ---: | ---: | ---: | ---: |
| Temperature 2, half teacher (as registered) | 80.60 | 85.21 | 93.31 | 67.36 |
| Temperature 1 | 82.13 | 84.62 | 93.24 | 74.79 |
| Temperature 4 | 80.13 | 85.07 | 93.28 | 68.18 |
| Teacher only, no given labels | 80.40 | 84.54 | 93.42 | 71.90 |

The student learns about as well from the teachers alone as with the given labels. The temperature matters most for Kurmanji POS, but 20 sentences cannot
tell which value is best. We tuned nothing, so a tuned teacher weight or temperature might do better.

## Cost

| | Minutes | Weights |
| --- | ---: | ---: |
| Joint model | 28.9 | 1.1 GB |
| One student, teachers given | 31 | 1.1 GB |
| Four teachers | 61.9 | 4.4 GB, needed only once |
| Joint model, ten passes, no teacher | 90.6 | 1.1 GB |

A student answers as fast as the joint model: 32.9 against 32.7 ms per Sorani sentence on the CPU
([measurements](results/distillation/latency-cpu.json)).

**Longer training is a strong competitor.** Teachers and student together take as long as ten passes of the joint model without
teachers. On development data, those ten passes give more on Sorani NER (85.14) and Sorani POS (94.48) than any student, but only 68.60
on Kurmanji POS (one seed). Not every teacher earns its cost: the one for Kurmanji POS trains in 3.5 minutes, the one for Sorani
NER takes 34.4 and brings no gain.

## What this adds to the thesis

1. **A measured path of error propagation**: from a word list to a corpus, to a teacher, to a student. It holds in a controlled
   experiment with known errors and on human-labelled Sorani text.
2. **Confidence is not a filter for systematic label errors.** Judges with other training data are.
3. **A cheap gain for the task with the least data**: teachers that label the sentences of other tasks.
4. **Two warnings about evaluation.** A test set with the same errors as the training data ranks systems the wrong way round. And one unseen
   token type, punctuation, can create or hide a difference of three points.

## Limitations

- **Exploratory.** Only Morad is new, and it has 127 sentences. AgaCKNER has now been used in two studies, so further work needs another test set.
- **The punctuation analysis was added afterwards.** It changes how D6 reads and supports D4.
- **No Sorani speaker has checked the labels.** Trust values are automatic signals. The
  [review protocol](annotation-review-protocol.md) and its form are ready, but no review has been done.
- **One set of teachers, three seeds, no tuning.** Differences between teachers are not part of any interval.
- **One noise profile in the controlled experiment**, one language, and a referee better than the one Sorani has.
- **The rules know their problem.** We wrote them after seeing which kinds of words Adyan mislabels. On another corpus they may
  need other judges.
- **Morad uses other tagging conventions than UD.** Compare systems on it, not its absolute scores.

## What we would do next

*Update 2026-12-27:* items 1, 3, 4 and 5 were done in the [data-centric study](data-centric-results.md). Human labels helped far more than any method on this page.

1. Apply trust weights to the cross-task path as well, and test the result on human labels not used so far.
2. Have two Sorani speakers complete the review form. It measures how good the trust values are.
3. Evaluate on the new Sorani NER corpus by Karim (2026). It must be downloaded by hand; the code to check and convert it exists.
4. Let the Kurmanji POS teacher label more unlabelled Kurmanji text.
5. Combine cross-task teachers with a longer budget, chosen on development data.
