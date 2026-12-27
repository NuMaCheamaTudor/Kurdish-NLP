# Better data: results and discussion

The first two studies ended with the same weakness. The Sorani NER training corpus was labelled by a word list, and every model learned its errors. This study changes the data and
leaves the model alone. The rules were registered first ([protocol](data-centric-protocol.md)). Scores are on held-out data unless marked *development*. They come from the
generated tables ([held-out](results/datacentric/test.md)). A second, separately written program recomputed all 556 scores ([audit](results/datacentric/audit.json)).

Only the Karim test set is new to the project. The scores of earlier models on the other sets were known when this study was designed, so **comparisons there are exploratory**.

## Summary

| Question | Answer |
| --- | --- |
| C1. Do human Sorani labels beat automatic ones? | **Yes, by far.** F1 on independent human labels rises from 34.29 to 59.41 |
| C2. Which additions to the Sorani data help? | Self-labelled text, by 2.21 points on independent news. Copies do not. Part or all of the other gains is longer training |
| C3. Do new annotations and text help Kurmanji POS? | Yes on UD: +5.20 from annotations, +1.49 more from text. On the independent set only the text helps measurably |
| C4. Does the new shared model beat the earlier ones? | Yes on Sorani NER and Kurmanji POS. Kurmanji NER is unchanged |
| C5. Do trust weights help between tasks? | No. The teachers do help both POS tasks, without weights |
| C6. Do six passes beat three? | Barely: +0.24 on Sorani POS, for twice the time |
| C7. Can a parser learn from an LLM's labels? | Yes; see the [parser results](parsing-results.md) |
| C8. Do an LLM's labels help POS tagging? | No measurable effect |

## Sorani NER: the labels were the problem (C1)

![Sorani NER on human labels](results/datacentric/figures/sorani-ner.png)

| System | F1 | Precision | Recall |
| --- | ---: | ---: | ---: |
| Sorani NER v2, the default until now | 34.03 | 34.49 | 33.57 |
| Joint model (first study) | 34.29 | 33.17 | 35.47 |
| Noise-aware student (second study) | 37.00 | 35.70 | 38.38 |
| **New specialist** | **59.41** | 61.71 | 57.28 |
| New shared model | 57.67 | 62.05 | 53.88 |

AgaCKNER: 2,533 sentences of general news, labelled by two linguists who had nothing to do with the training data. Persons, places and organizations, without punctuation.

- **The gain over the joint model is 25.13 points** (95% interval +23.75 to +26.53). The interval that also resamples seeds says the same (+23.54 to +26.72).
- **The false persons are mostly gone.** Of the words that the joint model calls persons, 17.37% are persons. For the new model it is 67.74%, and it also finds more of them (68.87 against 41.79).
- **Everything the second study did against label noise gave 2.71 points. Replacing the labels gives nine times as much**, with the same encoder and settings.

On the new test set, from the same corpus as the training data, the specialist reaches 84.53 F1 on all 15 types. The earlier models reach 16.56 to 21.28 on its three common types. That
comparison is unfair to them: guidelines and texts are those of the new training data.

### What is still wrong

*Exploratory, added after the results* ([data](results/datacentric/posthoc.json)). Share of the human-labelled entities in AgaCKNER:

| Type | Entities | Correct | Wrong boundary | Wrong type | Missed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Person | 1,438 | 68.87 | 13.10 | 2.60 | 14.44 |
| Place | 2,717 | 66.64 | 12.51 | 4.40 | 14.61 |
| Organization | 1,951 | 35.69 | 14.42 | 6.34 | 36.08 |

The rest has both boundary and type wrong. Organizations stay hard: more are missed than found. The gap to the 84.53 on the model's own corpus also contains differences between two
annotation guidelines, which no model can close.

## Which additions help (C2)

| Comparison | AgaCKNER | Karim test, 15 types |
| --- | ---: | ---: |
| Automatic copies, against six passes without them | +0.14 | +0.24 |
| Adyan as a second task, against three passes | +4.12 | +0.12 |
| Kurmanji NER as a second task, against three passes (one seed) | +2.15 | +0.05 |
| Self-labelled Wikipedia text, against its base arm | +2.21 | +0.38 |

- **Copies with swapped entities add nothing** that a longer training does not. Both intervals include zero.
- **Adyan and Kurmanji: read the gain with care.** These arms make more updates than their baseline. Six passes over the human labels alone already give 57.06 on AgaCKNER, against 53.63 for three. In an unregistered
  check against those six passes, Adyan's gain shrinks to +0.69 (-0.12 to +1.47), and on Karim it becomes a loss of 0.88.
- **Wikipedia text helps on independent news** (+1.70 to +2.71). It also makes 39% more updates. On development data a control with as many updates came within 0.20 points of it, so there we gave the text no credit.
  We registered that control for development data only and did not open the held-out sets for it. How much of the 2.21 points is due to the text is therefore open.

### Development scores behind the choice

| Arm | Updates | Seeds | F1 |
| --- | ---: | ---: | ---: |
| Human labels, three passes | 2,133 | 3 | 82.98 |
| Human labels, six passes | 4,266 | 3 | 83.95 |
| Plus automatic copies | 3,819 | 3 | 84.38 |
| Plus automatic copies, four passes (control) | 5,092 | 3 | 84.63 |
| **Plus self-labelled Wikipedia text (selected)** | 5,325 | 3 | 84.83 |
| Human labels and Adyan as a second task | 3,474 | 3 | 83.47 |
| Human labels and Kurmanji NER as a second task | 3,363 | 1 | 82.86 |

## Kurmanji part of speech (C3, C8)

![Kurmanji POS](results/datacentric/figures/kurmanji-pos.png)

| Comparison | UD Kurmanji | Morad (127 sentences) |
| --- | ---: | ---: |
| New human annotations - earlier separate model | +5.20 | +0.52 |
| Self-labelled text with trust weights - new annotations | +1.49 | +1.27 |
| Trust weights - none | +0.04 | +0.20 |
| Selected arm - best earlier student | +4.67 | +1.09 |
| 2,000 Sorani sentences tagged by an LLM - none | +0.10 | +0.23 |

- **Three glossed narratives and 230 sentences of close varieties raise UD accuracy from 80.73 to 85.93.** On the independent set the gain is not measurable (interval -0.41 to +1.46).
- **Text helps on both sets**, and here longer training is not the reason. On development data, a control with as many updates stayed 2.20 points behind on UD (interval +0.32 to +3.98).
- **Bezeyni does not gain** (79.76 before, 78.33 after). It has 25 test sentences.
- **LLM labels for Sorani change nothing**, neither here nor for Sorani POS (+0.14, interval -0.09 to +0.37).

## One model for everything (C4, C5, C6)

![The shared models](results/datacentric/figures/unified.png)

The rule selected `unified-cross`: human labels, plus teachers that label the sentences of the other task.

| Data | New shared model | Joint model | Difference | Earlier student | Difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sorani NER, AgaCKNER | 57.67 | 34.29 | +23.39 | 33.85 | +23.83 |
| Kurmanji POS, UD | 87.52 | 79.42 | +8.10 | 82.72 | +4.80 |
| Kurmanji POS, Morad | 81.81 | 79.42 | +2.39 | 81.39 | +0.42 |
| Sorani POS | 94.66 | 93.81 | +0.86 | 94.66 | +0.01 |
| Kurmanji NER | 84.67 | 84.49 | +0.18 | 84.61 | +0.05 |

The first four differences to the joint model are reliable (Holm p below 0.01).

- **Teachers across tasks work again.** Against the same model without them: +1.14 on Sorani POS and +1.55 on Kurmanji UD, no measurable change on either NER task. This confirms the second study with other data and teachers.
- **Trust weights do not help here.** On AgaCKNER they cost 0.67 points (-1.09 to -0.25; with seeds -1.35 to +0.04). They were made for a teacher with systematic errors. The new teacher learned from people, so
  they mostly remove information. The size of the weight does not matter much either: 0.25, 0.5 and 1.0 gave 87.47, 87.31 and 87.31 on development data, no teacher 86.01 (one seed).
- **Six passes instead of three** give +0.24 on Sorani POS and nothing reliable elsewhere, for 128 instead of 63 minutes.
- **What sharing costs** (*exploratory*): against the best separate models, the shared model loses 1.74 points on AgaCKNER and 0.75 on Morad, gains 0.80 on Sorani POS, and is even on the rest.

**Our rule did not pick the best model for new text.** The two shared models with Wikipedia text reach 60.45 and 60.99 on AgaCKNER, the best scores of all. On development data they were at most 0.23 points ahead, less than the
margin of 0.3 that favours the simpler model. That development set comes from the training corpus and does not show how well a model transfers. We keep the registered choice. A next study should select on text from another source.

## What we expected

| Expectation, written before the runs | Outcome |
| --- | --- |
| 1. Clear gain on AgaCKNER, mostly in precision of persons | Held |
| 2. Copies add little beyond the additional updates | Held |
| 3. Adyan as a second task does not help on human labels | **Did not hold as registered** (+4.12). The gain mostly vanishes against equally long training |
| 4. New annotations help less on UD than on narratives | Held: +5.20 on UD; on the development narrative 83.83 before, 95.77 after |
| 5. Trust weights matter less than before | Held. They even cost a little |
| Darbest: no gain on Sorani POS, little change for Kurmanji | Held |

## In the Studio

- **Sorani NER v3 is the new default.** It met the registered condition: +25.38 on AgaCKNER over v2 (with seeds +23.88 to +26.94), and not worse on Karim. v2 stays as an option and as the fallback. The entity types differ:
  v3 marks countries as GEO and has no type for positions, but knows dates, money and phone numbers.
- **The unified model is an experimental option.** Nothing was registered about defaults for its other tasks.
- Both are the runs with seed 1729, fixed in advance: [Sorani NER v3](model-card-sorani-ner-v3.md), [unified model](model-card-kurdish-unified-v2.md).

*Update 2026-12-28:* the unified model is now the default for Kurmanji parts of speech, and only for them. This was **decided after the evaluation**, with the scores above in view. It is not an outcome of the registered
protocol, and no score on this page changed. Reasons and counter-arguments are in the [model card](model-card-kurdish-unified-v2.md#why-it-is-the-default-for-kurmanji-parts-of-speech).

## What this adds to the thesis

1. **For Sorani NER, label quality mattered far more than method.** 11,263 human-labelled sentences beat every technique that we tried on 6,223 automatically labelled ones.
2. **A test set with the errors of the training data hides them.** The old models score above 80 on Adyan's own test set and 34 on human labels.
3. **Always compare with equally long training.** Doubling the passes gave 3.43 points on AgaCKNER. Without that control we would have credited copies and Adyan with gains they do not have.
4. **Unlabelled text is a cheap help** for the task with the fewest labels. For Sorani NER it seems to help on text from another source, but part of that may be longer training.

## Limitations

- **Exploratory on known sets.** AgaCKNER has now served three studies. It was never used for training or for a choice.
- **Label noise remains.** Repeated passages in Karim disagree on 7.0% of their words. Part of its text was written by an LLM, and the file does not say which.
- **Karim is not balanced.** Sports and attack reports are common. Its data contain phone numbers and thanks to named people; the model marks such text.
- **The Kurmanji sets are small**, and the new narrative tags were derived from glosses by rules. No speaker has checked them.
- **No tuning, three seeds.** Arms that fell more than one point behind have one seed.
- **One code change during the study.** `tasks.py` got the definition of the Darbest task after the first 16 runs. Nothing that those runs use was changed.
- **No Sorani speaker has reviewed our models' output.** The [review form](annotation-review-protocol.md) is still open.

## Cost

| Model | Minutes on an M1 Pro |
| --- | ---: |
| Sorani NER v3 | 32 |
| Its three teachers | 66 |
| Shared model without teachers | 40 |
| Shared model with cross-task teachers, teachers given | 45 |
| Shared model with text, three and six passes | 63 and 128 |

## What we would do next

1. Select on a development set from another source than the training corpus. A few hundred new sentences would do.
2. Score the update controls and the text arms on a new test set. That would settle how much the Wikipedia text gives.
3. Add the CKL corpus for Sorani POS once its authors grant access.
4. Label organizations. They are the largest remaining gap.
