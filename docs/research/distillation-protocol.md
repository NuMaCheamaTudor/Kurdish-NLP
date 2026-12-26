# Evaluation protocol: distillation-v1

Written 2026-12-25, before any distilled student was trained. This is a new study. It does not extend
or change the [completed one](evaluation-protocol.md). Later changes go to the amendment log at the end.

**Status of the results: exploratory.** The test scores of the completed study are known. They showed
that Sorani NER is poor on human labels, and that is why this study exists. No test score is used
to choose a setting here, but comparisons on the old test sets cannot count as confirmation. The one
exception is the Kurmanji POS gold set described below, on which no model of this project has predicted.

## Questions

- **D1.** Does a student with specialist teachers score higher than the same joint model without them?
- **D2.** Do the errors of the Sorani NER teacher pass to the student?
- **D3.** Does weighting the teacher by its calibrated confidence reduce that?
- **D4.** Does noise-aware training bring Sorani NER closer to human labels, and what does it cost on
  the other tasks?
- **D5.** Do teachers help on sentences of *other* tasks, which they were not trained on?

## Teachers

Candidates are the finished specialists of the completed study that were trained on exactly the joint
model's records: three seeds with three passes, and one run with ten. The rule was written into
`configs/distillation/teachers-v1.json` before the candidates were compared: the best development score
wins; if the paired interval against the best includes zero, the lowest calibrated development loss
among the tied candidates decides, because distillation transfers probabilities, not decisions.

| Task | Teacher | Passes | Development score | Temperature |
| --- | --- | ---: | ---: | ---: |
| Sorani NER | `single-ckb-ner-10-passes-s1729` | 10 | 85.70 | 1.55 |
| Sorani POS | `single-ckb-pos-10-passes-s1729` | 10 | 94.37 | 1.65 |
| Kurmanji NER | `single-kmr-ner-s7` | 3 | 85.68 | 1.25 |
| Kurmanji POS | `pos-donors-kmr-s1729` | 3 | 80.46 | 1.65 |

Hashes and label sets are pinned in `configs/distillation/teachers-v1.lock.json`. The released Sorani NER v2
model is not a candidate. It saw 2.8 times more records than the student, and its transition-based
parser gives no probability per word and label.

A better score on Adyan does not mean a more reliable teacher. The Sorani NER teacher repeats 99.5% of its
training labels, wrong ones included. It is chosen because it is the best model of *those* labels. D2 to D4
ask what follows from that.

## Student

The student is the `joint` arm of the completed study: the same encoder, heads, records, batch plan, number
of updates, learning rates and seeds. Only the training targets differ. With all distillation
weights at zero the code repeats the joint model's updates bit for bit (tested).

Loss per word, averaged over the words of a batch:

- **Supervised:** cross-entropy with the given label, weight 1 - w.
- **Teacher:** T² KL(teacher ‖ student), both softened with T, weight w.

T = 2 and w = 0.5 are common defaults. They were not tuned. Teachers predict whole words. Their output is
stored per word and record, so different subword windows cannot shift it. Persian and Turkish sentences
are taught by the Kurmanji POS teacher, which was trained on them and shares the label set. Language ID has
no teacher.

| Arm | Difference |
| --- | --- |
| A `single-*`, `pos-donors-kmr` | Independent specialists (finished runs) |
| B `joint` | No teacher (finished runs) |
| C `kd` | Four teachers |
| D `kd-confidence` | w is multiplied by the teacher's calibrated probability for its own label |
| E `kd-noise-aware` | D, and each Sorani NER label counts only as far as it can be trusted |
| F `kd-cross-task` | C, and each Kurdish sentence is also labelled by the other task's teacher, weight 0.5 |

A to F use seeds 1729, 42 and 7. All students share one set of teachers, so differences between
teachers are not part of the variation between seeds.

### Trust in Sorani NER labels (arm E)

Two teachers never saw Adyan: Sorani POS (expert-corrected labels) and Kurmanji NER (human labels). They
label the Adyan training sentences. The Kurmanji teacher reads each sentence twice, as written and in
Latin letters with capitals, and the two outputs are averaged. For every word form, averaged over all its uses:

1. A label loses the probability that the Kurmanji teacher gives to a *different* entity group (person,
   place, organization). Its "no entity" does not count against a label. It finds only about a
   quarter of Adyan's place names, so its silence means little.
2. A person label is multiplied by the probability that the word is a noun.

The result, between 0 and 1, multiplies both loss terms of that word. The remaining weight goes to a third
term: KL divergence to the Kurmanji teacher over {no entity or other, person, place, organization}. The student's
probability of a group is the sum over its labels. **No label is replaced or corrected.** All these
signals are automatic. None is a human judgement about Adyan.

*A rejected alternative.* We first fitted a logistic regression that predicts Adyan's label group from the
same evidence. It gave زیاتر ("more") full trust as a person. Adyan labels adjectives as persons so
regularly that the model learned this rule from the errors themselves. The fixed rules above
contain nothing learned from the suspected labels.

*What informed the design.* The corpus audit in the [dataset cards](datasets.md) compared Adyan with
AgaCKNER and named frequent false persons. We knew these examples when we wrote the rules. No word
list enters the method, and no model output on AgaCKNER was used.

## Controlled experiment: noise with a known answer

On real Sorani text we cannot know which labels are wrong. So we damage the human labels of the
Kurmanji NER *training* data in a known way, train on them, and score on the clean human development
labels. The amounts follow the audit of Adyan: 22% of person words are ordinary words, 16% are other
entities, and 64.5% of organization, 22.9% of place and 2.7% of person words lose their label.

- **systematic**: the same word forms are wrong in 95% of their uses, as after dictionary matching;
- **random**: the same amount of damage at unrelated positions.

The student is the Kurmanji NER specialist (three passes). Its teacher is a model trained on the *damaged*
labels. The referee is a clean but weak model, trained on 100 sentences (73.65 on development data). Arms:
cross-entropy (`ce`), generalized cross-entropy with q = 0.7 (`gce`), distillation (`kd`), confidence
weighting (`kd-confidence`), trust without and with the referee term (`trust`, `trust-referee`), and the
latter with generalized cross-entropy (`trust-referee-gce`).

Measured on development data: F1, and the *propagation rate*: how often a word that was damaged in
training gets the same wrong label again.

**This experiment decides one thing.** Arm E uses the best of `trust`, `trust-referee` and
`trust-referee-gce` under systematic noise, by mean clean development F1 over three seeds. If the
difference to a simpler variant is below 0.3 points, the simpler one is used. The configuration file holds
`trust-referee` until then.

*Expectations, written before the runs.* (1) Under systematic noise, `kd` and `kd-confidence` repeat the
errors as often as `ce`, because the teacher is confidently wrong. (2) Under random noise, all
methods make fewer of these errors. (3) `trust` lowers the propagation rate in both cases.

## Ablations

Seed 1729, development data and, after the lock, AgaCKNER. They describe sensitivity and replace no arm.
T = 1; T = 4; no gold labels (`kd-only`); trust and referee without any distillation
(`noise-aware-without-kd`); and arms E and F combined (`kd-noise-aware-cross-task`).

## Data

Training and development records are those of the completed study. AgaCKNER is never used for training or for a
choice. Held-out data, opened only for runs in the committed lock and once per run:

| Set | Task | Status |
| --- | --- | --- |
| Four test sets of the completed study | all | Scores of A and B known: exploratory |
| AgaCKNER, 2,533 sentences | Sorani NER, human labels | Scores of A and B known: exploratory |
| Morad et al. (2024), 127 sentences, 2,051 words | Kurmanji POS, human labels | **Never predicted on: independent** |

The Morad set (CC BY-SA 4.0) splits izafe and case endings from their words. They are joined again and the stem's
tag is kept. Detached izafe particles are masked, and 9 of 136 sentences whose tokens do not match
their own text are left out. No sentence overlaps our training text. Some tagging conventions differ from UD, so its
absolute scores are not comparable with UD scores. Differences between our models are.

*Searched and not available.* A new human-labelled Sorani NER corpus exists (10.17632/8xvxmpwrv6.1, CC BY 4.0,
420,896 tokens, published September 2026). Its server requires a browser check that we do not bypass, and
we found no other official copy. `kurdish_nlp.distillation.gold` checks and converts the file if someone
downloads it by hand. An unstated part of it is LLM-generated text reviewed by native speakers.

## Analysis

Metrics, decoding and bootstrap are those of the completed study. Every comparison is paired by sentence and averages
the seeds; an interval that also resamples seeds is reported beside it. Registered comparisons:

| Question | Comparison | Data |
| --- | --- | --- |
| D1 | C - B | four test sets, Morad |
| D3 | D - C | four test sets, AgaCKNER |
| D4 | E - B, E - C | AgaCKNER; four test sets for the cost |
| D5 | F - C | Kurmanji POS (UD), Morad; the other test sets for the cost |

Holm correction covers the comparisons of one question. For D2: how many words the student labels wrongly on
AgaCKNER in the same way as its teacher, against the joint model that never saw this teacher.

E is expected to score *lower* on Adyan's own test set, because that set contains the errors
it learns to ignore. This is not a failure by itself. It is a gain only if the human labels agree better.

Also reported: training time including the teachers, storage, latency, and the ten-pass joint model,
which spends the teachers' budget on longer training instead.

Every score is computed a second time by the independent audit code.

## Known threats to validity

- All arms were designed after the results of the completed study were known.
- The Kurmanji teacher is weak on Sorani, and its two readings are not independent.
- The trust rules lower the weight of some real names, for example بایدن ("Biden").
- The controlled experiment uses Kurmanji, one noise profile and a referee of known quality. The 100 sentences of
  the referee are part of the damaged pool.
- Adyan's development and test labels contain the same errors as its training labels, so no development
  score can show that Sorani NER improved.

## Amendment log

- **2026-12-25, before any student was trained to the end.** D2 needs the errors of the Sorani NER teacher
  itself, but the two ten-pass teachers have no held-out results. After the selection lock they are
  scored once on the test set of their task, the Sorani NER teacher also on AgaCKNER. Nothing is chosen from these
  scores. D2 is measured as the share of the teacher's wrong words on AgaCKNER to which a system gives
  the same wrong type.
- **2026-12-25, after the first controlled run (`sys-ce`, no teacher).** Definition of a damaged word made exact. The
  damage leaves about 5% of a word's uses intact, and some of these were then relabelled as persons. So
  *Hewlêrê* counted as a word of the wrong type, although training shows it as unlabelled in 95% of its uses. A word now belongs to
  the damage that hit more than half of its uses. The training data and the rule for choosing arm E
  are unchanged. Random damage has no typical words, so its arms are judged on all words.
- **2026-12-25, after the controlled runs, before any main arm.** The rule for arm E was applied. Mean clean F1 over three
  seeds: `trust` 75.38, `trust-referee` 81.42, `trust-referee-gce` 81.35. Arm E uses `trust-referee`, as
  the configuration file already did.
- **2026-12-25, after eleven of twelve main students, before any held-out score and before any result of the
  combined run.** On development data, arm E changes Sorani NER and arm F helps Kurmanji POS. Their combination
  `kd-noise-aware-cross-task` was planned as an ablation with one seed. It becomes arm **G** with three seeds
  (`configs/distillation/combined-v1.json`, same settings) and is evaluated like the other arms. New question **D6**: does G
  keep both effects? Comparisons, Holm-corrected together: G - B on AgaCKNER, the four test sets and Morad.
  This was decided from development data, so it is a weaker test than D1 to D5.
- **Same date. Model for the Studio.** Arm G, seed 1729, whatever its held-out scores are. The seed is the one used for the
  joint model. The export is marked as experimental, and the existing models stay the default.
- **2026-12-26, after the held-out evaluation. Post hoc.** The completed study had found that the joint model labels
  punctuation as Sorani entities. `kurdish_nlp.distillation.posthoc` therefore scores all systems on AgaCKNER again
  without labels on punctuation, as the Studio does. The registered scores and tests are unchanged and reported first. The analysis
  matters for the reading of D6: without punctuation, G is not better than B on AgaCKNER.
