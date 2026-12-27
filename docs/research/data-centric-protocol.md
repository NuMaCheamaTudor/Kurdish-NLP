# Evaluation protocol: data-centric-v1

Written 2026-12-26, before any model of this study was trained. This is a third study. It changes nothing in the
[first](evaluation-protocol.md) or the [second](distillation-protocol.md). Later changes go to the amendment log at the end.

**Status of the results.** The earlier studies published their scores on AgaCKNER, UD Kurmanji, KuNER, Kurdish_POS and the Morad set.
We know them, so comparisons on these sets are exploratory. No held-out score is used to choose a setting here.
The test part of the Karim corpus is new: no model of this project has predicted on it.

## Questions

- **C1.** Does a Sorani NER model trained on human labels agree better with human labels than the models trained on Adyan?
- **C2.** Which additions to the Sorani training data help: automatic copies, the silver corpus Adyan, human-labelled Kurmanji, or
  unlabelled text with labels from our own model?
- **C3.** Do new human annotations of close varieties, and labels from our own models on unseen text, improve Kurmanji POS?
- **C4.** Does a shared model with better data and teachers beat the earlier joint and distilled models?
- **C5.** On the cross-task path, does weighting by trust beat plain distillation? The second study left this open: there the path carried
  the errors of the Sorani NER teacher back into the student.
- **C6.** What does twice the training budget add?

## Data

| Release | Role here | Labels |
| --- | --- | --- |
| `sorani-ner-karim-v1.0` | Sorani NER: 11,263 training, 1,370 development, 1,396 test sentences | Human, 15 types |
| same, `copy_of` records | 8,910 more training records | Automatic copies with swapped entities |
| `sorani-ner-v2.0` (Adyan) | Extra head in one arm, 6,223 records | Lexicon |
| `kurmanji-pos-glossed-v1.0` | Two narratives for training, one (130 sentences) for development | UPOS derived from human glosses |
| `ud-relatives-v1.0` | 230 training sentences of Mukri Sorani and Zazaki | Human UD |
| `kurmanji-text-v1.0`, `sorani-text-v1.0` | 8,000 Wikipedia sentences each | None |
| Releases of the first study | Unchanged | see the [dataset cards](datasets.md) |

- Karim's test and development parts hold original sentences only. A copy enters training only if its original is there and it does not
  overlap a held-out sentence. Sentences seen by earlier models or labelled in two ways by the authors can only be training data.
- New training text is screened against every development and test set of its language, including AgaCKNER and Morad.
  A Wikipedia article is dropped completely if one of its sentences touches held-out text.
- **AgaCKNER stays evaluation-only.** No text or label of it is used for training, for a mapping or for a choice.
- KurCorpus 2B was planned as the source of unlabelled text. We rejected it before any training. It contains no Latin-script line at all, and
  most of it reads like line-wrapped, machine-translated English (see the dataset cards).
- **Spelling.** 17% of Karim's words write ە as heh with a non-joiner, which the tokenizer cuts in two. New models read all Sorani input through
  `corpora/orthography.py`, in training and in use. The releases keep the published text.

## Models

Encoder, frozen embeddings, optimizer, learning rates, batch size and number of passes (three) are those of the first study. Nothing was tuned.
The configurations are in `configs/datacentric/`.

**Sorani NER specialists.** `ner-original` (Karim's originals), `ner-original-6` (six passes: the control for the number of updates of
the next arm), `ner-copies` (with the automatic copies), `ner-adyan` (Adyan as a second head), `ner-kurmanji` (KuNER as a second head).
Then `ner-text`: the selected arm plus the Sorani Wikipedia sentences, labelled by the ensemble of its three seeds.

**Kurmanji POS specialists.** Baseline: the finished `pos-donors-kmr` (Persian, Turkish and 119 Bezeyni sentences). `pos-human` adds the glossed
narratives and the UD relatives. `pos-text` adds the Kurmanji Wikipedia sentences, labelled by an ensemble; `pos-text-trust` does so with trust weights.

**Shared models.** `unified`: all tasks with the selected data, no teacher. `unified-cross`: each Kurdish sentence is also labelled by the ensemble of the
other task, weight 0.5. `unified-cross-trust`: the same with trust weights. `unified-all`: this plus both Wikipedia pools.
`unified-all-6`: this with six passes.

**Teachers** are ensembles of the three seeds of a specialist arm: the mean of their probabilities. T = 2, as before.

**Trust** in a teacher's label for a word is the ensemble's probability of that label, and zero in two cases: the probability is below 0.5, or
the label contradicts a *human* label of the same word. A name cannot start on a word that people tagged as a verb, pronoun, particle or
adposition, and the first word of a person, place or organization that people marked must be nominal. The weight of the loss
is multiplied by the trust. No label is replaced. On unlabelled text only the first case applies.

Karim's text has no punctuation. A NER teacher therefore never labels a punctuation mark as an entity; this is a fixed rule.

## Choices, on development data only

- *Sorani NER arm*: highest mean F1 on Karim's development part. *Kurmanji POS arm and teacher*: highest mean of the three
  development accuracies (UD, Bezeyni, glossed narrative), each counted once. *Shared model*: highest mean of the four task scores.
- If a simpler arm is within 0.3 points of the best, the simpler one is chosen. Order from simple to complex: as listed above.
- Candidates for the Kurmanji POS teacher: the ensembles of `pos-donors-kmr`, `pos-human` and `kd-cross-task` (second study).
  Other teachers: the selected Sorani NER arm; for Kurmanji NER and Sorani POS the better of the first study's
  three-pass ensemble and its ten-pass run.
- Unlabelled text enters the shared models only through `unified-all`.
- *Stopping rule.* All arms run with seed 1729. An arm that is then more than 1.0 point below the best arm of its group gets no further seeds
  and is reported with one seed. `ner-original`, `pos-human`, `unified` and both cross-task arms always get three seeds (1729, 42, 7).
- *Studio*: seed 1729 of the selected Sorani NER arm and of the selected shared arm, whatever their held-out scores are.

**A new model becomes a default in the Studio only if** its F1 on AgaCKNER is higher than that of the current default and the interval that also resamples seeds excludes
zero, and it is not worse on the Karim test part. Otherwise it is offered as experimental.

## Held-out evaluation

The weight hashes of all runs are committed in a lock file first. Then each locked run is scored once.

| Set | Status | Systems |
| --- | --- | --- |
| Karim test, 1,396 sentences | **New** | New Sorani NER models; earlier models once |
| AgaCKNER, 2,533 sentences | Scores of earlier models known | New Sorani NER models |
| UD Kurmanji and Bezeyni test | Known | New Kurmanji POS models |
| Morad, 127 sentences | Known | New Kurmanji POS models |
| KuNER, Kurdish_POS, language ID test | Known | Shared models |

Finished evaluations are not repeated: earlier models keep their stored predictions. On the new Karim test they are scored for
the first time: three seeds of `single-ckb-ner`, `joint`, `kd-noise-aware` and `kd-noise-aware-cross-task`, and the released
Sorani NER v2. They get the normalized spelling, which favours them, and as a second reading the published spelling.

**Types.** AgaCKNER and comparisons with earlier models use person, place and organization. Karim to these three: PER to person; GEO and LOC to
place; ORG to organization; everything else to none. The mapping was made from the type names alone. Karim's own 15 types are
scored for the new models only.

**Punctuation.** All Sorani NER predictions are scored after removing punctuation marks from the edges of entities, as the Studio does.
The second study found that raw scores mix entity recognition with random labels on punctuation. This is the primary score for all systems, old and new.

## Comparisons

Paired by sentence, averaged over seeds, 5,000 bootstrap samples, with a second interval that also resamples seeds. Holm correction within each question.

| Question | Comparison (left minus right) | Data |
| --- | --- | --- |
| C1 | selected NER arm - `single-ckb-ner`, `joint`, `kd-noise-aware` | AgaCKNER, Karim test (three types) |
| C2 | `ner-copies` - `ner-original-6`; `ner-adyan`, `ner-kurmanji` - `ner-original`; `ner-text` - its base | AgaCKNER, Karim test (15 types) |
| C3 | `pos-human` - `pos-donors-kmr`; `pos-text-trust` - `pos-human`; `pos-text-trust` - `pos-text`; selected arm - `kd-cross-task` | UD Kurmanji, Morad |
| C4 | selected shared arm - `joint`, `kd-noise-aware-cross-task`; `unified` - `joint` | AgaCKNER, KuNER, Kurdish_POS, UD Kurmanji, Morad |
| C5 | `unified-cross-trust` - `unified-cross`; `unified-cross` - `unified` | the same five and Karim test |
| C6 | `unified-all-6` - `unified-all` | the same as C5 |

A second, separately written program recomputes every score.

## Expectations, written before the runs

1. The new Sorani NER models gain clearly on AgaCKNER, mostly in precision of persons.
2. Automatic copies add little beyond the additional updates.
3. Adyan as a second head does not help on human labels.
4. New Kurmanji annotations help less on UD than on narratives, because they are spoken stories.
5. Trust weighting matters less than in the second study, because the new teacher does not repeat a systematic error.

## Known threats to validity

- New Sorani models and the Karim test come from the same corpus and annotators, so the Karim test favours them. AgaCKNER is
  the fairer comparison.
- Karim labels are not perfect. Repeated sentences disagree on 7.0% of their words (76 of 1,089), and عێراق ("Iraq") is often unlabelled. An unstated part of
  the text was written by an LLM. The file does not say which.
- Sports and attack reports are over-represented in Karim. AgaCKNER is general news.
- The tags of the glossed narratives are derived by rules, a quarter of the words have none, and three narratives are two speakers.
- The development data for Kurmanji POS are small: 242 words of UD, 147 of Bezeyni and 1,812 glossed words of one narrative.
- Labels predicted on Wikipedia repeat the errors of their teacher. They are never reported as annotations.

## Not studied

The CKL corpus of Sorani POS is available on request from its authors only. Dependency parsing and morphology were listed here until amendment A2.

## Amendment log

**A1, 2026-12-26.** Written while the first specialists were training. No text or shared model had been trained and no held-out data scored.

1. *Screening.* The program derived the list of held-out sets from the registered tasks, so the Wikipedia pools had not been compared with the new Karim and
   glossed parts. We checked: no sentence overlaps. The list is now explicit and includes them. All releases rebuild to the same hashes.
2. *Cross-task path, exact form.* Karim, Kurdish_POS, KuNER, UD Kurmanji with Bezeyni, and the glossed narratives get labels of the other task. The UD relatives and the Persian and Turkish
   donors do not, because no entity teacher knows these languages. In `unified-all` each Wikipedia sentence gets both kinds of labels, its own at weight 1 and the other at 0.5.
3. *Added ablation on the loss weight.* `cross-trust-quarter` and `cross-trust-full` repeat `unified-cross-trust` with weights 0.25 and 1.0, with seed 1729. They are scored on development data only
   and cannot be selected.

**A2, 2026-12-26.** Darbest was downloaded by hand after the registration. When this was written, no model had been trained on it and none had predicted on its verified sentences.
Known at this time: development scores of `pos-human` (three seeds) and `ner-original` (two seeds). Nothing in the plan above changes.

New release: `sorani-ud-darbest-v1.0`. Its 54,810 training and 6,866 development sentences have LLM labels, its 500 test sentences were verified by people.

- **C7. Can a parser learn Sorani syntax and morphology from LLM labels?** One new model on the same encoder: parts of speech, morphological features, and dependencies with a biaffine
  scorer and a maximum spanning tree. One pass over the training part, three seeds, all other settings as before. Scores on the 500 verified sentences with given words: UPOS accuracy, UFeats (all
  features of a word correct), UAS and LAS. All words count, punctuation included; scores without punctuation are reported too. Baselines: the most frequent tag and features of each word, and
  attachment to the neighbouring word. To show what the amount of silver data adds, one seed is also trained on 2,000 and on 10,000 sentences with the same number of passes.
- **C8. Do silver UPOS labels help human-labelled POS?** `pos-darbest` is `pos-human` plus 2,000 Darbest sentences, compared with `pos-human` on UD Kurmanji and Morad. It becomes a candidate of the
  Kurmanji POS group, between `pos-human` and `pos-text`. `ckb-pos-darbest` trains Kurdish_POS with an equal number of Darbest sentences as a second head, compared with
  `single-ckb-pos` on Kurdish_POS.
- *Selection* uses development data only. The verified sentences are opened once, after the lock.
- *Expectations.* UPOS above 90% on the verified sentences. Little change for Kurmanji, because Sorani did not help it in the first study. No gain on Kurdish_POS, whose tagset differs.
- *Threats.* The verified labels may have started from LLM output, and the authors chose their LLM on these sentences. Both would favour a model that imitates the LLM. The error rate of the training labels
  is unknown. The licence is non-commercial.

**A3, 2026-12-26.** Written after the parser code was tested on artificial data and before any training on Darbest. Known in addition to A2: the development scores of all Sorani NER arms with seed 1729.

1. *Parser.* A word's features are predicted as one label out of the 685 combinations in the training part; 0.03% of the development words have another combination. The scorer follows Dozat and Manning (2017): layers of
   500 (arcs) and 100 (relations) with dropout 0.33. The loss is the plain sum of the four losses. 410 training sentences are longer than the 160 subwords that a model sees in training and are left out; no
   sentence is left out of the scoring. Nothing is tuned. The configuration is `configs/parsing/parser-v1.json`.
2. *Scores.* LAS follows the CoNLL 2018 shared task, which ignores relation subtypes; LAS with subtypes is reported as well. UFeats counts all features, including those of the possessor. The official CoNLL 2018 script checks the scores.
3. *Lock.* No other model depends on the parser, so it has its own lock file. The verified sentences are opened after that lock is committed. The Studio gets seed 1729.
4. *POS arms of C8.* `pos-darbest` follows the stopping rule. `ckb-pos-darbest` always gets three seeds and is not a candidate for a teacher.

**A4, 2026-12-26.** Written after the last specialist and before the first shared model. No held-out data of this study scored, except the parser's. The choices follow the rules above; this only says how they apply.

1. *Selected arms.* `ner-text` for Sorani NER (84.83 mean development F1; `ner-copies` 84.38) and `pos-text-trust` for Kurmanji POS (86.45; `pos-text` 86.09, `pos-human` 84.57).
2. *Data of the shared models.* Both selected arms contain Wikipedia text, which enters the shared models only through `unified-all`. The other shared arms therefore use the labelled data of their
   base arms: `ner-copies` and `pos-human`.
3. *Teachers.* Sorani entities: the `ner-text` ensemble. Kurmanji tags: the `pos-human` ensemble, the best registered candidate; `pos-text-trust` was not on that list and is not added now. Kurmanji entities:
   the three-pass ensemble. Sorani tags: the ten-pass run.
4. *Known confound.* `ner-text` and both `pos-text` arms make more updates than their base arms. Their gains can come from the text or from the longer training.

**A5, 2026-12-27.** Written while the shared models were training. Known: all development scores of the specialists and the first seed of three shared arms. No held-out data scored, except the parser's.

*Added controls for the number of updates.* `ner-copies-4` is `ner-copies` with four passes (5,092 updates; `ner-text` makes 5,325). `pos-human-7` is `pos-human` with seven passes (2,772 updates;
both `pos-text` arms make 2,688). Three seeds each. They are scored on development data only and cannot be selected. If a text arm is not better than its control, we do not credit its gain to the text.
