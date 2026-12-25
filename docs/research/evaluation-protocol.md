# Evaluation protocol: multitask-v1

Written 2026-12-23, before any test-set prediction of any `multitask-v1` run or of
the classical baselines in this study. Later changes are appended to the amendment
log at the end; nothing above it is edited after the selection lock is committed.

## Research questions

- **RQ1.** Does one encoder trained jointly on Sorani and Kurmanji NER, POS and
  language identification match or beat separate single-task models?
- **RQ2.** Does Sorani POS supervision help Kurmanji POS tagging, where almost no
  Kurmanji training data exists?
- **RQ3.** Does starting from the validated Sorani NER v2 encoder help Kurmanji NER,
  and does the benefit shrink as Kurmanji training data grows?
- **RQ4.** Sorani is written in Arabic script and Kurmanji here in Latin script. Does
  romanizing the Sorani training text improve transfer?

## Data

| Task | Release | Train | Dev | Test | Label quality |
| --- | --- | ---: | ---: | ---: | --- |
| Sorani NER | sorani-ner-v2.0 (Adyan) | 6,223 of 17,396 | 2,058 | 2,145 | **Silver**: lexicon-generated, partly verified |
| Kurmanji NER | kurmanji-ner-v1.0 (KuNER) | 6,223 | 783 | 792 | Manual |
| Sorani POS (8 tags) | sorani-pos-v1.0 | 4,023 | 511 | 501 | CRF pre-tagged, expert-corrected |
| Kurmanji POS (17 UPOS) | kurmanji-pos-v2.1 | 119 | 46 | 759 | Manual UD |
| Donor POS (17 UPOS) | ud-donors-v1.0 | 2,000 fa + 2,000 tr | - | - | Manual / converted UD |
| Language ID (7 classes) | dataset-v1 | 400 per class | 12,468 | 12,467 | Source-derived |

Sorani NER is capped at the size of the Kurmanji NER set so that dialect and data
volume are not confounded. The released Sorani NER v2 model, trained on all 17,396
records, stays the production model and is only quoted as a reference.

The official UD Kurmanji test file (734 sentences) is used for final evaluation only.
The 20 official UD *train* sentences serve as in-domain development data.
Kurmanji POS results are always split into UD and Bezeyni parts.

## Arms

Defined in `configs/multitask/experiments-v1.json`: independent single-task models,
task-shared models (`ner-shared`, `pos-*`), the joint model (`joint`), and transfer
from the v2 encoder (`kmr-ner-from-v2`, with 100/500/2,000/all sentences).
Every arm sees each task's data for the same number of passes, so a multi-task arm
has more total updates but the same exposure per task. Each arm runs with seeds
1729, 42 and 7. The last checkpoint is always used; there is no early stopping.

## Selection

Only development data may influence any choice. The single tuned value is the encoder
learning rate (2e-5 or 5e-5), chosen once on Kurmanji NER development F1 with seed
1729 and then shared by every arm. Linear baselines choose their regularization on
development data.

`python -m kurdish_nlp.multitask lock` records the weight hash of every run. The
`test` command refuses any run that is absent from the committed lock and never
replaces an existing test result.

## Metrics

- NER: micro F1 over exact (start, end, type) entities; also macro F1, per-type
  scores, and recall split by whether the mention occurs in the training data.
- POS: accuracy over gold words; also macro F1 over tags with gold support, per-tag
  scores, a confusion matrix, and accuracy on unseen words.
- Language ID: accuracy and macro F1.

Masked labels (unusable source annotations) are excluded from scoring. Scores are the
mean and standard deviation over seeds. Intervals are 95% percentile bootstrap
intervals over test sentences (2,000 resamples).

## Primary comparisons

Differences use a paired bootstrap over test sentences with scores averaged over
seeds (5,000 resamples). It measures test-sampling uncertainty; three seeds are too
few to estimate the seed population, so per-seed scores are always shown as well.

RQ1 is tested by four comparisons with Holm correction at 0.05:

1. Sorani NER: `joint` - `single-ckb-ner`
2. Kurmanji NER: `joint` - `single-kmr-ner`
3. Sorani POS: `joint` - `single-ckb-pos`
4. Kurmanji POS (UD part): `joint` - `pos-donors-kmr`

RQ2 (`pos-shared` - `pos-donors-kmr`), RQ3 (`from-v2` - base at each size) and RQ4
(`pos-shared-latin` - `pos-shared`) are secondary and reported without a claim of
confirmatory significance. Negative and null results are reported the same way.

## Known threats to validity

- Adyan labels come from matching a 12,030-entry lexicon, so Sorani NER scores measure
  agreement with largely automatic labels, not with human judgement.
- Dialect and script are fully confounded in these corpora. High Sorani/Kurmanji
  identification accuracy does not show that a model recognizes dialect.
- The UD Kurmanji test set was used for training by the historical POS v1 notebook of
  this project. It has not been used to train or select anything in this study, and
  the pretrained XLM-R encoder saw raw web text of unknown overlap.
- KuNER, Sorani POS and Adyan have no document identifiers, so documents may span splits;
  near-duplicate screening reduces but does not remove this risk.
- Bezeyni is a small spoken variety from an unreleased UD development branch.

## Amendment log

- **2026-12-23, before any run finished and before the selection lock.** The word
  embedding table is frozen in every arm. It holds 192M of XLM-R's 278M parameters;
  updating it halved training speed and pushed a 16 GB machine into swap. Encoder
  layers, position embeddings and heads remain trainable. All arms are affected
  equally, but absolute scores may differ from full fine-tuning.
- **2026-12-23, before any model predicted on AgaCKNER and before the selection lock.**
  Added a secondary question, **RQ5**: how well do models trained on Adyan's
  lexicon-generated labels agree with *human* Sorani NER labels? AgaCKNER (Abdalla et
  al. 2025, CC BY 4.0) was labelled by two linguists. It becomes the evaluation-only
  release `sorani-ner-external-v1.0`: 2,533 sentences after removing 3 that overlap
  Adyan train or dev. It is never used for training or for any choice.
  - *Label mapping, fixed here.* Predictions: PER to PER; LOC and COUNTRY to LOC; ORG and
    POLITICAL_PARTY to ORG; every other Adyan type to O. References: PER, LOC and ORG are
    kept; DATE and MISC become O. The mapping was chosen from the two label inventories
    and from a word-level co-occurrence table of Adyan train labels and AgaCKNER labels,
    without any model output.
  - *Metrics.* Micro F1 over exact typed entities, as elsewhere; also boundary-only F1
    (types ignored), because the two guidelines treat countries acting as political
    agents differently (LOC or ORG).
  - *Systems.* The released Sorani NER v2 model, every locked run with a `ckb-ner` head,
    and the lexicon and linear baselines. For contrast, each system's Adyan test score is
    also given under the same three-type mapping.
  - *Reading.* A drop mixes label noise, guideline differences and a change of source and
    genre. It bounds how far Adyan scores generalize; it does not isolate one cause.
- **2026-12-23, learning rate selected.** Kurmanji NER dev F1 with seed 1729: 84.90 at
  2e-5 and 85.85 at 5e-5. By the rule above, 5e-5 is used in every arm.
- **2026-12-23, before any joint run finished.** Three exploratory ablations of `joint` are
  registered in `configs/multitask/ablations-v1.json`: learned uncertainty weighting, equal
  numbers of batches per task, and no language-ID task. Each uses seed 1729 and
  development data only. They describe sensitivity; none can replace `joint` in the
  primary comparisons, and none is evaluated on test data.
- **2026-12-23, after ten seed-1729 runs, before any joint run.** Training with a language-ID
  task stopped with a shape error: its labels were padded to the text length although the
  head makes one prediction per text. The batching code was corrected. Its hash therefore
  differs between the first ten runs and all later ones. The ten runs were kept: none
  uses language ID, and the 1,690 NER and POS batches compared (one ordered pass over every
  training pool) were identical before and after the change.
- **2026-12-25, after 28 of 54 runs had development scores, before the selection lock and
  before any test prediction.** An internal audit led to five changes. They affect baselines
  and reporting only. No neural run, setting or data split changes.
  1. *Linear baseline, wider grid.* The smallest penalty of the first grid (1e-6) won on four
     of five pools, so the baseline was probably under-tuned. The grid is now 1e-8 to 1e-4,
     still chosen on development data. This can only make the baseline stronger. The first
     outputs are kept in `artifacts/multitask/classical-superseded-grid3/`.
  2. *CRF baseline added.* The linear baseline labels each word on its own. A linear-chain CRF
     over the same features is the usual non-neural reference. Its L2 penalty (0.001 to 10) is
     chosen on development data. Sorani NER and Kurmanji POS chose the smallest value. Their
     curves are flat there: a ten times larger penalty changes them by 0.06 and 0.26 points.
     The grid was therefore not extended again.
  3. *Neural against non-neural.* Each `single-*` arm is compared with the linear and CRF
     baselines trained on the same records, using the same paired bootstrap. These comparisons
     are secondary.
  4. *Seeds.* Every comparison also reports an interval that resamples training seeds together
     with sentences. With three seeds it still understates seed variation. It is a sensitivity
     check. The registered interval and the Holm-corrected test stay the primary analysis.
  5. *Overlapping text.* NER scores are also computed without held-out records that share at
     least half of their five-word sequences with the full training pool.
  Language ID is shown next to the frozen `baseline-v1` classifiers on the same file. Those
  were trained on 99,819 texts and `joint` on 2,800, so this is context, not a fair contest.
- **2026-12-25, correction of a statement above.** "Every arm sees each task's data for the same
  number of passes" is not exact. The 119 Kurmanji POS sentences are seen 20 times by
  `single-kmr-pos` and 15 times (5 repeats, 3 epochs) by every shared arm. The small
  Kurmanji NER subsets use more epochs than the full set, but both arms of each RQ3 pair use
  the same number. No primary comparison is affected. The runs were not changed.
- **2026-12-25, before the selection lock: AgaCKNER labels were read for a corpus audit.** The
  label-quality analysis in the [dataset cards](datasets.md) counts how Adyan and AgaCKNER label the
  same words. No model predicted on AgaCKNER. No arm, setting, baseline or label mapping was
  changed because of it, and the RQ5 evaluation stays as registered above.
- **2026-12-25, before the selection lock and before any model predicted on AgaCKNER: how RQ5
  errors are explained.** Descriptive only, one count per word. A word counts as falsely labelled
  if a system gives it PER, LOC or ORG and the human label, after the registered mapping, is
  different. Each such word is looked up in the system's own Adyan training pool:
  1. *taught by the training labels*: more than half of its training labels have the same type;
  2. *training labels differ*: it occurs in training, but without that majority;
  3. *not in training*.
  A large first group means that the error comes from the labels, not from the model.
- **2026-12-25, outcome of the wider linear grid.** The same penalties won again on all five pools
  (1e-5 for Sorani POS, 1e-6 elsewhere), so no linear development score changed. The chosen
  models for Sorani NER, Kurmanji NER and Sorani POS stop on their own after 15 to 24 of at most
  30 passes. Weaker penalties can reach that limit. With up to 100 passes, a penalty of 1e-7
  still scores lower than the chosen one on Kurmanji NER (74.85 against 76.37) and Sorani POS
  (93.62 against 94.19). The limit was not changed.
- **2026-12-25, after all 54 runs, before the selection lock: training-budget check registered.** On
  development data the neural models score below the linear model on Sorani NER (81.63 against
  85.10) and Sorani POS (93.32 against 94.19). Three passes may simply be too few. Two
  exploratory runs in `configs/multitask/budget-v1.json` repeat the Sorani single-task arms with
  ten passes and nothing else changed (seed 1729, development data only). If they reach the
  linear model, the deficit is a matter of training budget; if not, longer training does not
  explain it. Ten passes were fixed before the runs started. Whatever the outcome, these
  runs do not enter the lock, replace no registered arm and are never evaluated on test data.
- **2026-12-25, before the selection lock: outcome of the budget check, and a robustness check.** With
  ten passes instead of three, the Sorani single-task models rise from 81.63 to 85.70 (NER) and from
  93.27 to 94.37 (POS) with seed 1729 on development data. They reach the linear model (85.10 and
  94.19). The three-pass budget of the registered arms is therefore too small for the best
  Sorani scores, and the deficit against the linear model is mainly a matter of training budget.
  - *What stays.* All registered arms share the same budget, so the comparisons between them stay
    valid for that budget. They are locked and tested as registered. Raising the budget now, after
    seeing scores, would replace the registered study by another one.
  - *What is added.* Three more exploratory runs in `configs/multitask/robustness-v1.json` ask
    whether the answer to RQ1 depends on the budget: `joint`, `single-kmr-ner` and
    `pos-donors-kmr` with ten passes, seed 1729, development data only. `joint` with ten passes is
    compared with the four separate models with ten passes. The runs start after the test
    evaluation because both need the GPU. Their design is fixed here, and they never see test data.
