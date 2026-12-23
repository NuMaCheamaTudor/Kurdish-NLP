# Kurmanji POS v2: audited foundation and next steps

Updated 2026-10-29. **NO-GO for XLM-R training/tuning with the current data.**
The audit and reproducible preparation/evaluation foundation are implemented.
No model training, held-out model inference or Git commit was performed.

The sole unique labeled local Kurmanji corpus has 20 official training
sentences / 242 syntactic words, no dev file and 734 official test sentences /
10,017 syntactic words. Both files match the cached UD r2.18 archive. All 20
training records share one conservative source-stream group, so a whole-group
split leaves dev empty. The current snapshot is train 20 / dev 0 / test 734.

The historical 93.55% claim came from evaluating `model-last` on a 73-sentence
development subset of the official TEST file, after training on 587 other
sentences from that file. It is not official held-out test accuracy. Missing
transformer weights/DocBins and inconsistent saved metadata prevent independent
score reproduction. That corpus also has project-level historical exposure.

See the [data audit](kurmanji-pos-v2-data-audit.md),
[complete distributions and history evidence](kurmanji-pos-v2-data-audit.json),
and [exact commands and validation results](kurmanji-pos-v2-commands.md).

## Implemented foundation

- `kurdish_nlp.pos.conllu`: structural validation, retained original comments,
  text, all ten columns, XPOS, FEATS, spacing, MWT and empty-node rows.
- `kurdish_nlp.pos.dataset`: pinned release/source/license verification,
  duplicate/leakage audit, deterministic train-only whole-group dev allocation,
  immutable snapshots with source/policy/code SHA-256 manifests. Current content
  identity is `c07019078daf284e17f8c7ec0b08ce3a011fa78599e4f0f6b78f0cb488aefae6`.
- `kurdish_nlp.pos.evaluation`: dev-only UPOS accuracy, fixed-17-tag macro-F1,
  per-tag F1/support and confusion matrix; train-only lexical-majority baseline
  and aligned external predictions. No dev means no fitting or evaluation.
  Test is deliberately inaccessible to training/evaluation loaders.
- `kurdish_nlp.pos.colab`: a separate draft HF token-classification experiment
  with data/review gates before CUDA/model access, pinned local encoder,
  first-subword labels, no silent truncation, FP16 training/FP32 dev,
  disk-space checks and atomic append-only full-state backup. Resume requires
  model/optimizer/scheduler/scaler/RNG/cursor plus matching data, config, code,
  Python patch, T4/CUDA, driver and library versions; legacy weights-only
  checkpoints are rejected. Selection uses strict dev macro-F1 improvement,
  with earliest-step ties. The draft remains `approved_for_training: false`.

Data/control-plane tests cover these gates and filesystem/state integrity.
Actual AMP updates and interrupted/uninterrupted CUDA resume equivalence are
**not certified**; they require a later explicitly authorized engineering run.
The experimental classification head does not replace the current spaCy grammar
service or claim morphology/parsing functionality.

## Policy and viable approaches

The fixed policy reserves official test for audit/comparability only. It never
repartitions test, never substitutes test for missing dev and never uses test
scores to select hyperparameters. Future final evaluation needs a separately
frozen selection procedure and genuinely untouched target-language test data.
The existing Language ID benchmark remains quarantined from language-ID
training/calibration; this separate POS task does not alter its artifacts.

New licensed target-language documents must receive immutable roles before
model selection. Train-only pools use seed 1729 and a whole-group 20% dev
allocation. A sole group leaves dev empty. The initial conservative review
floors are 200 training sentences / 4,000 words / five groups and 50 dev
sentences. Passing yields `REVIEW_REQUIRED`, not automatic training approval
or a statistical sufficiency guarantee. Label coverage is reviewed on train/dev
only. UPOS scoring includes punctuation and gold syntactic-word segmentation;
all 17 fixed UD tags enter macro-F1, with zero for absent tags. Future reports
should add document-bootstrap intervals and predeclared multiple seeds.

| Approach | Proposed use | Decision now |
| --- | --- | --- |
| Lexical majority baseline | Train-only frequency baseline with fixed OOV/tie handling | Code ready; no dev, so not fitted/evaluated on real data |
| Multilingual supervised transfer | Licensed donor TRAIN only, with language/schema provenance and checks for prior Kurmanji test exposure | Viable future experiment; no donor data acquired/trained now |
| Frozen XLM-R embeddings + head | Preferred first neural baseline after independent train/dev exist | NO-GO on the current pool |
| Partial fine-tuning | Unfreeze last two layers with low learning rate; compare on frozen dev against simpler baselines | Conditional on new data and scientific review |
| Full fine-tuning | Only after substantial gold data and train/dev learning-curve evidence | NO-GO; draft review floor 1,000 training sentences / 20,000 words is not a guarantee |

The transfer proposals are informed by [UDify](https://aclanthology.org/D19-1279/)
and [XLM-R](https://arxiv.org/abs/1911.02116), not a measured Kurmanji result
for this project. Donor-language quality is not target-language quality.
The [source catalog](../configs/pos/additional-sources-v2.json) records licenses
and admission blockers. The 2024 136-sentence Kurmanji gold resource was a
published test set and uses different fine-grained tags/tokenization; its
augmented UD data reuse the protected corpus. Neither is an automatic clean
training expansion. New rights-cleared, independently adjudicated Kurmanji UD
annotation is the strongest target-language path.

## Remaining work before a real model experiment

1. **Review and extend the frozen corpus.** Inspect
   `data/raw/kmr_kurmanji-ud-train.conllu` and
   `data/raw/kmr_kurmanji-ud-test.conllu`, record SHA-256 identities, release
   provenance, document/sentence identifiers, duplicates, label inventories and
   original splits. The local files currently contain **20 train sentences
   and 734 test sentences**, with no dev file. Verify their relationship to the
   repository's pinned UD r2.18 provenance before designing an experiment.
   Never use the test set as training data. Resolve the very small training
   pool through licensed donor TRAIN data and new target-language annotation,
   not an experimental repartition of official test.
   Preserve the existing Language ID benchmark quarantine and CC-BY-SA-4.0
   attribution/provenance.
2. **Extend the tested CoNLL-U foundation to new sources.** Preserve UPOS, XPOS, morphology,
   original text/spacing, sentence boundaries, multiword tokens and empty-node
   semantics. Validate head indices and document-group leakage if parsing is
   retained. The current `scripts/convert_ud.py` drops multiword tokens and does
   not carry morphology/spacing fully; extend through a new versioned pipeline
   rather than overwriting historical converted corpora.
3. **Define POS scope and a frozen experiment.** Start with the fixed UPOS
   classification task using pinned XLM-R and gold syntactic-word segmentation;
   treat morphology, XPOS, surface tokenization, lemmatization and dependency
   parsing as separately measured scope. An eventual spaCy/application adapter
   must keep the existing grammar API contract. Record architecture, seed, conservative
   learning-rate schedule, checkpoint policy, data/encoder hashes and immutable
   run ids. Compare against the retained Kurmanji v1 pipeline on the same split.
4. **With separate authorization, preflight training engineering.** Test conversion round trips, label coverage,
   subword/window handling and original-text offsets on CPU; then benchmark a
   small explicitly authorized GPU smoke run. Use dev-only model selection;
   freeze the test boundary before tuning. Report token UPOS accuracy,
   per-tag/macro F1, morphology metrics and sentence/document-aware uncertainty.
5. **Package and integrate after evaluation.** Export the selected model with a
   complete manifest, test fresh-machine offline loading, retain v1 fallback,
   and add v2 to the existing grammar renderer without changing dialect routing.
   Publish only source/configs/reports to Git; keep weights and frozen corpora
   private and immutable. Start training only in a later, explicit task.
