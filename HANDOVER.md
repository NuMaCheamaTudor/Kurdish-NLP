# Handover

State of the project for whoever continues it. Updated 2026-12-25. Details are in the
[research journal](docs/research/journal.md).

## Where things are

| Item | Location |
| --- | --- |
| Validated, merged work | `main` |
| Work in progress | `feature/distillation` |
| Rules for all evaluations | `docs/research/evaluation-protocol.md` |
| Rules of the distillation study | `docs/research/distillation-protocol.md` |
| Students (weights, predictions, logs; not in Git) | `artifacts/distillation/runs/<arm>-s<seed>/` |
| Hashes of all files of the completed study | `configs/integrity/completed-study-v1.json` |
| Results, discussion, limitations | `docs/research/results-and-discussion.md` |
| Installed joint model (not in Git) | `models/multitask/kurdish-joint-v1/` |
| Runs (weights, predictions, logs; not in Git) | `artifacts/multitask/runs/<arm>-s<seed>/` |
| Corpora (not in Git) | `data/corpora/releases/`, `data/ner/builds/`, `data/langid/builds/` |
| Training environment | `.venv-ner` (Python 3.12, PyTorch) |
| Everything else | `.venv` |

## Experiment status

| Step | State |
| --- | --- |
| 54 registered runs, selection lock, test evaluation, baselines, RQ5 | Finished. Never repeat the test evaluation |
| Three ablations, two budget runs (exploratory) | Finished |
| Three robustness runs with ten passes (exploratory, development data only) | Finished |
| Joint model exported and pinned | Finished |

| Commit | Content |
| --- | --- |
| `9b66888` | Selection lock: weight hashes of all 54 runs, before any test evaluation |
| `6786d7f` | Test results |
| `25eaacb` | First merge of the test results into `main` |

Possible next steps are listed at the end of the
[results and discussion](docs/research/results-and-discussion.md#what-we-would-do-next).

## Distillation study (milestones 4 and 5)

| Step | State |
| --- | --- |
| Protocol, frozen teachers, loss, noise tools, tests | Finished |
| Controlled noise, seed 1729 and the three candidates for arm E | Finished; arm E is `trust-referee` |
| Main arms `kd`, `kd-confidence`, `kd-noise-aware`, `kd-cross-task`, three seeds | **Running** |
| Five ablations, remaining controlled seeds | Queued after the main arms |
| Selection lock, held-out evaluation, references | Not started. Do it once, after all runs |
| Export to the Studio, results chapter | Not started |

Training runs from the worktree `../Kurdish-NLP-distillation-run`, so that edits here cannot change it. Every
command below skips finished work and resumes an interrupted run:

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
P=.venv-ner/bin/python
$P -m kurdish_nlp.distillation run
$P -m kurdish_nlp.distillation run --config configs/distillation/ablations-v1.json
$P -m kurdish_nlp.distillation run --config configs/distillation/combined-v1.json
$P -m kurdish_nlp.distillation run --config configs/distillation/controlled-noise-v1.json
.venv/bin/python -m kurdish_nlp.distillation.controlled
.venv/bin/python -m kurdish_nlp.distillation.results dev
.venv/bin/python -m kurdish_nlp.distillation.audit --weights
# Freeze, and commit the lock BEFORE any held-out evaluation
$P -m kurdish_nlp.distillation lock
$P -m kurdish_nlp.distillation test
$P -m kurdish_nlp.distillation test --config configs/distillation/ablations-v1.json
$P -m kurdish_nlp.distillation test --config configs/distillation/combined-v1.json
$P -m kurdish_nlp.distillation references
.venv/bin/python -m kurdish_nlp.distillation.results test
.venv/bin/python -m kurdish_nlp.distillation.figures
# Package a student and pin the printed digest in configs/distillation/deployment-v1.lock.json
$P -m kurdish_nlp.distillation export kd-noise-aware-cross-task --seeds 1729 --output models/multitask/kurdish-distilled-v1
# Check that no file of the completed study changed (about 80 GB to hash with --hash)
.venv/bin/python -m kurdish_nlp.integrity verify configs/integrity/completed-study-v1.json
```

## Commands of the completed study

These are all steps in order. Every step skips finished work, and an interrupted run resumes from its
last saved state.

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
# 1. Finish all arms (18 arms x 3 seeds), then the exploratory runs
.venv-ner/bin/python -m kurdish_nlp.multitask run
.venv-ner/bin/python -m kurdish_nlp.multitask run --config configs/multitask/ablations-v1.json
.venv-ner/bin/python -m kurdish_nlp.multitask run --config configs/multitask/budget-v1.json
.venv-ner/bin/python -m kurdish_nlp.multitask run --config configs/multitask/robustness-v1.json
# 2. Baselines, development tables and audits; review them before going on
.venv/bin/python -m kurdish_nlp.multitask.classical dev
.venv/bin/python -m kurdish_nlp.multitask.crf dev
.venv/bin/python -m kurdish_nlp.multitask.results dev
.venv-ner/bin/python -m kurdish_nlp.multitask.fragmentation
.venv/bin/python -m kurdish_nlp.multitask.errors summary
.venv/bin/python -m kurdish_nlp.multitask.audit runs --weights
.venv-ner/bin/python -m kurdish_nlp.multitask.audit reload joint-s1729
# 3. Freeze the selection and commit the lock BEFORE any test evaluation
.venv-ner/bin/python -m kurdish_nlp.multitask lock
git add configs/multitask/selection-v1.lock.json && git commit -m "exp(multitask): lock the selection"
# 4. One test evaluation per locked run, baselines and external labels
.venv-ner/bin/python -m kurdish_nlp.multitask test
.venv/bin/python -m kurdish_nlp.multitask.classical test
.venv/bin/python -m kurdish_nlp.multitask.crf test
.venv-ner/bin/python -m kurdish_nlp.multitask.external
.venv/bin/python -m kurdish_nlp.multitask.propagation
.venv/bin/python -m kurdish_nlp.multitask.punctuation
.venv/bin/python -m kurdish_nlp.multitask.results test
.venv/bin/python -m kurdish_nlp.multitask.audit runs --split test
# On an otherwise idle machine:
.venv-ner/bin/python -m kurdish_nlp.multitask.latency joint single-kmr-ner --device cpu
# 5. Package the joint model for the Studio and pin the printed digest in
#    configs/multitask/deployment-v1.lock.json
.venv-ner/bin/python -m kurdish_nlp.multitask.inference export joint 1729 models/multitask/kurdish-joint-v1
```

## Rules that must not be broken

- Do not edit `encoding.py`, `model.py`, `tasks.py`, `training.py` or `translit.py` while a run is
  unfinished. Their hashes are part of the resume identity.
- Do not edit `src/kurdish_nlp/pos/conllu.py` or `pos/dataset.py`. A frozen data snapshot
  verifies their hashes.
- Do not edit `experiment.py`, `losses.py`, `noise.py`, `soft_labels.py` or `training.py` in
  `src/kurdish_nlp/distillation` while a student is unfinished, for the same reason.
- Never train on test data, never evaluate a run twice on test, never rebuild a frozen release
  in place.
- Do not switch branches in a checkout that is training. Use `git worktree`.
- Commit messages carry no tool or assistant attribution.

## Known gaps

- Adyan, the Sorani NER training corpus, has systematic errors in its person labels
  (see the dataset cards). Sorani NER scores measure agreement with those labels.
- The CUDA mixed-precision path has never run on a real GPU. Use the preflight cell in
  `notebooks/multitask_colab.ipynb` first.
- Kurmanji POS has almost no Kurmanji training data. Treat it as experimental.
- Dependency parsing and lemmatization are not available.
- `git stash` holds older notebook edits by the repository owner. They were not applied.
