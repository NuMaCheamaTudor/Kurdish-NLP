# Handover

State of the project for whoever continues it. Updated 2026-12-31. Details are in the
[research journal](docs/research/journal.md).

## Where things are

| Item | Location |
| --- | --- |
| Validated, merged work | `main` |
| Work in progress | None |
| Rules of the data-centric study | `docs/research/data-centric-protocol.md` |
| Runs of that study (not in Git) | `artifacts/datacentric/runs/<arm>-s<seed>/`, `artifacts/parsing/runs/` |
| Installed Sorani parser (not in Git) | `models/parsing/sorani-parser-v1/` |
| Installed distilled model (not in Git) | `models/multitask/kurdish-distilled-v1/` |
| Rules for all evaluations | `docs/research/evaluation-protocol.md` |
| Rules of the distillation study | `docs/research/distillation-protocol.md` |
| Students (weights, predictions, logs; not in Git) | `artifacts/distillation/runs/<arm>-s<seed>/` |
| Hashes of all files of the completed study | `configs/integrity/completed-study-v1.json` |
| Results, discussion, limitations | `docs/research/results-and-discussion.md`, `docs/research/distillation-results.md` |
| Installed joint model (not in Git) | `models/multitask/kurdish-joint-v1/` |
| Runs (weights, predictions, logs; not in Git) | `artifacts/multitask/runs/<arm>-s<seed>/` |
| Corpora (not in Git) | `data/corpora/releases/`, `data/ner/builds/`, `data/langid/builds/` |
| Speech models, recordings and predictions (not in Git) | `models/speech/`, `data/speech/`, `artifacts/speech/runs/` |
| Training environment | `.venv-ner` (Python 3.12, PyTorch) |
| Environment of the Studio with live translation | `.venv-inference` (`configs/speech/requirements-macos-py312.lock.txt`) |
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

## Live speech study (milestone 14)

Results: [speech-results.md](docs/research/speech-results.md). Design: [speech-architecture.md](docs/research/speech-architecture.md). Rules: [speech-protocol.md](docs/research/speech-protocol.md) with amendments A1 to A6.

| Step | State |
| --- | --- |
| Protocol, 8 Whisper and 3 NLLB versions, two data releases | Finished |
| Choices on development data, lock | Finished |
| Test evaluation: recognition, translation, live pipeline | Finished. **Never repeat it** |
| Waiting time and resources through the real server | Finished, measured once. The limit for "near real time" is missed by less than a tenth of a second |
| Page *Live* in the Studio, API, browser tests | Finished |
| Rating by native speakers | **Not done.** Forms: `artifacts/speech/rating/` |

| Commit | Content |
| --- | --- |
| `5a216be` | Protocol, before the first scored run |
| `2976295` | Lock, before any test evaluation |
| `31523de` | Held-out results |

All commands in order, on a Mac with Apple Silicon. Predictions are saved after each recording, so an interrupted run continues:

```bash
export PYTHONPATH=src; P=.venv-inference/bin/python; B="$P -m kurdish_nlp.speech.benchmark"
$P -m kurdish_nlp.speech.checkpoints fetch --all && $P -m kurdish_nlp.speech.checkpoints convert --all
$P -m kurdish_nlp.corpora fetch fleurs-en fleurs-ro flores-200 && $P -m kurdish_nlp.speech.data build
# Development data. "timing" needs a quiet machine. <whisper> and <nllb>: every candidate in configs/speech/live-v1.json
$B timing <whisper>; $B recognition <whisper>; $B translation <nllb>; $B translation-timing <nllb>
$B recognition <chosen> greedy-reduced; $B recognition <chosen> beam5; $B partial medium; $B partial full
$B stream 400; $B stream 600; $B stream 800; $B noise
$B select                                                        # commit the lock
$B test translation; $B test stream; $B test recognition         # once
$P -m kurdish_nlp.speech.latency                                 # quiet machine, connected to power
$P -m kurdish_nlp.speech.posthoc && $P -m kurdish_nlp.speech.human sample
```

`test` refuses to run if `engines.py`, `nllb.py`, `segmenter.py`, `session.py`, `agreement.py`, `audio.py`, `scoring.py`, `data.py` or the configuration changed after the lock. A change to these files needs a new study with its own lock,
because the published scores belong to the old code.

Ideas for a next study: check translations for loops, translate with the sentence before as context, let a small model write the unfinished text.

## Data-centric study (milestones 10 to 12)

Finished. Results: [data-centric-results.md](docs/research/data-centric-results.md) and [parsing-results.md](docs/research/parsing-results.md).

| Step | State |
| --- | --- |
| Six new data releases, protocol with amendments A1 to A5 | Finished |
| Sorani parser: 5 runs, lock, one evaluation on 500 verified sentences, official-script audit, export | Finished; experimental. **Never repeat the evaluation** |
| 54 runs: specialists, shared models, ablations, controls | Finished |
| Lock of 46 runs, held-out evaluation, references, audit | Finished. **Never repeat the evaluation** |
| Sorani NER v3 (`models/multitask/sorani-ner-v3/`) | Default for Sorani entities in the Studio; v2 is the fallback |
| Unified model (`models/multitask/kurdish-unified-v2/`) | Default for Kurmanji POS since 2026-12-28, decided **after** the evaluation; experimental option for its other tasks |
| CKL corpus (Sorani POS) | Needs an access request on Zenodo: 10.5281/zenodo.21320625 |

| Commit | Content |
| --- | --- |
| `746deb5` | Protocol, before the first model |
| `62a95eb`, `bdda3ba` | Parser lock, then its results |
| `92b91bb` | Lock of the study, before any held-out evaluation |
| `6d523a3` | Held-out results |
| `db13f4e` | Exported bundles and the new default |

### Which model answers in the Studio

`GET /api/v1/models` marks these with `"default": true`. The order is set in `build_service` in `apps/api/app/main.py`.

| Task | Default | Next in line | Basis |
| --- | --- | --- | --- |
| Sorani entities | `sorani-ner-v3` | `sorani-ner-v2` | Rule registered before the evaluation |
| Kurmanji entities | `multitask-kmr-ner` | `distilled-kmr-ner` | First study |
| Sorani POS | `multitask-ckb-pos` | `distilled-ckb-pos` | First study |
| Kurmanji POS | `unified-kmr-pos` | `multitask-kmr-pos` | Decision after the evaluation ([model card](docs/research/model-card-kurdish-unified-v2.md#why-it-is-the-default-for-kurmanji-parts-of-speech)) |
| Language ID | `tfidf_lr` | `fasttext` | Dataset V1 study |

The next model takes over when a bundle is missing, disabled or damaged. A model that a request names is never replaced. The old spaCy grammar pipeline (`kurdish-pos-v1`, weights missing) would come before the joint model
if somebody installed it.

Open question for a next study: the shared models with Wikipedia text scored best on independent news, but the development set, which comes from the training corpus, did not show it.
Choose on text from another source, and do not use AgaCKNER for a choice.

All commands in order. Each skips finished work and resumes an interrupted run:

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
P=.venv-ner/bin/python
$P -m kurdish_nlp.parsing run && $P -m kurdish_nlp.parsing lock   # commit the lock
$P -m kurdish_nlp.parsing test && $P -m kurdish_nlp.parsing results
$P -m kurdish_nlp.parsing.audit conll18_ud_eval.py                # official script, hash in audit.py
$P -m kurdish_nlp.parsing.inference export parser 1729 models/parsing/sorani-parser-v1
for c in specialists text darbest unified controls ablations; do
  $P -m kurdish_nlp.datacentric run --config configs/datacentric/$c-v1.json          # also trains seeds that the stopping rule skips
done
$P -m kurdish_nlp.datacentric.selection ner pos teachers unified ablations controls  # development data only
$P -m kurdish_nlp.datacentric lock                                                   # commit the lock
$P -m kurdish_nlp.datacentric test && $P -m kurdish_nlp.datacentric references
$P -m kurdish_nlp.datacentric.results && $P -m kurdish_nlp.datacentric.posthoc
.venv/bin/python -m kurdish_nlp.datacentric.audit --weights
.venv/bin/python -m kurdish_nlp.datacentric.figures
$P -m kurdish_nlp.datacentric.export ner-text 1729 models/multitask/sorani-ner-v3
$P -m kurdish_nlp.datacentric.export unified-cross 1729 models/multitask/kurdish-unified-v2
```

Darbest and Karim cannot be fetched by script. Download them in a browser; the expected files and hashes are in `configs/corpora/sources.lock.json`.

## Distillation study (milestones 8 and 9)

Finished. Results: [distillation-results.md](docs/research/distillation-results.md).

| Step | State |
| --- | --- |
| Protocol, frozen teachers, loss, noise tools, tests | Finished |
| Controlled noise, 36 runs | Finished |
| 19 students: five arms with three seeds, four ablations | Finished |
| Selection lock, held-out evaluation, references | Finished. **Never repeat the evaluation** |
| Punctuation analysis (post hoc) | Finished |
| Export to the Studio (`models/multitask/kurdish-distilled-v1/`) | Finished; experimental, never the default |
| Review of 400 Sorani labels | Waits for Sorani speakers. Form: `artifacts/distillation/review/review-form.html` |
| Sorani NER corpus by Karim (2026) | Arrived; used in the data-centric study |
| Colab notebook on a real GPU | Not run |

| Commit | Content |
| --- | --- |
| `139b093` | Protocol, teachers and code, before the first student |
| `3e060ba` | Selection lock, before any held-out evaluation |
| `c156a8c` | Held-out results |
| `2890d65` | Export, punctuation analysis, written results |

All commands in order. Each skips finished work and resumes an interrupted run:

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
.venv/bin/python -m kurdish_nlp.distillation.posthoc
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
- The CUDA mixed-precision path has never run on a real GPU. Use the preflight cell of the
  notebooks (`notebooks/multitask_colab.ipynb`, `notebooks/distillation_colab.ipynb`) first.
- The final subtitle of the live translation comes 3.08 seconds after the last word (median). Do not call it near real time: the registered limit was 3.0.
- NLLB-200 may be used only non-commercially, so the live translation too. Its quality was measured with chrF++ only.
- Sorani NER v3 misses more than a third of the organizations in independent news.
- `docs/research/results/datasets.json` and the API belong together. After regenerating it, restart the API.
- Kurmanji POS has small test sets, and part of its training tags were derived by rules. Treat it as experimental.
- Sorani lemmatization is not available. The Sorani parser learned from labels written by an LLM.
- `git stash` holds older notebook edits by the repository owner. They were not applied.
