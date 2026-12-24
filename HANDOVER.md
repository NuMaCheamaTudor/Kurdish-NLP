# Handover

State of the project for whoever continues it. Updated 2026-12-23. Details are in the
[research journal](docs/research/journal.md).

## Where things are

| Item | Location |
| --- | --- |
| Validated, merged work | `main` |
| Running experiments and new docs | `feature/multitask-model` |
| Rules for all evaluations | `docs/research/evaluation-protocol.md` |
| Runs (weights, predictions, logs; not in Git) | `artifacts/multitask/runs/<arm>-s<seed>/` |
| Corpora (not in Git) | `data/corpora/releases/`, `data/ner/builds/`, `data/langid/builds/` |
| Training environment | `.venv-ner` (Python 3.12, PyTorch) |
| Everything else | `.venv` |

## Continue the experiments

Every step skips finished work, and an interrupted run resumes from its last saved state.

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
# 1. Finish all arms (18 arms x 3 seeds), then the ablations
.venv-ner/bin/python -m kurdish_nlp.multitask run
.venv-ner/bin/python -m kurdish_nlp.multitask run --config configs/multitask/ablations-v1.json
# 2. Development tables; review them before going on
.venv/bin/python -m kurdish_nlp.multitask.results dev
# 3. Freeze the selection and commit the lock BEFORE any test evaluation
.venv-ner/bin/python -m kurdish_nlp.multitask lock
git add configs/multitask/selection-v1.lock.json && git commit -m "exp(multitask): lock the selection"
# 4. One test evaluation per locked run, baselines and external labels
.venv-ner/bin/python -m kurdish_nlp.multitask test
.venv/bin/python -m kurdish_nlp.multitask.classical test
.venv-ner/bin/python -m kurdish_nlp.multitask.external
.venv/bin/python -m kurdish_nlp.multitask.results test
# 5. Package the joint model for the Studio and pin the printed digest in
#    configs/multitask/deployment-v1.lock.json
.venv-ner/bin/python -m kurdish_nlp.multitask.inference export joint 1729 models/multitask/kurdish-joint-v1
```

## Rules that must not be broken

- Do not edit `encoding.py`, `model.py`, `tasks.py`, `training.py` or `translit.py` while a run is
  unfinished. Their hashes are part of the resume identity.
- Do not edit `src/kurdish_nlp/pos/conllu.py` or `pos/dataset.py`. A frozen data snapshot
  verifies their hashes.
- Never train on test data, never evaluate a run twice on test, never rebuild a frozen release
  in place.
- Do not switch branches in a checkout that is training. Use `git worktree`.
- Commit messages carry no tool or assistant attribution.

## Known gaps

- The CUDA mixed-precision path has never run on a real GPU. Use the preflight cell in
  `notebooks/multitask_colab.ipynb` first.
- Kurmanji POS has almost no Kurmanji training data. Treat it as experimental.
- Dependency parsing and lemmatization are not available.
- `git stash` holds older notebook edits by the repository owner. They were not applied.
