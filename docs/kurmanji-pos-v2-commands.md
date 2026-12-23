# Kurmanji POS v2 commands and implementation verification

Run from the repository root. Audit/preparation/evaluation use Python's
standard library; pytest is needed for tests. The current `.venv-ner` already
has the tested Python 3.12 environment. Prefix commands with `PYTHONPATH=src`
when the project is not installed editable.

## Inputs and current outputs

Required original inputs, authenticated before preparation:

```text
data/raw/kmr_kurmanji-ud-train.conllu
data/raw/kmr_kurmanji-ud-test.conllu
data/langid/raw/ud/v2.18/kmr_kurmanji-r2.18.tar.gz
```

The three SHA-256 pins and archived README/LICENSE hashes are in
`configs/pos/source-v2.lock.json`. Restore missing inputs from the existing
verified project cache/source owner. They are not copied into Git or fetched
automatically by these commands.

Already prepared in this checkout:

```text
data/pos/snapshots/kurmanji-pos-v2.0/
  manifest.json
  audit.json
  train.jsonl                   # 20 original training records
  dev.jsonl                     # empty; no independent group available
  test.jsonl                    # 734 original TEST records, audit-only
  sources/
    official-train.conllu       # byte-identical source
    official-test.conllu        # byte-identical source
    README.md
    LICENSE.txt

artifacts/pos/audit-20261029/data-audit.json
docs/kurmanji-pos-v2-data-audit.json
configs/pos/snapshot-v2.lock.json
```

The snapshot content identity is
`c07019078daf284e17f8c7ec0b08ce3a011fa78599e4f0f6b78f0cb488aefae6`.
Its manifest file SHA-256 is
`7ccc8c2714dc9dfa2bde06c9aa6695246fae56fffc3cece7569d1563fd462eef`.
The external snapshot lock pins these plus source-lock, policy and audit hashes.
The T4 experiment also binds this exact content identity.

## Verify or reproduce the audit

Safe to run against the existing snapshot:

```bash
PYTHONPATH=src .venv-ner/bin/python -m kurdish_nlp.pos verify \
  --snapshot data/pos/snapshots/kurmanji-pos-v2.0

shasum -a 256 data/pos/snapshots/kurmanji-pos-v2.0/manifest.json

PYTHONPATH=src .venv-ner/bin/python -m kurdish_nlp.pos.colab plan \
  --snapshot data/pos/snapshots/kurmanji-pos-v2.0
```

For a fresh audit output, choose a new filename/directory:

```bash
PYTHONPATH=src .venv-ner/bin/python -m kurdish_nlp.pos audit \
  --output artifacts/pos/audit-repeat-20261029/data-audit.json
```

For first-time snapshot creation on another checkout, or to compare a new
output directory without modifying the existing snapshot:

```bash
PYTHONPATH=src .venv-ner/bin/python -m kurdish_nlp.pos prepare \
  --output data/pos/snapshots/kurmanji-pos-v2.0-replay
```

With the same inputs/policy/preparation code this produces the same content
identity and file bytes. Existing output directories are refused. A new source
release or preparation-code change requires a newly named snapshot and updated
reviewed external identity; do not edit old source files or snapshot manifests.

## Baseline and aligned development evaluation

The baseline command is implemented, but **must refuse this dataset**:

```bash
PYTHONPATH=src .venv-ner/bin/python -m kurdish_nlp.pos baseline \
  --snapshot data/pos/snapshots/kurmanji-pos-v2.0 \
  --output artifacts/pos/dev-baseline.json
```

Expected exit status 2:
`NO-GO: no document-disjoint development set; no baseline fitting or evaluation was performed`.
No baseline report is written. Do not replace the missing dev partition with
test. The frequency baseline counts only training words, uses normalized-word
lookup and a global most-frequent-tag OOV fallback, and breaks frequency ties
lexicographically.

For a **future reviewed dataset with real dev**, external model predictions
can be evaluated without reloading or retraining the model:

```bash
PYTHONPATH=src .venv-ner/bin/python -m kurdish_nlp.pos evaluate-dev \
  --snapshot /absolute/path/to/new-reviewed-snapshot \
  --predictions /absolute/path/to/dev-predictions.jsonl \
  --output /absolute/path/to/new-dev-report.json
```

Each prediction record must have the frozen sentence order/identity,
`word_ids` containing the integer CoNLL-U IDs, and one UPOS label per syntactic
word. Example schema only (not a measured model result):

```json
{"sent_id":"source:sentence:1","word_ids":["1","2"],"upos":["NOUN","PUNCT"]}
```

Reports contain token UPOS accuracy, all-17-tag macro-F1 (zero for absent tags),
per-tag precision/recall/F1/support/prediction counts and a 17×17 confusion
matrix with gold rows and predicted columns. Metrics remain fractions. Gold
segmentation and punctuation inclusion are explicit. The CLI has no test
evaluation command or test-access override.

## Prepared Colab T4 experiment — blocked pending data/review

`configs/pos/colab-t4-v2.json` is a **draft**, with
`approved_for_training: false` and current dataset NO-GO. It proposes a frozen
encoder first, batch size 1 × accumulation 8, FP16 training, FP32 dev,
non-reentrant gradient checkpointing for unfrozen modes, fixed 512-subword limit,
dev/save every 25 optimizer updates and a 500-update cap. Oversize/alignment
failures are rejected, not truncated. No training command was allowed to pass
the data gate in this phase.

Prepare an isolated future Colab environment only after authorization. Upload
the source tree (including the uncommitted `src/kurdish_nlp/pos` work),
`configs/pos/`, the shared `configs/ner/` pins and the reviewed data snapshot.
Do not assume a Git clone contains uncommitted work. Do not upload application
credentials or add weights/data to a source commit.

Example environment commands for that **later** T4 session, from its source root:

```bash
uv venv --python 3.12 /content/pos-venv
uv pip install --python /content/pos-venv/bin/python \
  -r configs/pos/requirements-t4-py312.lock.txt
```

Use the existing verified pretrained XLM-R encoder copy, with the five file
hashes in `configs/ner/encoder-v2.json`, at `/content/pos-encoder` or another
operator-provided path. The runner uses that argument and local-files-only
loading; no path is baked into exported model configuration. Do not substitute
the fine-tuned Sorani checkpoint or download replacement weights implicitly.

Preflight command template (currently exits **NO-GO before GPU access**):

```bash
PYTHONPATH=src /content/pos-venv/bin/python -m kurdish_nlp.pos.colab preflight \
  --snapshot /content/pos-data/new-reviewed-snapshot \
  --config configs/pos/colab-t4-v2.json \
  --encoder /content/pos-encoder \
  --run /content/pos-runs/kurmanji-pos-v2-NEW_ID \
  --backup /content/drive/MyDrive/KurdishNLP/POS-V2/kurmanji-pos-v2-NEW_ID
```

A future reviewed configuration must bind its new dataset hash and pass both
data-volume/group/dev gates and scientific approval. `preflight` checks the
pinned Linux x86_64 Python 3.12/CUDA 12.4/Torch 2.6.0+cu124/T4/CuPy runtime and
accelerate 1.4.0, verifies the local encoder, and checks disk space; it performs
no update. `train` uses the same arguments only in a later authorized task.

Backups retain **all** complete checkpoints; there is no silent pruning.
Each optimizer-boundary save is hashed, copied to a private staging directory,
verified and atomically published. Only then does the latest pointer advance.
Disk is checked before updates and backup copying (minimum 20 GiB free and a
model-size-dependent staging allowance). Plan total storage separately: a
~1.1 GB encoder can produce roughly 20 saves in the draft schedule, and Adam
states for unfrozen parameters add substantial space. A 20 GiB free-space gate
is not a promise that a whole run fits. A failed backup stops training and
preserves previous complete generations.

Full-state resume is implemented for this runner's own sealed checkpoints:

```bash
PYTHONPATH=src /content/pos-venv/bin/python -m kurdish_nlp.pos.colab resume \
  --snapshot /content/pos-data/new-reviewed-snapshot \
  --config /content/pos-config/reviewed-experiment.json \
  --encoder /content/pos-encoder \
  --run /content/pos-recovery/kurmanji-pos-v2-ORIGINAL_ID \
  --backup /content/drive/MyDrive/KurdishNLP/POS-V2/kurmanji-pos-v2-ORIGINAL_ID \
  --checkpoint /content/drive/MyDrive/KurdishNLP/POS-V2/kurmanji-pos-v2-ORIGINAL_ID/step-00000025-GENERATION
```

The recovery output must be new, with the same run id and identical data,
config/code, encoder, Python patch, libraries and hardware/driver identity.
It copies the sealed checkpoint without modifying it, then delegates full
optimizer/scheduler/scaler/RNG/cursor restoration to the pinned
[Trainer resume API](https://huggingface.co/docs/transformers/v4.49.0/en/main_classes/trainer).
`ignore_data_skip` remains false. Missing full state, incompatible identity,
or a legacy weights-only model fails; there is no warm-start fallback.
CUDA bitwise equality and the complete interrupted/resumed training behavior
still require a later authorized engineering test; no GPU update was run here.

## Tests and preserved applications

```bash
.venv-ner/bin/python -m pytest tests/test_pos*.py -q
.venv/bin/python -m ruff check src/kurdish_nlp/pos tests/test_pos*.py
.venv/bin/python -m ruff format --check src/kurdish_nlp/pos tests/test_pos*.py

# Existing Sorani model installation/serving regressions, with inference only:
.venv-ner/bin/python -m pytest tests/test_ner_deployment.py -q
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-ner/bin/python -m pytest \
  -c apps/api/pytest.ini apps/api/app/tests -q

cd apps/web
npm test
npm run typecheck
```

New POS tests use synthetic records/state bytes, never optimizer updates or
real encoder initialization. They cover source pinning, malformed CoNLL-U,
MWTs/empty nodes, leakage/group rules, deterministic snapshots, immutable
sources, held-out access denial, metric scale/alignment, subword masks,
checkpoint completeness/corruption/identity/tie handling, interrupted backup,
disk checks and the NO-GO-before-GPU gate. The real-data regression reads
annotations for counts/integrity only and checks historical evidence.

Measured results and remaining limits are recorded in the audit/plan. No model
weights, original datasets, existing notebooks, NER integration or application
source files were changed by the POS implementation.

Recorded verification for this phase:

- **33 POS tests passed**, using synthetic fixtures plus annotation-only real
  data integrity/history checks; no optimizer update or real encoder creation.
- **23 existing NER installation tests passed** (56 combined with POS).
- **71 API tests passed, 1 skipped** because MPS was unavailable to this sandbox
  process. The real Sorani CPU inference smoke and existing dialect/grammar
  routing regressions passed. No POS model was loaded or evaluated.
- **22 frontend tests passed**, and TypeScript checking passed.
- Relevant Ruff lint/format and Git whitespace checks passed.
- The live nine-file dataset snapshot reproduced byte-for-byte in a separate
  temporary directory; external source/policy/audit/manifest pins matched.
- SHA-256 comparison confirmed **218 existing source/app/config/dataset/cache/
  legacy-model files** unchanged. The POS README warning, ignore rules and
  updated/new POS documentation are the intentional existing-file edits.
- The real baseline and training gate probes both exited status 2 before
  fitting/model/GPU work, and wrote no baseline report, run or backup.

The CUDA runner and its dependency combination have not been exercised on T4
in this phase. Full-state integrity/control tests are not a claim of demonstrated
CUDA numerical or interrupted-training equivalence. The recommendation remains
NO-GO until data, scientific review and later engineering validation are resolved.
