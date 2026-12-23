# Sorani NER v2: continued training and full-state recovery

The original `sorani-ner-v2-t4-20261022-104347` generation
`step-00006000-578fdaf6` is **weights only**. Its manifest explicitly says
`weights_only_no_optimizer_or_scheduler`. It cannot reproduce the old Adam
moments, LR schedule, scaler, sampler or RNG state. The procedure below starts a
**new experiment** from `model-last`. Its update counter starts at zero; the
historical step is provenance, not restored training state.

The original best checkpoint, development Entity F1 **0.8733 at logged step
5,400**, remains the baseline. Preparation verifies its serialized performance
metadata against that value (within rounding to four decimals), copies it into
the new run, and records every file hash. Selection replaces the new run's best
only on a **strictly higher** development F1, exceeding both the reported
0.8733 and the unrounded F1 stored in the baseline metadata. Ties/worse scores retain the
baseline. Early stopping defaults to 600 additional updates without improvement.
The original snapshot/Drive run is only read. There is no test inference in any
command in this procedure. Release verification still audits all frozen splits,
as before; training and selection consume only train/dev examples.

## Implementation and state contract

- `prepare-continued` verifies the whole source SHA-256 manifest, original run,
  generation, labels, frozen dataset identity and baseline metadata. It makes a
  new local `initial-model` and `baseline-model`, preserving source bytes. It
  records original generation/manifest/config/model hashes, actual initial
  parameter fingerprints, warm-start strategy, code identity and configuration
  differences. Never prepare inside the source snapshot or reuse a run ID.
- Warm-start loads the **whole serialized pipeline** using `spacy.load`. It never
  calls `initialize`, `init_nlp` or `resume_training` on the checkpoint. Transformer
  architecture/weights/HF tokenizer and spaCy tokenizer/vocabulary/NER moves/label
  mapping come from disk. Only training/paths/system sections are replaced.
- A **fresh** Thinc Adam optimizer updates both components. Default peak LR is
  `5e-6`, one quarter of the original `2e-5`; linear warmup lasts 200 updates and
  linear decay ends after at most 2,000 additional updates. Update 1 uses
  `2.5e-8`, update 200 reaches `5e-6`, and update 2,000 uses about `2.78e-9`.
  The positive first LR avoids a misleading zero-LR smoke update. This is a
  conservative starting experiment, not a claim of an optimal hyperparameter.
  Schedule parameters and completed-update position are explicit JSON state;
  there is no opaque Python generator to pickle or advance by guessing.
- Fresh encoder runs opt in using **`prepare --resumable`**. Default `prepare`
  retains the original notebook's weights-only logger, schedule and recovery
  cells. All `prepare-continued` runs use full state automatically. Follow this
  procedure's recovery commands for full-state runs; the original notebook's
  weights-only restore cells cannot restore optimizer state. Fresh resumable
  runs keep their original peak LR and
  20,000-update cap remain; update numbering, positive first LR, explicit epoch
  batching, checkpoint behavior and evaluation cadence are recorded differences.
  The old spaCy log step was zero-based; the new `updates` value is the number
  of successfully applied effective-batch optimizer updates. Dev evaluation is
  every 200 completed updates by default, plus the last update.
- Existing FP16 deferred-unscale/replay checks, bounded accumulation, loss/forward/
  named gradient/parameter checks, no-truncation/window-count checks, and
  non-reentrant gradient checkpointing run in preflight **and** production.
  Smoke checks actual initial source parameter equality and changes to both
  components. Failed numerical checks stop training with the existing diagnostics.
- Full-state generations contain `checkpoints/model-last`, selected `model-best`,
  pickle-free `.npy` Adam moments, per-parameter Adam counts, scalar optimizer/LR
  settings, full Thinc scaler scale/growth tracker/backoff/growth settings,
  Python/NumPy/Torch CPU/all CUDA RNG states, numerical update index, epoch,
  actual padded-batcher record order, next batch cursor, words seen, best F1/
  update, last dev scores and terminal/early-stop state. Thinc node and PyTorch
  shim IDs change on load; moments are remapped using validated stable graph
  positions, parameter names, shapes and dtypes, never reused by old numeric ID.
- Saves occur **only after a complete finite effective batch**, after evaluation
  when due. There is no in-flight gradient/overflow retry to restore. CuPy is
  deterministically reseeded from the saved NumPy/Torch state before every
  effective batch/overflow attempt, as in the existing numerical adapter; an
  opaque cuRAND handle need not be serialized. Work after the last complete
  generation is replayed after interruption, including partial updates.
- Generations use unique staging directories, flushed files, full checksums and
  a completion marker. Verified publication precedes atomic pointer replacement;
  local publication precedes synchronous Drive replication. File SHA-256 reads
  and transformer fingerprints use bounded buffers rather than loading an entire
  multi-GB file/parameter into an extra hash buffer. Previous generations
  are retained. A failed copy/write never replaces the last valid pointer.
  On Drive/FUSE, a rename/fsync is not a remote durability guarantee: every
  restore validates every byte and rejects incomplete generations.
- `resume` requires full state and exact code/config/runtime-policy/dataset/corpus
  hashes, Python patch/package versions, graph topology, CUDA device/runtime and
  recorded numerical backend settings. It restores RNG **last**, after loading
  the model and allocating moments. No warm-start fallback exists. A changed
  configuration requires a new experiment. The original weights-only run cannot
  pass these checks.
- `checkpoints/` is created **after** the fresh-run anti-resume guard and before
  spaCy serialization, including inside generation staging. Mutable convenience
  checkpoints are for selection/inference; resume always reads a verified
  generation. Completed generations and original run artifacts are never pruned.

Storage matters: after Adam allocation, one generation is approximately four
serialized model sizes (last + best + two moments), plus metadata/logs. Generation
zero has no Adam moments. With a roughly 1.1 GB pipeline, budget roughly 4.4 GB
per later generation on **each** of local disk and Drive. Default evaluation
and save cadence can produce 11 generations for a 2,000-update run. Provision
around 50 GB on each destination, plus encoder/source/smoke/convenience copies
and staging headroom; inspect actual smoke size and available capacity before
launch. This intentionally does not delete old artifacts to make room. Reduce
the planned cap/cadence in a **new prepared experiment** if capacity is insufficient.

## Prepare a fresh source capsule locally

The two existing notebooks may contain user edits. Build without changing them:

```bash
cd /Users/itservice/Documents/Kurdish-NLP
PYTHONPATH=src .venv/bin/python scripts/prepare_ner_colab.py \
  --skip-notebook-update \
  --output artifacts/ner/continued-training-20261028/sorani-ner-v2-code.zip
```

Use an unused output directory if that archive already exists. Upload the ZIP
and matching `.sha256` sidecar to
`MyDrive/KurdishNLP/NER-V2/input/`. The allowlist includes the new modules, all
NER tests, configuration/locks and this procedure; it excludes data, weights,
checkpoints, Drive contents and credentials. `code-manifest.json` records exact
working-tree file hashes. The installer/bootstrap script is also included.
For the original notebook workflow, omit `--skip-notebook-update` when building
an unused capsule; this updates both notebook transfer-identity cells together.
Do not change notebook hashes manually or train with an older capsule.

## Fresh Colab T4 session: setup and restoration

Select **Tesla T4**. Run the following Python cells. This standalone bootstrap
also works when retaining the existing notebook unchanged. It verifies the ZIP
against the locally generated sidecar before extracting a fresh checkout.

```python
from google.colab import drive
from pathlib import Path, PurePosixPath
from datetime import datetime, UTC
import hashlib, json, os, subprocess, sys, uuid, zipfile

drive.mount('/content/drive')
DRIVE_ROOT = Path('/content/drive/MyDrive/KurdishNLP/NER-V2')
RESUME_RUN_ID = None  # New experiment. Set to the NEW run ID for recovery.
PYTHON_VERSION = '3.12'
if RESUME_RUN_ID:
    state_root = DRIVE_ROOT / 'runs' / RESUME_RUN_ID / 'training-state'
    pointer = json.loads((state_root / 'latest.json').read_text())
    name = pointer['generation']
    assert '/' not in name and '\\' not in name and name.startswith('update-')
    generation = state_root / name
    complete_bytes = (generation / 'COMPLETE.json').read_bytes()
    assert hashlib.sha256(complete_bytes).hexdigest() == pointer['complete_sha256']
    complete = json.loads(complete_bytes)
    state_bytes = (generation / 'training-state/state.json').read_bytes()
    assert hashlib.sha256(state_bytes).hexdigest() == complete['files']['training-state/state.json']
    saved_python = json.loads(state_bytes)['versions']['python']
    PYTHON_VERSION = '.'.join(map(str, saved_python))
ARCHIVE = DRIVE_ROOT / 'input/sorani-ner-v2-code.zip'
EXPECTED = ARCHIVE.with_suffix('.sha256').read_text().strip()
assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == EXPECTED
REPO = Path('/content/ner-continued-code')  # must be fresh
assert not REPO.exists()
with zipfile.ZipFile(ARCHIVE) as z:
    manifest = json.loads(z.read('code-manifest.json'))
    expected_files = set(manifest['files']) | {'code-manifest.json'}
    assert len(z.namelist()) == len(expected_files)
    assert set(z.namelist()) == expected_files
    for name in expected_files:
        p = PurePosixPath(name)
        assert not p.is_absolute() and '..' not in p.parts and '\\' not in name
    for name, digest in manifest['files'].items():
        assert hashlib.sha256(z.read(name)).hexdigest() == digest
    z.extractall(REPO)
os.chdir(REPO)
subprocess.run([sys.executable, 'scripts/ner_colab_environment.py',
                '--repo', str(REPO), '--environment', '/content/ner-cu124',
                '--python-version', PYTHON_VERSION], check=True)
PYTHON = '/content/ner-cu124/bin/python'
ENV = dict(os.environ, PYTHONPATH=str(REPO / 'src'),
           HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
           TOKENIZERS_PARALLELISM='false', PYTHONHASHSEED='1729')
# CUDA libraries must be visible at process launch, before importing ML libraries.
probe = subprocess.check_output(
    [PYTHON, '-m', 'kurdish_nlp.ner.cuda_runtime'], env=ENV, text=True)
ENV.update(json.loads(probe))
def run_python(*args):
    subprocess.run([PYTHON, *map(str, args)], cwd=REPO, env=ENV, check=True)
run_python('-m', 'kurdish_nlp.ner.colab', 'environment')
```

The installer keeps the original Python 3.12 / spaCy 3.8.7 / spaCy Transformers
1.3.9 / Torch 2.6.0+cu124 lock and CuPy compatibility adapter. It does not mutate
the notebook kernel. The locked CuPy version is 13.4.1; an existing CuPy 14
installation uses the version-gated adapter described in
[sorani-ner-v2-colab-dlpack.md](sorani-ner-v2-colab-dlpack.md). Future resume
requires the same package/Python patch versions as the new run. The environment
receipt and `dependencies.txt` record them. Do not upgrade during a run.

Restore the unchanged source BIO file from the existing private input ZIP (or
set `SOURCE_UPLOAD` to the original `adyan.txt`). Build/verify the frozen release
using its official hashes; no alternate dataset is accepted. Restore/download
the pinned encoder once; training then uses offline loading.

```python
SOURCE_UPLOAD = DRIVE_ROOT / 'input/sorani-ner-v2-data.zip'
run_python('-c', '''
from pathlib import Path
from kurdish_nlp.ner.colab_artifacts import import_source, ensure_release
import_source(Path(__import__('sys').argv[1]), Path('data/ner/raw/adyan.txt'))
ensure_release(Path('data/ner/raw/adyan.txt'),
               Path('data/ner/builds/sorani-ner-v2.0'),
               Path('configs/ner/ner-v2.lock.json'), Path('configs/ner/policy-v2.json'))
''', SOURCE_UPLOAD)
run_python('-m', 'kurdish_nlp.ner.cli', 'verify')
```

For a **new warm-start experiment**, also restore the encoder and historical
weights below. Skip this cell when resuming the new full-state run.

```python
ENV['HF_HOME'] = str(DRIVE_ROOT / 'cache/huggingface')
# Download helper explicitly fetches only the pinned revision/checksummed files.
# Temporarily allow that helper network access if the private cache is empty.
download_env = dict(ENV, HF_HUB_OFFLINE='0', TRANSFORMERS_OFFLINE='0')
subprocess.run([PYTHON, 'scripts/ner_download_encoder.py'], cwd=REPO,
               env=download_env, check=True)
ENCODER = Path('data/ner/cache/encoder-path.txt').read_text().strip()
ORIGINAL_RUN = 'sorani-ner-v2-t4-20261022-104347'
GENERATION = 'step-00006000-578fdaf6'
SNAPSHOT = Path('/content/ner-original') / GENERATION
run_python('-m', 'kurdish_nlp.ner.checkpoints', 'restore-weights',
           '--drive-run', DRIVE_ROOT / 'runs' / ORIGINAL_RUN,
           '--generation', GENERATION, '--output', SNAPSHOT)
```

This command addresses the exact supplied generation, **not** `latest.json`.
Its complete manifest is checked before and after copying. It does not alter
original pointers, backup contents or receipts. Source restoration is optional
on later sessions that resume the new full-state run.

## Prepare, smoke, preflight and launch a new continued experiment

```python
RUN_ID = ('sorani-ner-v2-t4-continued-' + datetime.now(UTC).strftime('%Y%m%d-%H%M%S')
          + '-' + uuid.uuid4().hex[:8])
RUN = Path('/content/ner-runs') / RUN_ID
DRIVE_RUN = DRIVE_ROOT / 'runs' / RUN_ID
run_python('-m', 'kurdish_nlp.ner.colab', 'prepare-continued',
           '--snapshot', SNAPSHOT, '--original-run', ORIGINAL_RUN,
           '--generation', GENERATION, '--role', 'model-last',
           '--baseline-f1', '0.8733', '--run', RUN, '--drive', DRIVE_RUN,
           '--encoder', ENCODER, '--accumulate', '8', '--eval-batch', '8',
           '--mixed-precision', '--gradient-checkpointing',
           '--learning-rate', '0.000005', '--warmup', '200', '--updates', '2000',
           '--patience', '600', '--eval-frequency', '200',
           '--checkpoint-frequency', '200')
run_python('-m', 'pytest', 'tests/test_ner_colab_dlpack.py',
           'tests/test_ner_colab_numerics.py', 'tests/test_ner_resume.py',
           'tests/test_ner_training_state.py', '-q', '-ra')
for stage in ('smoke', 'stress', 'benchmark'):
    run_python('-m', 'kurdish_nlp.ner.colab', 'preflight',
               '--run', RUN, '--stage', stage)
run_python('-m', 'kurdish_nlp.ner.colab', 'gate', '--run', RUN)
```

Inspect `preflight-smoke.json`: `source_weights_equal` must be true, transformer
and NER fingerprints must both change after updates, FP16/checkpointing must be
active, inference serialization must roundtrip, and all updates must be finite.
Stress tests include the longest train examples, the existing train-only repeated
shape envelope, and longest-dev evaluation. Benchmark estimates timing, not
quality. These updates belong to disposable smoke models; production loads the
verified source again and creates another fresh optimizer. Gate results are
bound to the exact config/runtime policy. Failed preflights require a new run
for changed settings. They do not license dropping/truncating any records.

After inspecting storage capacity and the gate, explicitly run this cell to
launch training (nothing in setup/preparation launches full training):

```python
run_python('-m', 'kurdish_nlp.ner.colab', 'train', '--run', RUN)
```

Generation zero is backed up before the first optimizer update. Checkpoints then
appear under `RUN/state-checkpoints/` and `DRIVE_RUN/training-state/`. Preserve
`RUN_ID`. Training emits completed update count, current best F1 and generation
name; `metrics.jsonl` and `numerics.jsonl` retain scores/LR and numerical details.

## Resume the new experiment after an interruption

Use the **same source capsule**, pinned Python/package versions, CUDA runtime and
numerical backend settings. In a fresh T4 session, repeat the bootstrap with
`RESUME_RUN_ID` set to the new run ID, then the frozen-data restoration/verification
cell above. Bootstrap obtains the saved Python patch from hash-checked metadata
and passes it to the installer; an incompatible existing venv is rejected. A pretrained encoder download and the historical
weights-only snapshot are unnecessary for resume: the model/tokenizers and full
state are self-contained. Do not run `prepare` again or change config files.

```python
RUN_ID = RESUME_RUN_ID  # Set in the bootstrap cell before installing Python.
assert RUN_ID
DRIVE_RUN = DRIVE_ROOT / 'runs' / RUN_ID
RUN = Path('/content/ner-recovered') / RUN_ID  # must not already exist
run_python('-m', 'kurdish_nlp.ner.checkpoints', 'restore-state',
           '--state-root', DRIVE_RUN / 'training-state', '--output', RUN)
run_python('-m', 'kurdish_nlp.ner.checkpoints', 'verify-state',
           '--state-root', RUN / 'state-checkpoints')
run_python('-m', 'kurdish_nlp.ner.colab', 'resume', '--run', RUN)
```

Restore keeps the sealed generation under `RUN/state-checkpoints/` and creates
separate working metadata and convenience models. The saved train/dev DocBins
are intentionally omitted from Drive. `load_run`
rehydrates them from the already verified frozen release and requires their
original byte hashes. Runtime paths to old corpora/encoder in the saved config
are not used by the resume loop; it reads `--data` and the restored run directory.
`--data`, `--source`, `--lock`, run and Drive locations are configurable Paths.
Use one active writer/session per run; a local OS lock rejects concurrent writers
to the same checkout. A terminal checkpoint is for comparison/selection, not
further updates; use a new experiment for more fine-tuning. An interrupted final
Drive publication can be finalized from a local terminal generation without
applying another update. A deliberately new `prepare-continued` experiment may
also use a verified full-state source, explicitly discarding its optimizer state.

If the original local runtime still exists, resume directly with
`... colab resume --run RUN`; it uses the last verified local generation, which
can be newer than Drive following a failed replication. A corrupt latest pointer
or generation is rejected; there is **no automatic choice of older state**. To
recover an older verified generation, pass its directory as `restore-state --state-root` (instead of the pointer root),
restore into a fresh local directory, verify it, and invoke `resume` there. The restored run identity
and original Drive destination stay unchanged, and older backups remain intact.

## Compare against the original development baseline

```python
run_python('-m', 'kurdish_nlp.ner.colab', 'compare-dev', '--run', RUN)
```

This re-evaluates only the selected model on the frozen dev split and reports
`baseline_f1`, `baseline_exact_f1`, `selected_dev_f1`, both rounded-reference and
unrounded-reference deltas, and selected file hashes. Inspect
`best_update` in `run.json`: zero means the original baseline remains selected.
The generation preserves both best and last, so `model-last` can be worse than
the selected model. Selection/test/export remain separate, guarded existing
workflows. Do not evaluate the test split to decide whether to continue training.

## Verification and reproducibility limits

The new offline tests build a tiny XLM-R locally without downloads. They prove
all initial trained parameter values match the source, preserve tokenizer/NER
moves/labels, forbid initialization, create empty optimizer moments, and change
both components after updates. The interrupted-versus-uninterrupted CPU test
uses nonzero dropout, an interruption across an epoch boundary, evaluation that
consumes RNG, fresh graph IDs, and real spaCy/Thinc/HF updates. It requires exact
final parameter/moment/count/RNG/scheduler/scaler/selection/sampler equality.
An orchestrator integration test interrupts real training, restores a published
Drive-style generation, resumes to completion and retains a superior baseline.
Transaction tests cover copy/pointer failure, corruption, compatibility changes,
immutable previous generations, exact historical generation restoration, and
weights-only rejection. CUDA adapter entry-point tests include all new commands.

The real CUDA resume test uses FP16, accumulation and gradient checkpointing.
It checks model/moment closeness and exact RNG/count/scaler/sampler state, with
explicit tolerances for CUDA reductions. The existing six DLPack cases and two
CUDA numerical tests also require NVIDIA hardware. **Run them on Colab; local
CPU passes do not establish T4 memory/AMP/stream behavior.** A tolerance-test
failure requires investigation, not relaxed tolerances or warm-start fallback.

CUDA bitwise equality is not promised. Floating-point reductions, CuPy kernels,
CUDA libraries/drivers and attention implementations can differ. Resume validates
recorded execution settings and versions but cannot make nondeterministic kernels
deterministic. PyTorch also limits reproducibility across versions/platforms:
[PyTorch reproducibility guidance](https://docs.pytorch.org/docs/stable/notes/randomness.html).
Activation checkpointing preserves supported RNG streams during recomputation:
[PyTorch checkpoint documentation](https://docs.pytorch.org/docs/stable/checkpoint.html).
The supported production target remains the pinned single-process T4 workflow;
Kaggle/multiple GPUs/distributed training are not certified by these tests.

Local commands:

```bash
.venv/bin/python -m pytest -q
.venv-ner/bin/python -m pytest tests/test_ner_colab.py \
  tests/test_ner_colab_dlpack.py tests/test_ner_colab_numerics.py \
  tests/test_ner_data.py tests/test_ner_resume.py tests/test_ner_training_state.py -q
.venv/bin/python -m ruff check src/kurdish_nlp/ner/continued.py \
  src/kurdish_nlp/ner/training_state.py src/kurdish_nlp/ner/checkpoints.py \
  src/kurdish_nlp/ner/colab.py src/kurdish_nlp/ner/colab_artifacts.py \
  src/kurdish_nlp/ner/training.py src/kurdish_nlp/ner/colab_numerics.py \
  src/kurdish_nlp/ner/dataset.py \
  scripts/prepare_ner_colab.py scripts/ner_colab_environment.py \
  tests/test_ner_resume.py tests/test_ner_training_state.py tests/test_ner_colab_dlpack.py
```

The complete NER environment intentionally lacks unrelated language-ID experiment
extras; the main environment exercises those tests. No static type checker is
configured in this repository. Compile checks and Ruff cover the changed Python
files; runtime integration tests cover the pinned framework interfaces.

Local verification on 2026-10-28: main environment **258 passed, 16 skipped**;
pinned Python 3.12 NER suite **84 passed, 9 skipped**. The nine NER skips are
six real CuPy DLPack cases, two existing CUDA numerical cases and the new CUDA
resume test. The main environment covers language-ID experiment dependencies
that are absent from the NER environment. A full NER-environment repository run
also passed **240 tests**, with 11 skips, after exposing the already installed
`mwparserfromhell` pure-Python fallback through a temporary test-only PYTHONPATH;
no training dependencies were installed or changed for this check. Its two
additional skips are scipy/sklearn experiment suites covered by the main run.
Changed-file Ruff checks, formatting checks, Python compilation, documented
Python-cell compilation, `git diff --check`, and frozen release verification
passed. Repository-wide Ruff still reports six pre-existing findings in the POS
notebook and unrelated UD/training scripts. Existing notebook edits and prior
run/capsule artifacts were preserved. The private historical Drive backup is
not present locally; the restoration/preparation commands must verify it in
Colab. No full GPU training or test-set inference was launched.
