# Sorani NER v2: portable local installation and Studio integration

The released model uses spaCy 3.8.7, spacy-transformers 1.3.9, transformers
4.49.0 and XLM-RoBERTa. Its pipeline is `transformer, ner` with these 15 labels:
COUNTRY, CURRENCY, DAY, EQUIPMENT, EVENT, LOC, MISC, MONTH, ORG, PER,
POLITICAL_PARTY, POSITION, RELIGION, SEASON and SPORT.

The source manifest records development entity F1 0.8783928845269131 and
held-out test entity F1 0.8690343235797781, selection at update 800 and stopping
at update 1400. These are fractions. They describe this release's frozen
segment evaluation, not document-independent or general real-world accuracy.
Original article identities were unavailable. Rare-label performance varies
substantially; the supplied manifest retains the per-label results.

## Source artifacts and verification

Place the two original files here on a new machine:

```text
artifacts/models/sorani-ner-v2-continued-best.zip
artifacts/models/sorani-ner-v2-continued-best-manifest.json
```

The installer pins both identities:

- Export ZIP SHA-256: `69559e3ec773a2fdde2b932957a36456f03a96595b09944c06b7365e4b01d85a`
- Original manifest SHA-256: `3adb13e33f015620d6bf0c0df7d1d61ef5fe0346da108063c646c8f52e67d4dc`

No code downloads model weights. Copy the verified private export from its
existing owner. Both source artifacts and installed weights are Git-ignored.
Do not commit or publish them with the application source.

## Python environment

Use Python **3.12**. Training used 3.12.3; local CPU and MPS inference were
verified on 3.12.14 on macOS arm64. The combined inference/API/Language ID
dependency lock is `configs/ner/requirements-inference-py312.lock.txt`. The
older `.venv` may use a different Python and does not supply this NER stack.

From the repository root, create a separate inference environment:

```bash
python3.12 -m venv .venv-inference
.venv-inference/bin/python -m pip install \
  pip==26.2.2 setuptools==84.2.1 wheel==0.48.0 pybind11==3.0.4
.venv-inference/bin/python -m pip install --no-build-isolation \
  -r configs/ner/requirements-inference-py312.lock.txt
.venv-inference/bin/python -m pip install --no-deps -e .
```

The build prerequisites and `--no-build-isolation` accommodate fastText 0.9.2's
source distribution. A C++ compiler is needed (Xcode command line tools on
macOS). The lock retains scikit-learn 1.9.1 for the existing TF-IDF artifact.
Language ID artifacts remain separate under
`artifacts/langid/experiments/baseline-v1`; missing classifiers do not prevent
NER with a manually selected Sorani language.

The Mac installation uses PyTorch 2.6.0 with CPU/MPS support and requires no
CUDA packages. For Linux CPU-only execution, install `torch==2.6.0+cpu` from
the official PyTorch CPU wheel index before installing the lock; it satisfies
the `torch==2.6.0` requirement. Optional Linux CUDA inference uses
`torch==2.6.0+cu124` from the official cu124 wheel index plus
`cupy-cuda12x==13.4.1` and `fastrlock==0.8.4`. Use a separate environment for
that platform. The loader accepts the CPU/CUDA local-version suffix while
requiring the pinned core versions. This change does not certify CUDA
inference on this machine or launch GPU training.

## Install and smoke-test

```bash
.venv-inference/bin/python -m kurdish_nlp.ner.deployment install \
  --archive artifacts/models/sorani-ner-v2-continued-best.zip \
  --manifest artifacts/models/sorani-ner-v2-continued-best-manifest.json \
  --destination models/ner/sorani-ner-v2

.venv-inference/bin/python -m kurdish_nlp.ner.deployment verify \
  --model models/ner/sorani-ner-v2

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv-inference/bin/python -m kurdish_nlp.ner.deployment smoke \
  --model models/ner/sorani-ner-v2 --device cpu
```

On an MPS-capable Mac, the same smoke command accepts `--device mps`;
`KNLP_NER_DEVICE=mps` selects it in the API. CPU remains the default.

Installation verifies the archive before reading it, checks every model file
against the pinned provenance manifest, rejects duplicate/unexpected members
and unsafe paths/symlinks, then atomically publishes a new bundle. It refuses
to overwrite an existing destination. An installation contains:

```text
models/ner/sorani-ner-v2/
  deployment.json      # installation recipe and encoder identity
  provenance.json      # byte-identical original manifest
  model/               # all 13 original model files, byte-identical
```

Use a new destination for another installation and change the server setting.
Copy this entire bundle to another machine rather than moving just `model/`.
There are no machine-specific paths in the installation receipt. No training
checkpoint, export, notebook, corpus, tokenizer or saved model config is edited.

## How portability works

The original `config.cfg` names `/content/ner-encoder`. The verified
`transformer/model` serialization already embeds the Hugging Face tokenizer,
XLM-R encoder configuration and **fine-tuned** state dict. The pinned
`HFShim.from_bytes` restores these embedded objects from local temporary files;
it does not need pretrained weights or a Hugging Face cache.

The deployment loader preserves the serialized bytes and supplies in-memory
inference overrides: an `embedded://` encoder identity, FP32 execution, local
files only, null training corpus paths/allocators and a standard logger. It
never calls `initialize`, `resume_training` or `AutoModel.from_pretrained`.
This resolves the Colab path without replacing trained weights with a base
encoder. The encoder identity records the repository's `encoder-v2.json`
revision `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089`; the released fine-tuned
bytes are independently authenticated by the export manifest.

The first inference hashes every installed model file before deserialization
and checks Python, library versions, component order, labels, architecture and
device. `/models` performs cheap installation discovery and reports
`installed` until actual loading succeeds; only then does it report `ready`.
One model instance is cached per server process with a load/inference lock.
Use one worker for local development to avoid duplicating XLM-R memory.
Restart after installing a model or correcting a failed load.

## Start the application locally

New environment, from the repository root:

```bash
KNLP_NER_DEVICE=cpu .venv-inference/bin/python -m uvicorn app.main:app \
  --app-dir apps/api --host 127.0.0.1 --port 8000
```

This checkout's existing `.venv-ner` was also provisioned with the combined
API/Language ID dependencies during verification. It can be started directly:

```bash
PYTHONPATH=src KNLP_NER_DEVICE=cpu .venv-ner/bin/python -m uvicorn app.main:app \
  --app-dir apps/api --host 127.0.0.1 --port 8000
```

In a second terminal:

```bash
cd apps/web
npm ci
npm run dev -- --host 127.0.0.1
```

Open `http://127.0.0.1:5173`, choose **Entities**, select **Sorani** explicitly
(or retain auto-detection when Language ID is installed), and enter:

```text
ئەمڕۆ لە هەولێر و عێراق کۆبوونەوەیەک بەڕێوەچوو.
```

The verified local CPU response includes:

| Text | Label | Start | End (exclusive) |
| --- | --- | --- | --- |
| هەولێر | LOC | 9 | 15 |
| عێراق | COUNTRY | 18 | 23 |

This example is an integration smoke test, not an accuracy benchmark. The
frontend retains its RTL-aware entity highlights, label legend, selection
details and offsets table. Offsets are Python Unicode code points into the
original input; JavaScript uses code-point segmentation, including astral
characters. No text normalization occurs before NER.

The existing endpoint accepts:

```bash
curl http://127.0.0.1:8000/api/v1/analyze \
  -H 'Content-Type: application/json' \
  --data '{"text":"ئەمڕۆ لە هەولێر و عێراق کۆبوونەوەیەک بەڕێوەچوو.","task":"entities","language":"ckb","task_model":"sorani-ner-v2"}'
```

Responses retain `entities.model`, `labels` and `entities[]` with text, label,
start and end, and add `entities.metadata` with the source SHA-256, run id,
selection/stopping updates, dev/test F1, encoder revision, device and offset
unit. The optional `task_model` chooses an NER/grammar implementation;
`model` continues to select the Language ID classifier. Since 2026-12-27 Sorani
NER v3 is preferred, and V2 answers when v3 is missing or damaged. `kurdish-ner-v1` and `kurdish-pos-v1` remain registered and selectable
when available. Dialect detection and abstention are preserved. A missing or broken
model that was requested by name yields the existing structured 503 errors; so does a
task without any working model.

Settings (also documented in `apps/api/.env.example`):

- `KNLP_NER_V2_MODEL_PATH`: bundle root; default `models/ner/sorani-ner-v2`.
  Empty disables v2. Relative settings resolve from the repository root.
- `KNLP_NER_MODEL_PATH`: existing legacy NER setting, unchanged.
- `KNLP_GRAMMAR_MODEL_PATH`: existing Kurmanji pipeline setting, unchanged.
- `KNLP_NER_DEVICE`: `cpu` (default), `mps` (opt-in on supported Macs), or
  `cuda` (Linux only). An unavailable requested accelerator returns an
  actionable error; it never silently changes devices.
- `KNLP_PRELOAD` controls the existing Language ID preload. V2 always remains
  lazy. After installation, discovery still distinguishes installed from ready.

## Verification commands

```bash
.venv-inference/bin/python -m pytest tests/test_ner*.py -q
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-inference/bin/python -m pytest \
  -c apps/api/pytest.ini apps/api/app/tests -q
cd apps/web
npm test
npm run build
KNLP_PYTHON=../../.venv-inference/bin/python npm run e2e
```

The real API smoke skips when the model/runtime is absent; its MPS variant
skips if the accelerator is unavailable to the process. When installed it
blocks network connections, base-weight loading and training initialization,
then verifies the supplied entities, astral-character offsets and cached model
reuse. Unit tests use explicitly synthetic bytes only for installation fault
cases. See the [implementation report](sorani-ner-v2-deployment-report.md) for
measured results and hardware limits, and the [Kurmanji POS v2 plan](kurmanji-pos-v2-plan.md)
for the proposed next phase.
