# Sorani NER v2 integration report — 2026-10-29

Integrated the verified release into the existing FastAPI/React Studio. V2 is
preferred for Sorani entities; legacy NER and Kurmanji grammar remain registered
and explicitly selectable through the additive `task_model` request field.
Language ID selection, detection/abstention and its existing API fields are
unchanged. The UI retains the existing entity highlighting and code-point
offset table and now distinguishes installed/lazy models from loaded models.

## Artifact and portability result

- Found the supplied ZIP and provenance under `artifacts/models/`. The ZIP
  matched `69559e3ec773a2fdde2b932957a36456f03a96595b09944c06b7365e4b01d85a`;
  all 13 model files matched the original manifest before installation.
- Installed an independent bundle at `models/ner/sorani-ner-v2`, with the
  original model files and manifest preserved byte-for-byte. Installation and
  model directories are Git-ignored. The installer authenticates both the
  archive and provenance, rejects unsafe/incomplete members, stages locally,
  verifies the copy and refuses to overwrite existing installations.
- Confirmed the checkpoint serialization embeds its tokenizer, encoder config
  and fine-tuned XLM-R weights. In-memory inference overrides remove dependency
  on `/content/ner-encoder` and the Colab training paths. No base encoder is
  initialized, substituted or downloaded. Full hashes and pinned runtime
  versions are checked before deserialization; the API caches one model per
  process and serializes loading/inference.
- A relocated bundle loaded successfully in a new subprocess from another
  working directory with an empty Hugging Face cache and offline mode enabled.
  CPU and Apple MPS inference both produced `هەولێر → LOC` at `[9,15)` and
  `عێراق → COUNTRY` at `[18,23)` for the supplied example. The API also passed
  the example with an emoji prefix and corresponding code-point offsets.
- Original ZIP, manifest, notebooks, frozen dataset/config files and previous
  checkpoint/run/code artifacts retained their SHA-256 identities. Earlier
  uncommitted warm-start F1 fixes remain intact. No weights were downloaded,
  no training was launched, no production service was deployed and no commit
  was created.

## Validation

Verified on macOS arm64, Python 3.12.14, spaCy 3.8.7, spacy-transformers 1.3.9,
transformers 4.49.0 and PyTorch 2.6.0. The combined 77-package API/NER/Language
ID runtime is pinned in `configs/ner/requirements-inference-py312.lock.txt`.

- NER suite: **113 passed, 9 skipped**; skips require real CUDA hardware.
- Complete API suite: **72 passed**, including real CPU and MPS NER smoke
  tests, existing Language ID models and Kurmanji adapter/routing regressions.
  NER tests prohibit network connections, base-weight loading and training
  initialization, and verify lazy loading/cache reuse and original offsets.
- Frontend: **22 tests passed**; TypeScript and production build passed.
- Chrome browser suite: **10 passed, 1 skipped**, including real NER
  highlighting, dialect detection, classifier switching, RTL and mobile layout.
  The missing-NER browser case skips because this machine has v2 installed;
  missing-model behavior is covered by API and component tests.
- Relevant Ruff lint/format checks and Git whitespace checks passed.

## Remaining limits

Linux CPU and CUDA execution were not exercised on this Mac. Optional CUDA
dependencies and device selection are documented; validate them on the target
Linux machine before relying on that device. CPU is the default and MPS is
explicit opt-in. No new accuracy benchmark or broad cross-device numerical
equivalence claim is made from the smoke example. Python 3.12 is required;
training used patch 3.12.3, while inference was verified on patch 3.12.14.

Fresh-clone installation requires the private source ZIP and manifest; they
are intentionally absent from Git. The legacy Kurmanji pipeline's missing
weights remain unavailable rather than being replaced or simulated.

See [installation and exact startup commands](sorani-ner-v2-deployment.md).
The [Kurmanji POS v2 plan](kurmanji-pos-v2-plan.md) identifies the existing
20-train/734-test sentence split and requires resolving that data constraint
before a later training task. No POS training or corpus repartition occurred.
