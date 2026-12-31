# Kurdish NLP

Named entity recognition, part-of-speech tagging and dialect identification for Sorani
(Central Kurdish, Arabic script) and Kurmanji (Northern Kurdish, Latin script), with a
local web app. This is a bachelor's thesis project: data, protocol and results are meant
to be checkable.

## Status

| Component | State | Evidence |
| --- | --- | --- |
| Language ID, 7 classes | Validated | Test macro F1 99.65 (TF-IDF) and 99.46 (fastText); [details](docs/language-identification.md) |
| Sorani NER v3, 15 types | Validated on human labels; default in the web app | F1 59.44 on independent news (v2: 34.03) and 84.36 on the test part of its own corpus; [model card](docs/research/model-card-sorani-ner-v3.md) |
| Sorani NER v2, 15 other types | Validated on **lexicon-generated** labels only; fallback | Test entity F1 86.90 on such labels; [details](docs/sorani-ner-v2-deployment.md) |
| Kurmanji NER, 4 types | Validated on manual labels | Test entity F1 84.86; [results](docs/research/results-and-discussion.md) |
| Sorani POS, 8 tags | Validated | Test accuracy 93.86; a linear baseline reaches 94.87 |
| Kurmanji POS, 17 tags | Experimental; the web app uses the unified model, [chosen after the evaluation](docs/research/model-card-kurdish-unified-v2.md#why-it-is-the-default-for-kurmanji-parts-of-speech) | Test accuracy on UD 87.50 and on an independent set 82.06 (joint model: 79.00 and 79.57) |
| Unified model v2 for all tasks | Default for Kurmanji POS in the web app; experimental option for the other tasks | Against the joint model: Sorani NER +23.39, Kurmanji POS +8.10, Sorani POS +0.86, Kurmanji NER unchanged; [results](docs/research/data-centric-results.md) |
| One joint model for all tasks | Validated; default for Kurmanji NER and Sorani POS in the web app, fallback for Kurmanji POS | No measurable loss on three tasks, -1.31 on Kurmanji POS; [model card](docs/research/model-card-kurdish-joint-v1.md) |
| Distilled joint model | Experimental option in the web app | Kurmanji POS +3.30, Sorani POS +0.85 over the joint model; no gain on NER; [results](docs/research/distillation-results.md) |
| Sorani parser: parts of speech, features, dependencies | Experimental option in the web app; trained on **labels by an LLM** | LAS 81.45 and UPOS 96.22 on 500 human-verified sentences; a word list alone reaches UPOS 94.45; [results](docs/research/parsing-results.md) |
| Live speech translation: spoken English or Romanian to Sorani and Kurmanji subtitles | Experimental; runs locally on Apple Silicon. **Non-commercial use only** (NLLB-200) | Word error rate 6.14 (English) and 11.25 (Romanian), chrF++ 33 to 41; the subtitle is final about 3 seconds after the last word; no native speaker has rated the subtitles; [results](docs/research/speech-results.md), [architecture](docs/research/speech-architecture.md) |
| Lemmatization, Kurmanji dependency parsing | Not available | Historical v1 weights are missing |

See the [capability inventory](docs/research/inventory.md) for the full list and the
[research journal](docs/research/journal.md) for progress.

### How to read the Sorani NER scores

**v3** learned from sentences that people labelled ([Karim 2026](docs/research/datasets.md)). On other news with other guidelines it reaches
59.44 F1, on held-out text from its own corpus 84.36. Expect something in between. Organizations are its weak point.

**v2** learned from automatic labels.

The Adyan corpus was labelled automatically by matching a 12,030-entry lexicon; its authors
manually validated a random 30%. The 86.90 F1 therefore measures agreement with mostly
automatic labels, not with human judgement. A counting baseline that only memorizes the
training mentions already reaches 85.84 on development data, against 87.84 for the neural
model.

On AgaCKNER, a Sorani corpus labelled by two linguists, the same model reaches 33.99 F1 on persons,
places and organizations, against 87.41 on Adyan's own test set. Every other system trained on
Adyan does about as badly. Most of the false entities repeat errors in the training labels. See the
[results and discussion](docs/research/results-and-discussion.md).

Training that gives doubtful labels less weight raises this to 37.00 (joint model: 34.29, both without punctuation). That is an
improvement and still poor. See the [distillation results](docs/research/distillation-results.md). Human training labels raise it
to 59.41 with the same architecture. See the [data-centric results](docs/research/data-centric-results.md).

### Language ID scores

The test set comes from the same sources as the training data. The scores do not measure
accuracy on arbitrary real-world text.

### Historical v1 results

Kept only as a record. They are **not** valid baselines and must not be compared with the
results above.

| Model | Reported | Problem |
| --- | --- | --- |
| Sorani NER v1 | F1 88.17 | Trained and evaluated on the same file |
| Kurmanji POS v1 | accuracy 93.55, LAS 69.01 | Trained and evaluated on parts of the official UD *test* file; weights are missing. See the [audit](docs/kurmanji-pos-v2-data-audit.md) |

## Data

Sources are pinned by revision and SHA-256. Corpus text is not in Git. See the
[dataset cards](docs/research/datasets.md) for licenses, label quality and limitations.

```bash
pip install -e .
python -m kurdish_nlp.corpora fetch     # download pinned sources
python -m kurdish_nlp.corpora build     # build the frozen releases
python -m kurdish_nlp.corpora verify    # check them against the tracked hashes
```

The Sorani NER release and Dataset V1 have their own build steps, described in
[Sorani NER v2](docs/sorani-ner-v2.md) and [Language ID](docs/language-identification.md).

## Repository layout

```
src/kurdish_nlp/
  corpora/     pinned acquisition, frozen releases, transliteration
  langid/      language identification: data, models, calibration
  ner/         Sorani NER v2: data, training, deployment
  pos/         Kurmanji POS v2 data audit and preparation
  multitask/   shared-encoder training, evaluation, inference bundles
  distillation/ teachers, noise-aware training, controlled label noise, label review
  datacentric/ new data, teacher ensembles, trust weights, unified model
  parsing/     Sorani parser: tags, features, dependency trees
  speech/      live translation: voice detection, Whisper, NLLB, sessions, study
apps/api/      FastAPI service
apps/web/      Kurdish NLP Studio (React)
configs/       experiment definitions and hash locks
docs/research/ protocol, dataset cards, literature review, results, demonstration guide
tests/         unit and integration tests
```

`kmr_pipeline/`, `scripts/train.py`, `scripts/evaluate.py` and `project.yml` belong to the
historical v1 pipeline.

## Kurdish NLP Studio (local web app)

A FastAPI service (`apps/api`) in front of the trained models, and a React app
(`apps/web`) for language identification, named entities, part-of-speech tags and
Sorani sentence structure.
Sorani named entities use the verified v3 model when installed, otherwise v2, with lazy
loading, original-text offsets and interactive highlighting. The legacy NER and Kurmanji
grammar pipelines remain registered; unavailable models are reported honestly.
For the combined application use the pinned Python 3.12 environment and startup
commands in [the NER deployment guide](docs/sorani-ner-v2-deployment.md).

### Model files

The trained models are git-ignored and **not publicly hosted yet**, so a fresh
clone does not include them. The API expects the frozen experiment directory:

```
artifacts/langid/experiments/baseline-v1/
  selection.lock.json, experiment_manifest.json
  tfidf_lr/  inference.json, model.joblib, model.joblib.meta.json, evaluation*.json
  fasttext/  inference.json, model.bin, evaluation*.json
```

Copy it from a machine that has it, or point `KNLP_ARTIFACTS_DIR` at another
copy. Regenerating it means rebuilding Dataset V1 and rerunning Experiment 01
(see the Language ID documentation). Every artifact is hash-checked against its
inference spec and the selection lock before loading. The TF-IDF pickle loads
only under the scikit-learn version that saved it (1.9.1). A missing or
mismatched model is reported as unavailable; the app keeps running.

### Run

```bash
# Backend (Python 3.11+), from the repository root
python -m venv .venv && source .venv/bin/activate
# The fastText 0.9.2 source package needs these build steps on current toolchains.
pip install pybind11 setuptools wheel "numpy>=2,<3"
CXXFLAGS="-include cstdint" pip install --no-build-isolation fasttext==0.9.2
pip install -e '.[experiments]'
pip install -r apps/api/requirements.txt
uvicorn app.main:app --app-dir apps/api --port 8000

# Frontend (Node 22.12+), in a second terminal
cd apps/web
npm install
npm run dev            # http://localhost:5173, proxies /api to port 8000
```

Optional settings live in `apps/api/.env.example` and `apps/web/.env.example`
(artifact path, default model, text limit, CORS origins, API URL).

### Live translation

The page **Live** needs a Mac with Apple Silicon and an environment of its own, because MLX and whisper.cpp are not part of the other environments.
Follow the [demonstration guide](docs/research/demonstration.md#live-translation-with-a-real-microphone). Without these packages or models everything else works, and the page says what is missing.
No audio is stored.

### Test

```bash
cd apps/api && pytest                  # API, against the real models when present
cd apps/web && npm test                # components and flows (Vitest)
cd apps/web && npx playwright install chromium && npm run e2e   # end to end, starts both servers
```

## Citation

If you use this work please cite:

```bibtex
@misc{kurdish-nlp-2026,
  author    = {Tudor},
  title     = {Kurdish NLP Pipeline — Transformer-based NER and POS for Kurdish},
  year      = {2026},
  publisher = {GitHub},
  url       = {https://github.com/NuMaCheamaTudor/Kurdish-NLP}
}
```

## License

This project is licensed under the MIT License.
Corpora keep their own licenses, listed in the [dataset cards](docs/research/datasets.md).

## Sorani NER training on Colab

The [Colab notebook](notebooks/sorani_ner_v2_colab.ipynb) includes the T4
AMP accumulation/overflow correction and gradient checkpointing. Prepare its
matching code zip with `scripts/prepare_ner_colab.py` (default output:
`artifacts/ner/colab-stress-fix/sorani-ner-v2-code.zip`). Use a fresh run ID and
repeat all GPU preflights. See the [stress failure analysis](docs/sorani-ner-v2-colab-stress-fix.md);
T4 training capacity still requires Colab verification.
