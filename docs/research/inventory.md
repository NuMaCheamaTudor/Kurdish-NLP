# Capability inventory

What exists, how far it is validated, and what is missing. Updated 2026-12-31.

- **Validated**: evaluated on held-out data under fixed rules.
- **Tested**: the code passes its tests; no quality claim is made.
- **Experimental**: evaluated on held-out data, but not good enough to rely on.
- **Missing**: not available.

| Capability | Sorani | Kurmanji | Notes |
| --- | --- | --- | --- |
| Language ID | Validated | Validated | 7 classes; test data comes from the training sources |
| NER | Validated on human labels: 84.36 F1 on the test part of its corpus, 59.44 on independent news ([v3](model-card-sorani-ner-v3.md)). v2, trained on lexicon-made labels, stays available (34.03 on the same news) | Validated (84.86 F1) | [Results](data-centric-results.md) |
| POS | Validated (93.86) | Experimental; 87.50 on UD and 82.06 on an independent set with the unified model, the default | The Kurmanji test sets are small. The default was [chosen after the evaluation](model-card-kurdish-unified-v2.md#why-it-is-the-default-for-kurmanji-parts-of-speech) |
| One joint model | Validated | Validated, except POS | [Model card](model-card-kurdish-joint-v1.md) |
| Unified model v2 | Experimental: Sorani NER and POS | Experimental: NER, and the default for POS | [Model card](model-card-kurdish-unified-v2.md) |
| Distilled joint model | Experimental | Experimental (82.72 on UD) | [Model card](model-card-kurdish-distilled-v1.md); exploratory study |
| Morphology and parsing | Experimental: LAS 81.45 on verified sentences, learned from an LLM's labels | Missing | [Results](parsing-results.md) |
| Live subtitles from English and Romanian speech | Experimental: chrF++ 40.48 and 35.78 | Experimental: chrF++ 34.29 and 31.44 | [Results](speech-results.md). External models, nothing trained here. Final 3.08 seconds after the last word (median), which misses our limit for near real time. Not rated by native speakers |
| Speech recognition for Kurdish | Missing | Missing | Whisper does not support it |
| Lemmas | Missing | Missing | v1 weights are lost and its evaluation was invalid |

| Infrastructure | State | Evidence or gap |
| --- | --- | --- |
| Pinned corpora and hashes | Tested | A fresh clone rebuilt four releases to identical hashes |
| Baselines without a neural network | Tested | Lexicon, linear and CRF, on development and test data |
| Resume after interruption | Tested | Bit-identical on CPU; on MPS equal losses and a largest weight difference of 4e-7 in a six-update check |
| Training on Apple MPS | Tested | Used for all runs so far |
| Training on CUDA with float16 | **Not run** | Two Colab notebooks with a preflight; no GPU has executed them |
| Test access gate | Tested | A run outside the lock is refused. Used once for the test evaluation; also rehearsed on synthetic data |
| Independent audit | Tested | Recomputes every score from saved predictions; checks overlap, hashes and configurations |
| Inference bundle for the joint model | Tested | `kurdish-joint-v1`, digest pinned; repeats its recorded dev predictions |
| Distillation from frozen teachers | Tested | With all weights at zero it repeats the joint model bit for bit on CPU; 19 students locked before evaluation; 698 scores recomputed |
| Data-centric study | Tested | 46 runs locked before evaluation; 556 scores recomputed by the audit; a rehearsal on synthetic data covers all steps |
| Sorani parser | Tested | Exact tree decoder; scores confirmed by the official CoNLL 2018 script |
| Review of suspected label errors | **Not done** | Form, protocol and scoring are ready; needs Sorani speakers |
| API and Studio | Tested | Multitask analyzers appear only when a bundle is installed. A missing or damaged default is replaced by the next model; a model chosen by name never is |
| Live speech pipeline | Tested | Scripted models in CI; real models, a fake microphone and a dropped connection in local browser tests |
| Rating of the translations by people | **Not done** | Blind forms, protocol and scoring are ready; needs native speakers of both dialects |
| Continuous integration | Tested | Python, neural CPU, API and web jobs |
