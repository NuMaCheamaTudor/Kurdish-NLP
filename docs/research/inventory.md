# Capability inventory

What exists, how far it is validated, and what is missing. Updated 2026-12-25.

- **Validated**: evaluated on held-out data under fixed rules.
- **Tested**: the code passes its tests; no quality claim is made.
- **Running**: experiments are registered and in progress.
- **Missing**: not available.

| Capability | Sorani | Kurmanji | Notes |
| --- | --- | --- | --- |
| Language ID | Validated | Validated | 7 classes; test data comes from the training sources |
| NER | Validated on lexicon-made labels | Running | [Model card](model-card-sorani-ner-v2.md) for Sorani |
| POS | Running | Running | Kurmanji has almost no training data |
| One joint model | Running | Running | 18 arms, 3 seeds |
| Morphology, lemmas, parsing | Missing | Missing | v1 weights are lost and its evaluation was invalid |

| Infrastructure | State | Evidence or gap |
| --- | --- | --- |
| Pinned corpora and hashes | Tested | A fresh clone rebuilt four releases to identical hashes |
| Baselines without a neural network | Tested | Lexicon, linear and CRF. Development scores exist; test scores wait for the lock |
| Resume after interruption | Tested | Bit-identical on CPU; on MPS equal losses and a largest weight difference of 4e-7 in a six-update check |
| Training on Apple MPS | Tested | Used for all runs so far |
| Training on CUDA with float16 | **Not run** | The Colab notebook has a preflight; no GPU has executed it |
| Test access gate | Tested | A run outside the lock is refused; the whole path is rehearsed on synthetic data |
| Independent audit | Tested | Recomputes every score from saved predictions; checks overlap, hashes and configurations |
| Inference bundle for the joint model | Tested | No bundle is exported yet |
| API and Studio | Tested | Multitask analyzers appear only when a bundle is installed |
| Continuous integration | Tested | Python, neural CPU, API and web jobs |
