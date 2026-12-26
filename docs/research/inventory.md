# Capability inventory

What exists, how far it is validated, and what is missing. Updated 2026-12-26.

- **Validated**: evaluated on held-out data under fixed rules.
- **Tested**: the code passes its tests; no quality claim is made.
- **Experimental**: evaluated on held-out data, but not good enough to rely on.
- **Missing**: not available.

| Capability | Sorani | Kurmanji | Notes |
| --- | --- | --- | --- |
| Language ID | Validated | Validated | 7 classes; test data comes from the training sources |
| NER | Validated on lexicon-made labels; **poor on human labels** (33.99 F1) | Validated (84.86 F1) | [Results](results-and-discussion.md) |
| POS | Validated (93.86) | Experimental (80.73 on UD) | Kurmanji has almost no training data |
| One joint model | Validated | Validated, except POS | [Model card](model-card-kurdish-joint-v1.md) |
| Distilled joint model | Experimental | Experimental; best Kurmanji POS so far (82.72 on UD) | [Model card](model-card-kurdish-distilled-v1.md); exploratory study |
| Noise-aware Sorani NER | Experimental; best on human labels (37.00 F1 without punctuation), **still poor** | - | [Results](distillation-results.md); not installed |
| Morphology, lemmas, parsing | Missing | Missing | v1 weights are lost and its evaluation was invalid |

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
| Review of suspected label errors | **Not done** | Form, protocol and scoring are ready; needs Sorani speakers |
| API and Studio | Tested | Multitask analyzers appear only when a bundle is installed |
| Continuous integration | Tested | Python, neural CPU, API and web jobs |
