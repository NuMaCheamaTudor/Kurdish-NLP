# Methodology and architecture

The evaluation rules are in the [protocol](evaluation-protocol.md), the corpora in the
[dataset cards](datasets.md). This page explains how the system is built and why.

## From source to result

```mermaid
flowchart LR
  A[Pinned sources<br/>revision + SHA-256] --> B[Frozen releases<br/>leakage screening]
  B --> C[Training<br/>18 arms x 3 seeds]
  C --> D[Development scores]
  D --> E[Selection lock<br/>weight hashes in Git]
  E --> F[One test evaluation<br/>per locked run]
  E --> G[Inference bundle]
  G --> H[FastAPI] --> I[Studio]
```

Test data is reachable only through the selection lock. The code refuses a run that is not
in the lock and refuses to replace an existing test result.

## Model

```mermaid
flowchart TB
  T[Words] --> S[XLM-R subwords]
  S --> X[Shared XLM-R base encoder<br/>12 layers, word embeddings frozen]
  X -->|first subword of each word| N1[Sorani NER<br/>31 BIO labels]
  X -->|first subword| N2[Kurmanji NER<br/>9 BIO labels]
  X -->|first subword| P1[Sorani POS<br/>8 tags]
  X -->|first subword| P2[UPOS<br/>17 tags]
  X -->|mean over subwords| L[Language ID<br/>7 classes]
```

- **One linear layer per label inventory.** Kurmanji, Persian and Turkish POS share the UPOS
  head. The two NER corpora have different type inventories and the Sorani POS corpus has its
  own tags, so these get separate heads. Merging them would need label mappings that lose
  information.
- **One task per batch.** Only that task's head receives a gradient; the encoder receives all of
  them. No missing label has to be invented.
- **BIO decoding.** NER takes the best label sequence that is valid under BIO. This is a
  constraint, not a trained CRF.
- **Long inputs** are split into windows. No word is dropped.
- **Frozen word embeddings.** They hold 192M of the 278M parameters. On the 16 GB machine
  used here, freezing them took part in raising speed from 0.09 to 2.84 updates per second.
  Every arm uses the same setting.

## Training

| Setting | Value |
| --- | --- |
| Optimizer | AdamW, weight decay 0.01, gradient clipping 1.0 |
| Learning rate | encoder 5e-5 (selected on dev), heads 5e-4, linear warm-up over 10%, linear decay |
| Batch | 16 sentences of one task |
| Passes over the data | 3; more for the very small training sets (see the config) |
| Task mixing | shuffled batches in proportion to each task's size |
| Task weighting | equal |
| Checkpoint | the last one; no early stopping |
| Seeds | 1729, 42, 7 |

The batch plan is a pure function of the configuration and the seed. A saved state holds the
model, optimizer, scheduler, scaler and all random generators, is hashed, and is moved into
place only when complete. On CPU, a resumed run is tested to be bit-identical to an
uninterrupted one. GPU kernels are not guaranteed to be bit-reproducible.

## Distillation

A second study trains the same joint model with teachers. Its rules are in the
[distillation protocol](distillation-protocol.md). Architecture, data, batch plan and number of updates do not change.

```mermaid
flowchart LR
  subgraph F[Frozen specialists]
    T1[Sorani NER]
    T2[Sorani POS]
    T3[Kurmanji NER]
    T4[Kurmanji POS]
  end
  D[Training sentences<br/>of the joint model] --> F
  F -->|probabilities per word,<br/>computed once| S[(Soft labels)]
  D -->|given labels| L[Loss per word]
  S --> L
  L --> M[Student: shared encoder,<br/>five heads]
```

Teachers and student may split a sentence into different subword windows, so probabilities are stored per
word. The teachers run once, before training, and are not in memory while the student trains.

The noise-aware arm also decides how far each Sorani NER label counts:

```mermaid
flowchart TB
  W[Word with its given label] --> K[Kurmanji NER teacher<br/>as written and in Latin letters]
  W --> P[Sorani POS teacher]
  K -->|probability of a different<br/>entity group| R[Trust r, from 0 to 1<br/>averaged per word form]
  P -->|probability of a noun,<br/>person labels only| R
  R -->|weight r| G[Given label and<br/>Sorani NER teacher]
  R -->|weight 1 - r| H[Entity group from the<br/>Kurmanji teacher]
```

Neither of the two judges was trained on the labels in question. No label is replaced.

## Better data

A third study keeps the architecture and changes the training data. Its rules are in the [data-centric protocol](data-centric-protocol.md).

```mermaid
flowchart TB
  H[Human labels<br/>Karim, glossed narratives, UD relatives] --> S[Specialists, three seeds each]
  S --> E[Ensemble: mean of the<br/>three probabilities]
  W[Wikipedia sentences<br/>without labels] --> E
  G[Human-labelled sentences<br/>of another task] --> E
  E -->|probability of the label| T{Trust}
  G -->|human label of the same word<br/>excludes the predicted one| T
  T -->|weight, or zero| M[Shared model]
  H --> M
```

- **One spelling.** Sorani text writes the vowel ە in two ways. XLM-R shares no subword between them. New models read all Sorani text through
  `corpora/orthography.py`, in training, evaluation and the Studio. Labels and character positions do not change.
- **Trust** is the ensemble's probability of its label. It is zero below 0.5, and zero if the label contradicts what people wrote for the same word: for example, a
  person's name that starts on a verb. This closes the gap found in the second study, where the cross-task path carried teacher errors
  without any check. It did not raise the scores: the new teachers have no systematic errors that it could catch ([results](data-centric-results.md)).
- **Storage.** A run saves only the parameters it trained (about 345 MB). The frozen word embeddings come from the pinned encoder, and the Studio bundle is complete again.

## The Sorani parser

A separate model (`src/kurdish_nlp/parsing/`) uses the same encoder and training settings, one pass over Darbest, and four outputs that are trained together:

```mermaid
flowchart LR
  T[Words, normalized spelling] --> X[XLM-R, frozen word embeddings]
  X --> P[Part of speech<br/>17 tags]
  X --> F[Features<br/>685 combinations]
  X --> A[Biaffine score<br/>for each pair of words]
  A --> M[Maximum spanning tree<br/>with one root]
  M --> R[Relation of each word<br/>to its head, 41 labels]
```

- **The tree is exact.** 12% of the development sentences have crossing arcs, so the decoder is the algorithm of Chu, Liu and Edmonds, which allows them. UD permits one word under the root. If the best tree has
  more, every word is tried as the only one. A test compares the decoder with all possible trees of up to five words.
- **A sentence is never cut,** because a tree cannot be. Sentences above 160 subwords are left out of training (410 of 54,810). Up to 512 subwords can be analyzed.
- **Raw text.** The Studio splits text into words with the same rules as for the taggers. On Darbest's development part 99.5% of the words it produces are correct and it finds 99.8% of the words. A sentence ends at a full
  stop, question mark, exclamation mark or new line; a point after a single letter counts as an abbreviation. The scores in the tables use the given words and sentences.
- **Second check.** `python -m kurdish_nlp.parsing.audit` recomputes the scores with the official script of the CoNLL 2018 shared task.

## Live speech translation

A separate pipeline (`src/kurdish_nlp/speech/`) that shares no model with the ones above and trains nothing. Its design has a page of its own, the [architecture](speech-architecture.md), and its rules are in the
[protocol](speech-protocol.md).

- **Checkpoints are candidates, not choices.** Eight versions of Whisper and three of NLLB are registered with license, source and hash. Fixed rules pick among them on development data. The limits for time and memory were registered before the first measurement.
- **The same code runs everywhere.** The state machine of a session has no threads and no clock of its own. The server, the scored streams and the tests drive the same object.
- **Speech and translation share sentences.** FLEURS recordings are FLORES sentences read aloud. So the live subtitles can be compared with a human translation, and with the translation of what was really said. The difference is the cost of recognition.
- **Our own network for NLLB.** It was compared with the reference implementation in three ways: the scores of single subwords, the search on random models, and the published chrF++ of the authors on the same test set.
- **Latency is measured from outside,** by a client that sends sound at the speed of speech through the real WebSocket.

## Baselines

- **Lexicon.** POS: each word's most frequent training tag. NER: longest match against training
  mentions. It shows what memorization alone achieves.
- **Linear.** Logistic regression over the word, its affixes and shape, and two neighbours on
  each side, with the same BIO decoding.
- **CRF.** A linear-chain conditional random field over the same features. It also learns which
  labels follow each other.
- **TF-IDF with logistic regression, and fastText,** for language identification, from the frozen
  `baseline-v1` experiment.

## Statistics

Intervals come from resampling test sentences. System comparisons resample the same
sentences for both systems and average over seeds first. The four primary comparisons are
corrected with Holm's method. In simulations of two equally good systems (500 per setting, 46
to 2,145 sentences, accuracy and F1) the test rejected in 4.0% to 6.4% of cases, close to the
nominal 5%. Three seeds describe variation between runs but are too few
to infer the seed population, so every per-seed score is shown.

## Hardware and software

Apple M1 Pro, 16 GB unified memory, macOS 27; Python 3.12, PyTorch 2.6.0 (MPS),
Transformers 4.49.0. Training one arm of about 1,200 updates takes 7 to 12 minutes. A Colab
notebook covers CUDA with float16; it has not been run on a real GPU yet.

## Reproduction

```bash
pip install -e '.[ner]' scikit-learn==1.9.1 python-crfsuite==0.9.12 matplotlib
python -m kurdish_nlp.corpora fetch && python -m kurdish_nlp.corpora build
python scripts/ner_download_encoder.py
python -m kurdish_nlp.multitask run                  # all arms, all seeds
python -m kurdish_nlp.multitask.classical dev
python -m kurdish_nlp.multitask.crf dev
python -m kurdish_nlp.multitask.results dev
# After the selection lock is committed:
python -m kurdish_nlp.multitask test
python -m kurdish_nlp.multitask.classical test
python -m kurdish_nlp.multitask.crf test
python -m kurdish_nlp.multitask.external
python -m kurdish_nlp.multitask.propagation
python -m kurdish_nlp.multitask.punctuation          # added after the results
python -m kurdish_nlp.multitask.results test
```

The distillation study, after all runs above are finished:

```bash
python -m kurdish_nlp.distillation.teachers compare  # then: freeze
python -m kurdish_nlp.distillation run --config configs/distillation/controlled-noise-v1.json
python -m kurdish_nlp.distillation.controlled
python -m kurdish_nlp.distillation run
python -m kurdish_nlp.distillation run --config configs/distillation/ablations-v1.json
python -m kurdish_nlp.distillation run --config configs/distillation/combined-v1.json
python -m kurdish_nlp.distillation.results dev
python -m kurdish_nlp.distillation lock              # commit the lock before going on
python -m kurdish_nlp.distillation test
python -m kurdish_nlp.distillation test --config configs/distillation/ablations-v1.json
python -m kurdish_nlp.distillation test --config configs/distillation/combined-v1.json
python -m kurdish_nlp.distillation references
python -m kurdish_nlp.distillation.results test
python -m kurdish_nlp.distillation.posthoc           # scores without punctuation labels
python -m kurdish_nlp.distillation.figures
python -m kurdish_nlp.distillation.audit --weights
```

The data-centric study, after the distillation study. Karim and Darbest must be downloaded in a browser first; `configs/corpora/sources.lock.json`
lists the files and their hashes. The stopping rule of the [protocol](data-centric-protocol.md) decides which arms get more than the first seed.

```bash
python -m kurdish_nlp.datacentric run --seeds 1729   # specialists; then the seeds 42 and 7
python -m kurdish_nlp.datacentric.selection ner pos teachers
python -m kurdish_nlp.datacentric run --config configs/datacentric/text-v1.json
python -m kurdish_nlp.datacentric run --config configs/datacentric/darbest-v1.json
python -m kurdish_nlp.datacentric.selection ner pos  # again, now with all candidates
python -m kurdish_nlp.datacentric run --config configs/datacentric/unified-v1.json
python -m kurdish_nlp.datacentric run --config configs/datacentric/ablations-v1.json
python -m kurdish_nlp.datacentric run --config configs/datacentric/controls-v1.json
python -m kurdish_nlp.datacentric.selection unified ablations controls
python -m kurdish_nlp.datacentric lock               # commit the lock before going on
python -m kurdish_nlp.datacentric test
python -m kurdish_nlp.datacentric references         # earlier models on the new test set
python -m kurdish_nlp.datacentric.results
python -m kurdish_nlp.datacentric.posthoc            # added after the results
python -m kurdish_nlp.datacentric.audit --weights
python -m kurdish_nlp.datacentric.figures
```

The Sorani parser has its own lock:

```bash
python -m kurdish_nlp.parsing run
python -m kurdish_nlp.parsing lock                   # commit the lock before going on
python -m kurdish_nlp.parsing test
python -m kurdish_nlp.parsing results
python -m kurdish_nlp.parsing.audit conll18_ud_eval.py  # official script, not in this repository
```

The Sorani NER release and Dataset V1 must be built first with their own commands.
The `from-v2` arms also need the installed Sorani NER v2 model, which is not public.
