# Kurmanji POS v2 data and historical experiment audit

2026-10-29. **NO-GO for XLM-R training/tuning.** No model was initialized,
no baseline was fitted and no held-out test predictions were made.

## Complete local inventory

| Resource | Train | Dev | Test | Interpretation |
| --- | ---: | ---: | ---: | --- |
| `data/raw/kmr_kurmanji-ud-*.conllu` | 20 | 0 | 734 | Sole unique labeled Kurmanji corpus |
| `data/langid/raw/ud/v2.18/kmr_kurmanji-r2.18.tar.gz` | 20 | 0 | 734 | Byte-identical cached release; not extra data |
| `data/langid/benchmarks/ud/v2.18/ud_kurdish.jsonl` | — | — | 754 kmr text records | Language ID export; lacks POS annotations |
| Historical notebook's `pos_*.spacy` | 587 | 73 | 74 | Derived entirely from official TEST; files absent locally |
| Legacy `model-best` / `model-last` | — | — | — | Models/metadata, not a dataset; transformer weights absent |

Repository/ignored-file and Git-history inventories found no additional real
Kurmanji CoNLL-U, POS DocBins or POS-labeled CSV/TSV resources. The only other
tracked `.conllu` is a synthetic test fixture. Sorani NER and cached Garrusi
(`sdh`) data are different tasks/languages. Git history has only the same two
Kurmanji raw filenames plus the fixture; the POS notebook entered history at
`f7bf934` with the test-repartition recipe. `data/processed/` has no POS DocBins.

Raw files match the cached UD r2.18 archive's members byte-for-byte. The
[official treebank](https://universaldependencies.org/treebanks/kmr_kurmanji/index.html)
and cached README/LICENSE identify fiction/Wikipedia sources and CC BY-SA 4.0.
All original bytes remain intact. No source was downloaded in this phase.

## Exact counts

| Statistic | Official train | Official dev | Official test |
| --- | ---: | ---: | ---: |
| Sentences | 20 | 0 | 734 |
| Syntactic words (integer IDs) | 242 | 0 | 10,017 |
| Surface tokens (MWT range counted once) | 242 | 0 | 9,946 |
| Multiword-token ranges | 0 | 0 | 71 |
| Empty nodes | 0 | 0 | 0 |
| UPOS tags observed | 15 | 0 | 17 |
| XPOS tags observed | 22 | 0 | 37 |
| Words with nonempty FEATS | 181 | 0 | 7,670 |
| Feature assignments | 604 | 0 | 25,847 |
| Distinct feature names, including Typo | 15 | 0 | 17 |
| Distinct feature=value strings | 29 | 0 | 43 |
| Distinct FEATS bundles, including `_` | 43 | 0 | 158 |

Test-label distributions here are integrity/inventory statistics, never model
performance or criteria for choosing hyperparameters. The fixed label inventory
comes from the UD schema, not held-out coverage.

| UPOS | Train words | Test words |
| --- | ---: | ---: |
| ADJ | 12 | 427 |
| ADP | 35 | 1,656 |
| ADV | 5 | 243 |
| AUX | 17 | 414 |
| CCONJ | 7 | 358 |
| DET | 6 | 217 |
| INTJ | 0 | 17 |
| NOUN | 81 | 2,572 |
| NUM | 5 | 213 |
| PART | 2 | 96 |
| PRON | 6 | 870 |
| PROPN | 13 | 429 |
| PUNCT | 32 | 1,247 |
| SCONJ | 5 | 199 |
| SYM | 1 | 2 |
| VERB | 15 | 1,027 |
| X | 0 | 30 |

Feature occurrence counts (one key assignment per word; multi-valued strings
such as `Gender=Fem,Masc` stay intact rather than being expanded):

| Feature | Train | Test |
| --- | ---: | ---: |
| AdpType | 31 | 1,562 |
| Aspect | 0 | 123 |
| Case | 103 | 3,805 |
| Definite | 83 | 2,466 |
| Degree | 7 | 353 |
| Evident | 3 | 169 |
| Gender | 107 | 4,099 |
| Mood | 25 | 1,289 |
| NumType | 5 | 213 |
| Number | 134 | 5,516 |
| Person | 26 | 1,830 |
| Polarity | 1 | 99 |
| PronType | 22 | 1,384 |
| Reflex | 1 | 218 |
| Tense | 25 | 1,300 |
| Typo | 0 | 2 |
| VerbForm | 31 | 1,419 |

The [machine-readable audit](kurmanji-pos-v2-data-audit.json) contains complete
UPOS/XPOS, feature=value and feature-bundle distributions, source groups,
validation findings and historical split-order identities.

## Structural validation and leakage

Both source files passed the implemented structural checks with **zero errors
and zero warnings**: ten fields, IDs/order, UPOS/FEATS syntax, basic heads/root/
connectivity/cycles, MWT ranges, empty-node structure, enhanced-edge references
and Unicode normalization. This does not certify every language-specific rule
of the external official UD validator, which was not run. The
[CoNLL-U specification](https://universaldependencies.org/format.html) is the
format reference.

No repeated sentence IDs, exact-word, NFC/casefolded word-sequence or exact
`# text` duplicates were found within or across official splits. A train/test
token-sequence similarity screen (length ratio and SequenceMatcher ratio each
at least 0.9, minimum five words) found no candidates. Semantic paraphrases
are outside that screen's guarantees.

All 20 training records share `wiki:wikibank.vislcg.txt`. Test has 395 Wikipedia
records from that stream plus 339 fiction records across 19 Sherlock fragments.
The shared stream is an **unresolved article/document-overlap risk**, not proof
of exact duplicate sentences. Article ids are unavailable; stream prefixes are
conservative group proxies. The old random split shared 16 such streams between
train and dev, including multiple fragments from one story.

Original annotation distinctions must survive preparation: `vblex` maps to
AUX/VERB; `x` maps to ADP/SCONJ and also X in test; `prn` maps to DET/PRON in
test. There is no safe one-to-one XPOS→UPOS lookup. Differences in feature/tag
coverage are not grounds to rewrite labels or tune against test.

The old notebook drops MWT/empty-node rows, inserts spaces after all words,
puts UPOS in both `token.pos_` and `token.tag_`, and discards comments.
`scripts/convert_ud.py` also omits FEATS/original spacing; its expected
`data/raw/train.conllu` and `dev.conllu` do not exist. The new snapshot keeps
source bytes plus original rows/comments/text and makes no fabricated raw-text
offset claim for non-concatenative MWT expansions.

## Historical 93.55% claim

`kurdish-pos-output (1)/PoS.ipynb`, code cell 2 (zero-based), loads the official
**test** file, shuffles using Python seed 42 and splits 80/10/10. Reconstructing
membership without model inference gives:

| Historical role | Sentences | Syntactic words |
| --- | ---: | ---: |
| Train from official TEST | 587 | 8,064 |
| Dev from official TEST | 73 | 953 |
| Derived test from official TEST | 74 | 1,000 |

Cell 7 runs:

```text
python -m spacy evaluate pos_output/model-last pos_dev.spacy --gpu-id 0
```

The saved output reports `POS 93.55`: spaCy's percentage display of token UPOS
`pos_acc`, evaluated on **development**, alongside `TAG 93.45`. The official
20-sentence train file was not that notebook's training pool. A notebook comment
calling the large file “mislabeled as test” does not change its upstream role.

**Independent score reproduction is not possible from the current artifacts.**
Both saved metadata files instead contain `pos_acc = 0.9313057158`
(93.13057158%); original converted DocBins and transformer weights are absent.
The notebook upgraded libraries without a complete lock. Saved models require
spaCy >=3.8.14; the working NER stack is 3.8.7. The recipe identifies intended
membership, but missing DocBins/checkpoint state prevent certifying the actual
scored token denominator or reproducing 93.55%. No reevaluation was attempted.

The saved best-model objective weights tag accuracy 0.4, morphology 0.2,
UAS 0.2 and LAS 0.2, with `pos_acc` weight zero. It is not pure UPOS selection.
`scripts/evaluate.py` is example inference, not a gold evaluator. The README's
figures are now explicitly historical and cannot serve as an untouched POS v2
held-out baseline. Historical exposure also limits claims about this project's
official-test corpus; a new independent final test is needed.

`scripts/train.py` invokes `configs/base.cfg` and writes `output/`; that config
uses a `tok2vec` pipeline and is not the notebook's XLM-R `pos_output/` recipe.
The notebook upgraded spaCy/spacy-transformers, then pinned transformers 4.46.3
and huggingface-hub 0.26.5; it did not freeze the entire runtime. POS v2 instead
prepares a separate Python 3.12 / Torch 2.6.0+cu124 / transformers 4.49.0 T4
environment. Its shared numerical-stack lock and accelerate 1.4.0 pin do not
change the working Studio/NER environment. No dependencies were installed or
upgraded for this POS audit.

## Additional labeled sources and licenses

| Candidate | License | Compatibility and safe role |
| --- | --- | --- |
| [Morad et al. 2024 repository](https://github.com/peshmerge/northern-kurdish-pos-tagging), gold data | CC BY-SA 4.0 per README | 136 sentences / 2,937 tokens; the [paper](https://aclanthology.org/2024.mwe-1.11/) uses it as **test**. Different segmentation and fine-grained tags including IZAFE; not an immediate training pool or direct UD benchmark. |
| Same repository's augmented UD | CC BY-SA 4.0 per README | Retagged/segmented original UD, including protected test content; not independent new training data. |
| [UD Persian Seraji](https://universaldependencies.org/treebanks/fa_seraji/index.html), official TRAIN | CC BY-SA 4.0 | Related-language supervised transfer candidate; different script/tokenization and tag usages. Pin/audit train only before admission. |
| [UD Turkish IMST](https://universaldependencies.org/treebanks/tr_imst/index.html), official TRAIN | CC BY-NC-SA 4.0 | UD transfer candidate with non-commercial restriction and distinct segmentation/morphology. |
| New rights-cleared Kurmanji UD annotation | Establish before admission | Independent documents, annotation/adjudication records and frozen roles; strongest route to new target train/dev and untouched final test. |

These sources were researched using primary sources, **not downloaded or
admitted to training**. The [catalog](../configs/pos/additional-sources-v2.json)
records exclusions and admission work. Unlabeled Wikipedia/Tatoeba/parallel
text, dictionaries, automatically tagged text and Language ID exports are not
additional gold POS training data. Preserve attribution/share-alike and any
non-commercial conditions; do not silently mix annotation schemes.

## Snapshot and recommendation

Snapshot: `data/pos/snapshots/kurmanji-pos-v2.0/`.
Content SHA-256:
`c07019078daf284e17f8c7ec0b08ce3a011fa78599e4f0f6b78f0cb488aefae6`.
The [snapshot pin](../configs/pos/snapshot-v2.lock.json) includes external
manifest/source-lock/policy/audit hashes. The new snapshot has 20 train records,
zero dev and the unchanged 734 audit-only test records; original datasets,
notebooks and model artifacts are unchanged.

**NO-GO:** do not train/tune XLM-R or its task head on this pool as a model-quality
experiment. Obtain licensed independent target-language train/dev and an
untouched evaluation boundary first. The baseline command refuses to fit
without dev, and the draft training command stops before CUDA/model access.
See the [updated plan](kurmanji-pos-v2-plan.md) and
[commands/verification](kurmanji-pos-v2-commands.md).
