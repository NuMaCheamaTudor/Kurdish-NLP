# Research journal

Newest first. Each entry states what was done, what was tested and what it means.
Verdicts: **PASS** (validated), **CONDITIONAL PASS** (validated with a stated gap),
**NO-GO** (not usable as claimed).

## 2026-12-23: Milestone 3, multitask experiments (running)

- Protocol registered before any test prediction, with amendments logged.
- Learning rate chosen on Kurmanji NER dev F1, seed 1729: 84.90 at 2e-5, 85.85 at 5e-5.
- **MPS finding.** Batches with varying shapes trained at 0.09 updates per second and used
  17.7 GB. Fixed shapes, regular cache release, frozen word embeddings and fused AdamW
  together gave 2.84 updates per second and 2.3 GB.

## 2026-12-23: Milestone 2, corpora, CI, inference and Studio

- Four training releases and one external evaluation release, all pinned and hashed. A fresh
  clone from GitHub rebuilt the four training releases to identical hashes.
- **Finding: Adyan is a silver corpus.** Its labels come from a lexicon. Classical dev results
  support this: memorizing mentions gives 85.84 F1, a linear model 87.29, XLM-R v2 87.84.
- **Finding: 34% of the Sorani POS passages were exact repeats** (2,636 of 7,687). Splitting
  without merging them would have put copies on both sides.
- **Finding: the language-ID dataset builder was missing from Git.** A generic `build/` ignore rule
  hid 5,128 lines, so a fresh clone could not import it. Continuous integration exposed it.
- Studio: POS view, confidence, analyzer choice, side-by-side comparison and export.
- Tests: main environment 335 passed and 18 skipped; API 77 passed and 3 skipped; frontend 28
  passed. All ten applicable browser tests passed, but not in one run: two timed out while
  the GPU was training and passed when repeated alone.
- Verdict: **PASS** for data, CI and code. The new models themselves are not yet validated.

## 2026-12-23: Milestone 1, reconciliation

- Existing uncommitted work on Sorani NER v2 deployment and Kurmanji POS v2 data was tested
  and merged to main (`81a8702`).
- A test-order bug was fixed: one test left a global spaCy patch active for later tests.
- Sorani NER v2 scores (dev 87.84, test 86.90) were read from the release manifest. The test
  set was not evaluated again.
- Kurmanji POS v1 (93.55%) was confirmed as not comparable: it was trained and evaluated on parts
  of the official UD test file, and its weights are missing. **NO-GO** as a baseline.
- Verdict: **PASS**.
