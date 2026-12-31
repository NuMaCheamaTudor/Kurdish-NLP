# Research journal

Newest first. Each entry states what was done, what was tested and what it means.
Verdicts: **PASS** (validated), **CONDITIONAL PASS** (validated with a stated gap),
**NO-GO** (not usable as claimed).

## 2026-12-31: Milestone 14, live speech translation

- **Implemented:** the page *Live*. It turns spoken English or Romanian into Sorani and Kurmanji subtitles on this Mac, without a network and without storing audio. It is independent of all other models and routes; no default changed.
- **Registered first:** the protocol in `5a216be`, the choices in `2976295`, then one evaluation of each part. Six amendments before the lock, all from development data.
- **Result: recognition.** Word error rate 6.14 for English and 11.25 for Romanian on 1,530 recordings of read speech.
- **Result: translation.** chrF++ between 33.07 and 40.61 on 1,012 sentences. The two scores that Meta published are matched within 0.4 points.
- **Result: the live pipeline** loses 1.31 to 2.16 points against translating the true transcript. The translation model is the limit, not the recognizer.
- **Two of five expectations failed.** Romanian has 1.8 times the error rate of English, not twice. Its errors do not cost more in translation.
- **Mistakes found on the way:** a short encoder window makes the chosen Whisper repeat itself without end; MLX kept 4.5 GB of unused memory; our reading of the GPU load was out of date; a `.DS_Store` file of the Finder had disabled Sorani NER v2. All are corrected, the first three as amendments.
- **Limits:** nobody has rated the translations. Between 0.6 and 2.2% of them repeat a phrase many times. NLLB-200 allows non-commercial use only.
- **Result: waiting time.** The final subtitle comes 3.08 seconds after the last word (median), the first text after 2.00. We had set 3.0 seconds as the limit for the words "near real time". **It is missed by less than a tenth of a second, so we do not use them.** The other three limits are met. Another program was using 11% of the GPU.
- Verdict: **CONDITIONAL PASS.** The pipeline works and is measured on read speech. Its usefulness for Kurdish readers is unknown.

## 2026-12-28: Milestone 13, a new default for Kurmanji POS

- **Decision:** the unified model v2 is the Studio's default for Kurmanji parts of speech. All other defaults stay. The joint model is the fallback and can still be chosen.
- **This is a deployment decision after the evaluation, not a registered outcome.** The protocol has a rule for a new default for Sorani entities only. The project owner decided with the held-out scores in view.
- **Basis, already published:** +8.10 on UD Kurmanji and +2.39 on the independent set against the joint model, both intervals above zero. Slightly worse on the 25 Bezeyni sentences. See the
  [model card](model-card-kurdish-unified-v2.md#why-it-is-the-default-for-kurmanji-parts-of-speech).
- **Not done:** no training, no evaluation, no change to a protocol, lock, result file or bundle.
- **Implemented:** the server's model list now marks the default for each task. A default that proves damaged on first use hands over at once; before, the first request failed and only the next one used the fallback.
- Verdict: **CONDITIONAL PASS.** Routing and fallback are tested with the real models. The quality claim rests on small, known test sets.

## 2026-12-27: Milestone 12, better data for the models (M6)

- **Implemented and trained:** 54 runs. Six Sorani NER arms, four Kurmanji POS arms, one arm for Sorani POS, five shared models, two ablations and two controls. The protocol was registered in `746deb5`, all 46 candidate runs were locked in
  `92b91bb`, and then each was scored once.
- **Result: Sorani NER on independent human labels rises from 34.29 to 59.41 F1.** Precision on persons goes from 17.37 to 67.74. The cause is the training data: human labels instead of a word list.
- **Result: Kurmanji POS on UD rises from 79.42 to 87.52** in the shared model, and from 79.42 to 81.81 on the independent set.
- **Negative results.** Trust weights between tasks do not help. Automatic copies, more passes for the shared model, and an LLM's POS labels add little or nothing.
- **An expectation that failed.** Adyan as a second task gave +4.12 on AgaCKNER. Most of that is longer training, as an unregistered check showed.
- **Controls added during the study** (amendment A5): on development data the text helps Kurmanji POS beyond the longer training. For Sorani NER that is not shown.
- **Tested:** 556 scores recomputed by the second program, 54 weight files hashed, 18 browser tests with all real models.
- **Studio:** Sorani NER v3 is the new default by the registered condition; v2 is the fallback. The unified model is an experimental option.
- **Interruption:** the Mac slept for some hours and its battery ran low during one run. The run was paused and continued; its state and log are complete.
- **Limits:** AgaCKNER was known, organizations are still poor (42.31 F1), and our rule for choosing a shared model did not pick the best one on new text. Full account in the [results](data-centric-results.md).
- Verdict: **PASS** for Sorani NER v3 as the default. **CONDITIONAL PASS** for the unified model: its Kurmanji test sets are small.

## 2026-12-26: Milestone 11, a Sorani parser (M6)

- **Implemented:** parts of speech, features and dependency trees for Sorani, trained on Darbest (`src/kurdish_nlp/parsing/`). Five runs, 22 minutes each at full size. Details were registered in `ac14ac9`, weights
  locked in `62a95eb`, and only then were the 500 verified sentences read.
- **Result:** LAS 81.45, UAS 84.93, UPOS 96.22, UFeats 90.39 (three seeds). The official CoNLL 2018 script gives the same scores.
- **Finding: the tagging score is mostly memory.** Each word's most frequent tag already gives 94.45 UPOS, because 96% of the words were seen in training. On unseen words the parser reaches 87.05, the word list 47.29.
- **Tested:** the tree decoder against all possible trees of up to five words, CPU against GPU, resuming, padding, the API and a browser test with the real model.
- **Studio:** the Grammar view draws the tree for right-to-left text. The parser is an experimental choice, not the default.
- **Limits:** training labels by an LLM with unknown error rate; possibly dependent verification; non-commercial licence. Full account in the [results](parsing-results.md).
- Verdict: **CONDITIONAL PASS.** The parser works on verified sentences of the same treebank. We know of no independent Sorani treebank to confirm it.

## 2026-12-26: Milestone 10, new data and a third protocol (M6)

- **Five new releases**, pinned by hash: human Sorani NER (Karim 2026), POS derived from glossed Kurmanji narratives, UD Mukri and Zazaki, and unlabelled Wikipedia text for both
  dialects. All rebuild to the same hashes. See the [dataset cards](datasets.md).
- **Finding: 12,011 of 26,365 sentences in Karim's file are automatic copies** with swapped entities. The description does not say so. They never enter development
  or test data.
- **Finding: label noise in that corpus.** Repeated sentences disagree on 7.0% of their words.
- **Finding: KurCorpus 2B has no Latin-script text at all** (155,307,417 lines read), and most of it reads like translated books cut into lines. Not used. Wikipedia took its place.
- **Finding: two spellings of ە.** 17.2% of Karim's words use the older one, which the tokenizer cuts in two. New models read one spelling.
- **Darbest arrived later that day**, downloaded by hand: 69,000 Sorani sentences with parts of speech, morphology and dependencies. The labels come from an LLM; 500 sentences were
  verified by people and serve as test data. This makes a Sorani parser possible.
- **Not available:** CKL needs the authors' permission.
- **Defect found and fixed.** The list of held-out texts depended on which modules were loaded, so the Wikipedia text had not been compared with the two newest evaluation
  parts. No sentence overlapped. The list is now explicit.
- **Protocol** registered in `746deb5` before any model of this study was trained.
- Verdict: **PASS** for the data and the protocol.

## 2026-12-26: Milestone 9, noise-aware distillation (M5)

Exploratory study with its own [protocol](distillation-protocol.md). Full account in the
[distillation results](distillation-results.md).

- **Controlled experiment, 36 runs.** Human Kurmanji labels were damaged on purpose. After dictionary-like damage, a
  student repeats 97.29% of the false persons without a teacher and 97.76% with one. Confidence weighting changes nothing (97.88%).
  Trust weights with a referee bring F1 from 66.07 to 81.42; undamaged labels give 85.35.
- **Sorani NER on human labels.** Noise-aware training: +2.68 over the joint model (Holm p = 0.0040). It repeats fewer of the
  teacher's false persons (54.10% against 70.23%). It loses 6.49 points on Adyan's own test set, as predicted.
- **A result that did not survive a check.** The combined model gained 3.09 points on human labels. Without punctuation, which the
  joint model labels at random, the difference is -0.44. The noise-aware gain stays (+2.71). The check was added after the results were known and is
  marked as such.
- **Design flaw found.** Trust weights do not cover what the Sorani NER teacher says about POS sentences. Its errors return there.
- **Human review prepared, not done.** 400 words, a form that works offline, and scoring code wait for Sorani speakers.
- Verdict: **CONDITIONAL PASS.** The method helps, in a controlled experiment and on real text. Sorani NER stays poor (37.00 F1 at best), the
  test set was known, and no Sorani speaker has confirmed the trust values.

## 2026-12-26: Milestone 8, multi-teacher distillation (M4)

- **Completed study preserved.** 819 files are listed with their hashes in `configs/integrity/completed-study-v1.json`. All were hashed again at the end; none has changed.
- **Teachers frozen from development data**, by a rule written before they were compared.
- **19 students** (five arms with three seeds, four ablations). Locked in commit `3e060ba` before any held-out score, then evaluated once
  (`c156a8c`).
- **Plain distillation does not help.** No measurable change on three tasks, and -4.31 on Kurmanji POS (Holm p = 0.0020).
- **Teachers help on sentences of other tasks.** Kurmanji POS +7.64 over plain distillation, +6.76 on an independent set that no
  model had seen. Sorani POS +0.66.
- **Export.** The combined model, chosen before the evaluation, is an experimental option in the Studio. The bundle works alone and offline and repeats
  its recorded predictions (0 of 5,263 labels differ). Speed and size equal those of the joint model.
- **Verification.** All 698 recorded scores recomputed by independent code; all weight files match their hashes. Tests: main environment 408 passed
  and 24 skipped; neural 310 and 13; API 88; web 41; browser 15 passed and 1 skipped. CI passed on the lock and on the results.
- **Not run:** the Colab notebook on a real GPU.
- Verdict: **PASS** for the experiment. **NO-GO** for plain distillation as an improvement. **CONDITIONAL PASS** for cross-task teachers: three seeds and an
  independent test set agree, but that set has only 127 sentences.

## 2026-12-25: Milestone 7, training budget and cost

Exploratory, development data, one seed. Registered before the runs started; no test data was used.

- **Ten passes instead of three.** The joint model still matches separate models on both NER tasks and Sorani
  POS. On Kurmanji POS (UD) it falls to 68.60, against 82.64 for the separate model. We checked for an error in
  the code and found none: correct words go from 183 to 166 of 242, mostly nouns read as adverbs.
- **Cost.** The joint model needs a quarter of the storage of four separate models, slightly more training time,
  and the same time per sentence (about 32 ms on CPU).
- **Audit repeated on all 62 runs.** 300 development scores recompute exactly and every weight file still matches
  its recorded hash, after the test evaluation too.
- **Defect in the web app.** The panel listed all seven languages as supported for entities and grammar. It now
  lists the ones that have a model.
- Verdict: **PASS** as a robustness check. The ten-pass models are not validated for use.

## 2026-12-25: Milestone 6, test evaluation

Each of the 54 locked runs was evaluated once on test data, after the lock was in Git. Details are in the
[results and discussion](results-and-discussion.md).

- **RQ1.** The joint model matches separate models on both NER tasks and Sorani POS (differences +0.03,
  -0.37 and -0.05, all intervals include zero). On Kurmanji POS it loses 1.31 points (Holm p = 0.0016;
  the interval that also resamples seeds includes zero).
- **RQ2 to RQ4.** Sorani data does not improve Kurmanji POS beyond Persian and Turkish. The Sorani NER
  encoder hurts Kurmanji NER, by 7.98 points at 100 sentences. Romanization has no measurable effect.
- **RQ5, the main result.** On human labels every Sorani NER system falls to between 27.03 and 34.26 F1.
  Between 43% and 99.5% of the wrongly labelled words repeat the training labels; for Sorani NER v2 it is 87.6%.
- **Defect in the evaluation code.** The RQ5 script stopped at the first neural model from the shared code,
  because AgaCKNER has types that no model knows. The human labels were passed along although prediction
  does not need them. They are now removed first. The five results already written were kept, and no
  score was seen for the systems that had not run.
- **Defect in the exported model.** The bundle could not be loaded outside the training folder. The earlier
  test had replaced the tokenizer loader and hid this. The test now loads a real tokenizer.
- **Finding: punctuation.** Adyan has none, and the joint model labels it as entities (2,380 to 5,312 marks per
  run). An analysis added after the results shows that this explains the weakest run: 27.03 becomes 34.05. The
  registered scores are unchanged; the app now removes such labels.
- **Defect in the tables.** Score and comparison tables listed the seeds in different orders without saying so.
  They now share one order and name it. No value changed. Two registered metrics that were missing, recall on
  new names and accuracy on new words, were added.
- **Checks.** An independent recomputation of 234 test scores from saved predictions found no difference. Removing
  records that overlap the training pool does not change the comparison between joint and separate models.
- Verdict: **PASS** for the evaluation and for Kurmanji NER and Sorani POS. **CONDITIONAL PASS** for Kurmanji
  POS (experimental). **NO-GO** for claiming that any Sorani NER model here is accurate on real text.

## 2026-12-25: Milestone 5, development results complete

All 54 registered runs, three ablations and two budget runs are finished
([tables](results/dev.md), [errors](results/errors-dev.md)). No test data has been used.

- **One joint model costs little on three tasks.** Against separate models it scores 0.23 points
  lower on Sorani NER, 0.45 on Kurmanji NER and 0.09 on Sorani POS. All three intervals include
  zero. On Kurmanji POS (UD) it scores 4.27 lower (interval -8.10 to -0.56, Holm p = 0.09); that
  dev set has only 20 sentences.
- **The Sorani NER encoder hurts Kurmanji NER** at every training size: 7.0 points with 100
  sentences, 0.9 with all 6,223. With 100 sentences it adds spurious entities (276 against 213) and
  wrong types (277 against 175).
- **Persian and Turkish help Kurmanji POS, Sorani hardly does.** Without any Kurmanji training data,
  the two donor languages reach 79.20 on UD; Sorani with Kurmanji reaches 57.71. The Sorani
  corpus has its own eight-tag label set, so this does not separate language from tag set.
- **Finding that changes the reading: three passes are too few on Sorani.** With ten passes, Sorani
  NER rises from 81.63 to 85.70 and Sorani POS from 93.27 to 94.37 (one seed). The neural
  models then match the linear baseline, which they trail by 3.5 and 0.9 points in the
  registered runs. Earlier entries looked for the cause in the labels and in the tokenizer;
  the training budget explains most of it.
- **Weighting.** Learned loss weights change nothing measurable. Equal batches per task cost 5.5
  points on Sorani NER.
- **Checks before the lock.** All 59 weight files match their hashes, 278 scores recompute exactly,
  and four reloaded models repeat every saved label on MPS.
- Verdict: **PASS** for the development phase.

## 2026-12-25: Milestone 4, internal research audit

Done before the selection lock and before any test prediction.

- **Predictions and metrics.** An independent implementation recomputed every reported dev score
  of the 28 runs finished by then from their saved predictions, with no difference. All weight
  files match their recorded hashes. The official KuNER and UD test files are unchanged,
  token for token.
- **Leakage.** No held-out sentence of five or more words occurs verbatim in the training data of
  its own task. 5.3% of the Adyan test records share half of their five-word sequences with the
  training pool. Removing such records from dev moves NER scores by at most 0.3 points, and
  about equally for every system.
- **Baselines checked.** The best linear penalty lay on the edge of its grid on four of five pools.
  The grid was widened; the same penalties won, so the earlier scores stand. A CRF was added. It
  is the stronger baseline for Kurmanji NER (78.35 against 76.37), the linear model for
  Sorani NER (85.10 against 83.64) and Sorani POS (94.19 against 93.56).
- **Defect in the statistics.** Intervals covered only sentence sampling. A second interval now
  resamples seeds too.
- **Main finding: many of Adyan's person labels are wrong.** At least 22% of its PER tokens are on
  words that linguists usually leave unlabelled, such as "said" and "more". Another 16% are on
  words that they give another type, such as "Kurdistan". The first idea, that the labels are
  inconsistent, was wrong: they repeat the same errors consistently ([details](datasets.md)).
- **Correction: long subword splits explain little of the Sorani deficit.** The entry below suggests
  that they are the cause. We compared the neural model with the CRF on words of one or two
  subwords and on longer ones, at equal shares of known words (dev, three seeds). The
  neural model's relative loss on longer words is 0.2 points on Kurmanji NER, 0.5 on Sorani POS
  and 2.1 on Sorani NER (accuracy per word; for NER, on entity words only). The Sorani NER value may be a
  real cost, but it is smaller than the gap to the linear model in F1 (3.5).
- **Evaluation path rehearsed.** The documented commands, from training to the test tables, now
  run in an automated test on synthetic data. Changed weights never reach the test set.
- **Significance test checked.** With two equally good simulated systems, the paired bootstrap
  rejects in 4.0% to 6.4% of cases at the 5% level.
- **Documentation errors fixed.** The study has 18 arms, not 17. Adyan does have a confirmed
  license, CC BY 4.0. "The same number of passes" was not exact for Kurmanji POS.
- Verdict: **PASS** for data handling and metrics. **CONDITIONAL PASS** for every Sorani NER score,
  which measures agreement with a corpus that has systematic label errors.

## 2026-12-23: Milestone 3, multitask experiments (running)

- Protocol registered before any test prediction, with amendments logged.
- Learning rate chosen on Kurmanji NER dev F1, seed 1729: 84.90 at 2e-5, 85.85 at 5e-5.
- **MPS finding.** Batches with varying shapes trained at 0.09 updates per second and used
  17.7 GB. Fixed shapes, regular cache release, frozen word embeddings and fused AdamW
  together gave 2.84 updates per second and 2.3 GB.
- **Reproducibility finding.** `single-kmr-ner` with seed 1729 repeats the 5e-5 pilot exactly in
  configuration and code. It scored 85.56 instead of 85.85 on dev. Training on MPS is not
  bit-reproducible, so differences of about 0.3 points between single runs mean nothing.
- **Early dev observation.** With 6,223 training sentences, the neural Sorani NER model
  (81.63, seed 1729) scores below the lexicon baseline (83.86). Its recall is 87.10 for mentions
  seen in training and 24.95 for unseen ones. Lexicon-made labels favour memorization, but
  three passes with frozen word embeddings may also underfit. The settings were not changed
  after seeing this.
- **Tokenizer finding.** Sorani POS shows the same pattern (93.27 against 94.19 for the linear
  model, seed 1729). An encoding error was ruled out: there are no unknown tokens and every
  word has a representation. XLM-R splits Sorani into 3.52 (NER) and 3.23 (POS) subwords per word,
  against 1.67 and 1.76 for Kurmanji. For 17% to 23% of Sorani words the first subword is a bare
  word marker. Pooling over all subwords of a word is a promising follow-up. It was not
  added to this study after seeing results. (Measured on up to 500 dev sentences per task.)
- **Defect found and fixed.** The first `joint` run failed on its first language-ID batch. No test
  had trained that head. A new test now trains and evaluates every registered arm with a
  tiny encoder; it fails on the old code. The finished runs are unaffected (see the
  protocol amendment).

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
