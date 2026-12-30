# Evaluation protocol: live-speech-v1

Written 2026-12-29, before any scored benchmark of this study. It is a separate study and changes nothing in the earlier ones. Later changes go
to the amendment log at the end. The settings are in `configs/speech/live-v1.json`, the code is `src/kurdish_nlp/speech/`.

The system listens to Romanian or English and writes Sorani and Kurmanji subtitles, on one Mac and without a network. Nothing is trained here.
We choose among existing checkpoints and measure the result.

## Questions

- **S1.** How accurate is local speech recognition for Romanian and English, and which checkpoint is the best one that is fast enough on this Mac?
- **S2.** How good is the translation into Sorani and Kurmanji, from English and from Romanian?
- **S3.** How much does the live pipeline lose against translating the true transcript?
- **S4.** How long does a viewer wait for the first text and for the final subtitle, and what does the system cost in CPU, GPU and memory?

## Data

| Release | Content | Role |
| --- | --- | --- |
| `speech-fleurs-v1.0` | FLEURS, sentences read aloud. English: 394 dev and 647 test recordings. Romanian: 387 and 883 | dev: choices and timing. test: results |
| `translation-flores200-v1.0` | FLORES-200 in English, Romanian, Sorani and Kurmanji: 997 dev and 1,012 devtest sentences | dev: choices. devtest: results |

- **Every sentence in the FLEURS dev and test parts belongs to FLORES devtest.** We checked all 500. A recording therefore has a human translation in both dialects, which S3 needs. It also means that
  choices on FLEURS dev must not look at Kurdish references. They do not: the **Kurdish side of devtest stays closed until the lock is committed.**
- FLORES devtest is eligible as test data. Its authors kept it out of NLLB's training data, and no model of this project has seen it. FLORES dev was their development set, so scores on it can be too high. We use it for choices only.
- We cannot verify that FLORES sentences, which come from public Wikimedia pages, never appeared in the training data of Whisper or NLLB in some form.
- Licenses: FLEURS CC BY 4.0, FLORES-200 CC BY-SA 4.0.

## Checkpoints

All are pinned by revision and SHA-256 in `configs/speech/checkpoints.lock.json`, with license and source. Whisper: MIT. Silero VAD: MIT. **NLLB-200: CC BY-NC 4.0, non-commercial use only.**

- *Recognition*: eight Whisper checkpoints for whisper.cpp, from `base` (148 MB) to `large-v3` with 5 bits (1,081 MB).
- *Translation*: NLLB-200 distilled 600M on MLX, with 16, 8 and 4 bits. The converted model keeps the 31,546 output subwords that Kurdish needs of 256,206. The list was made from our own training releases, not from FLORES.

## Known before the registration

Trials on two FLEURS dev recordings and at most 100 FLORES dev sentences showed that the parts work and roughly how fast they are:

- Whisper `large-v3-turbo` needs about 1 second for a 6-second recording, and about 0.35 seconds when the encoder reads a shorter window. `base` was unusable on the Romanian recording.
- NLLB on CTranslate2 (CPU, 8 bits) needed 1.1 to 1.7 seconds per sentence for two languages, PyTorch 2 to 10 seconds, MLX 0.2 to 0.5. PyTorch 2.6 with 16 bits on Metal gave wrong output. MLX agrees with the reference
  implementation (largest logit difference 0.02), so the study uses MLX only. Rough chrF++ scores on 25 dev sentences were seen for all three precisions; 4 bits looked worse.
- NLLB does not know typographic quotes and dashes. We replace them as its authors do.

## Choices, on development data only

1. **Recognition checkpoint.** 100 sentences per language, one recording each, greedy search. *Eligible*: the 95th percentile of the time for one recording of 4 to 14 seconds is at most 1.5 seconds, and peak memory is at most 3,000 MB.
   Among the eligible ones the lowest mean of the two word error rates wins; within 0.5 points the smaller file wins.
2. **Recognition setting** of that checkpoint: greedy, greedy with the short window, or beam search with 5. Lowest mean error rate; within 0.3 points the faster setting wins.
3. **Translation.** 200 FLORES dev sentences, three precisions, greedy or beam 4. Highest mean chrF++ of the four directions; within 0.5 points greedy search wins over beam search, then the smaller file. Drafts of
   unfinished sentences always use greedy search.
4. **Pause that ends a segment**: 400, 600 or 800 ms, on 100 sentences per language played as streams with pauses of 0.8 to 2 seconds. We compare the translation of the live text with the translation of the *true transcript* (chrF++, mean of the four
   directions), because the human references are closed. Highest agreement; within 1.0 point the shorter pause wins.

All other settings are fixed as they are in the code: they were set by hand, without a comparison. ~~Partial text always uses the short window.~~ Changed by amendment A1.

## Held-out evaluation

The choices are committed in `configs/speech/selection-v1.lock.json` together with the hashes of the code. Then each part runs once.

| Part | Data | Systems |
| --- | --- | --- |
| Recognition (S1) | All 1,530 FLEURS test recordings | the chosen checkpoint and `small-q5_1` as a small reference |
| Translation (S2) | All 1,012 devtest sentences, four directions | the chosen model |
| Live pipeline (S3) | 200 test sentences per language as streams, language detected automatically | live text and its translation; translation of the true transcript |

**Scores.** Word error rate after Whisper's published normalizers (English: with spelling and number rules; Romanian: case and punctuation only, one form for ș and ț). Numbers written as words count as errors in Romanian if the reference has digits.
Translation: chrF++ as published for NLLB, and BLEU. Intervals are 95% bootstrap intervals over sentences; several recordings of one sentence stay together.

**Outside check.** Meta published 40.5 (English to Sorani) and 36.1 (English to Kurmanji) chrF++ for this checkpoint on devtest. Our scores should be close, otherwise our conversion is suspect.

## Latency and resources (S4)

Measured through the real server and its WebSocket, with 20 dev sentences per language sent at the speed of a microphone. All of partial text, drafts and both target languages are on, which is the most expensive setting.

| Measure | Definition |
| --- | --- |
| Time to first text | From the first speech frame of a segment to the arrival of its first text |
| Time to first subtitle | From the same moment to its first translation, usually a draft |
| Delay of the final text and subtitle | From the last speech frame of a segment to the arrival of its final text, and of its last translation. The pause that the system waits for is included |
| Real-time factor | Computing time divided by the length of the audio, when the same stream is sent as a file |
| Resources | CPU, memory footprint and GPU load twice per second. The GPU load is that of the whole Mac, so the load of other programs before the run is reported with it |

**Claim.** We call the system *near real time on this Mac* only if the real-time factor is below 1, the median delay of the final subtitle is at most 3 seconds and its 95th percentile at most 5, and the median time to first text is at most 2 seconds. We set these limits ourselves, before
measuring. They say nothing about other computers.

Also reported: false subtitles in one minute each of six artificial sounds without speech.

## Evaluation by people

Automatic scores for Kurdish are weak evidence: chrF++ rewards surface overlap with one reference, and both dialects have several spellings. We prepare a blind form for native speakers with 50 devtest sentences per dialect: the system's translation and the human
reference in random order, rated for meaning and for fluency from 1 to 5. **No rater is available at the time of writing.** Until somebody has filled it in, the study makes no claim about how usable the subtitles are.

## Expectations, written before the runs

1. Romanian has at least twice the error rate of English.
2. The larger checkpoints win clearly on Romanian; the precision of the weights hardly matters.
3. Sorani and Kurmanji are translated better from English than from Romanian.
4. Recognition errors cost more in translation for Romanian than for English.
5. Waiting for the pause and the final transcription make up most of the delay, not the translation.

## Known threats to validity

- FLEURS is read speech from quiet rooms. Conversation, accents, noise, far microphones and overlapping speakers will be worse. Nothing here measures that.
- All Romanian dev and test recordings are labelled as male speakers.
- FLORES sentences are edited encyclopedic and news text, not spoken language.
- The streams are recordings with inserted pauses. A real speaker hesitates and restarts.
- The microphone, the browser and the display add delay that the server measurement does not contain.
- Other programs were running on the Mac.

## Amendment log

All entries were written before the lock. At that time no test recording and no devtest reference had been scored.

**A1, 2026-12-29: the window for partial text becomes a choice.** We had fixed the short encoder window for all partial text after trials with two recordings. On 100 development sentences per language it fails
with the `large-v3-turbo` checkpoints: they repeat words without end, and `turbo-q5_0` reaches word error rates of 99 (English) and 253 (Romanian) for partial text, against 5.98 and 12.63 for final text. `medium` is hardly affected.

- *New choice*, after choice 2: the chosen checkpoint with its chosen setting transcribes the same 100 sentences per language as partial text with a *short* window (audio plus 2.6 seconds, at least 10.2), a *medium* one (plus 5.1, at least 20.5) and the *full* one of 30 seconds.
  Lowest mean error rate; within 2.0 points the shorter window wins, because partial text is replaced soon and speed matters more.
- *Seen before writing this*: a trial with 12 of these recordings and `turbo-q5_0`. Mean error rates were 61 (short), 7 (medium) and 4 (full). The tolerance of 2.0 was set with these numbers in view.
- Choices 1 and 2 are unchanged. They use final text, which has the full window except in the setting *greedy with the short window*.

**A2, 2026-12-29: corrections to the code before it was used for a score.** They were made before any translation or stream was scored.

- Beam search differed from Transformers in details (hypotheses still open at the length limit, the length in the ranking, the rule for stopping). It now gives the same subwords, tested on random models.
- If a stream ends or is paused during a silence, the reported end of speech is now the last frame with speech. Before, it was the end of the stream, which would have made delays look shorter.
- The speed of translation is measured in a separate run on a quieter machine and no longer during scoring.

**A3, 2026-12-30: a limit for the memory of the translator.** The first timing runs showed a peak of 5.3 to 6.0 GB for a model of 0.4 to 1.2 GB. MLX had kept 4.5 GB of released buffers. The code now limits them to 256 MB, and the timing of the three
versions is measured again. The translations do not change: 24 sentences gave the same text with and without the limit. When this was written, all development scores existed except the stream with 800 ms and the test with artificial sounds.

**A4, 2026-12-30: all timing runs repeated.** The files gave a GPU load of up to 97% before each run. That number was out of date: the first reading of the counter covers the time since the previous one. A second reading on the idle machine gives 0. The reader is
corrected and every timing run is repeated with a valid value. The scores are not affected. The choice of the checkpoint cannot change either: the only one above the time limit, `large-v3-q5_0`, has an error rate more than 0.5 points above the best.

**A5, 2026-12-30: no partial text is started in a pause.** We rehearsed the complete server with the choices made so far, with the browser tests and with three development sentences per language in real time. The six final subtitles came 2.4 to 3.7 seconds after the
end of speech and the first text after 1.9 to 2.0 seconds. Partial transcriptions had also been started during the pause that ends a sentence. They cover only silence, their text is never shown, and the final transcription has to wait for them. Now none starts once the speaker has been silent for
200 ms. The value was set by hand. The scores do not change, because the scored streams run without partial text. The limits of the claim stay as registered.

**A6, 2026-12-30: beam search is not exactly repeatable.** A repeated development stream gave slightly different Romanian text. The reason is whisper.cpp: its beam search draws the candidates at random, and the random numbers continue from one call to the next. Greedy search repeats itself exactly. Of three recordings that were transcribed five times
in a row with beam search, one had two versions. We keep the choice, because beam search is better by 0.9 points and the tolerance is 0.3. The consequence: a repetition of the study can differ slightly in the scores that contain beam search. All recognized texts are kept locally, so our own scores can be computed again.
