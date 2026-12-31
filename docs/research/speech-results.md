# Live speech translation: results and discussion

Can one Mac, without a network, turn spoken English or Romanian into Sorani and Kurmanji subtitles, and how good are they? The rules are in the [protocol](speech-protocol.md), registered before the first scored run and amended six times before the
[lock](../../configs/speech/selection-v1.lock.json). Every part of the test data was evaluated once with the locked choices. All numbers come from the files in [`results/speech/`](results/speech/).

## Answer

**Recognition works well for English and usably for Romanian. The translation is the weak link, and no native speaker has judged it yet.**

| Question | Result on held-out data |
| --- | --- |
| S1. Recognition | Word error rate 6.14 for English and 11.25 for Romanian |
| S2. Translation of written sentences | chrF++ 40.61 (English to Sorani), 35.70 (English to Kurmanji), 36.10 (Romanian to Sorani), 33.07 (Romanian to Kurmanji) |
| S3. Loss through the live pipeline | 1.31 to 2.16 chrF++ points against translating the true transcript |
| S4. Waiting time and resources | A subtitle is final 3.08 seconds after the last word (median). **We had set 3.0 as the limit for calling the system near real time, so we do not call it that.** It needs about 2 GB of memory and most of the GPU |

## S1: Recognition

All 1,530 test recordings of FLEURS, read speech. Lower is better.

| Checkpoint | File | English | Romanian |
| --- | ---: | ---: | ---: |
| Whisper `large-v3-turbo`, 5 bits (chosen) | 574 MB | 6.14 (5.22 to 7.10) | 11.25 (10.18 to 12.38) |
| Whisper `small`, 5 bits (reference) | 190 MB | 7.79 (6.76 to 8.86) | 32.01 (30.49 to 33.52) |
| *Difference* | | -1.65 (-2.14 to -1.22) | -20.75 (-21.79 to -19.70) |

In brackets: 95% intervals. For English the small model would nearly do. For Romanian it is unusable.

### How the checkpoint was chosen

100 development sentences per language, greedy search. *Seconds*: one recording of 4 to 14 seconds, 95th percentile.

| Checkpoint | Mean error rate | Seconds | Peak memory | |
| --- | ---: | ---: | ---: | --- |
| `base` | 39.80 | 0.22 | 303 MB | |
| `small`, 5 bits | 24.54 | 0.42 | 380 MB | |
| `small` | 24.51 | 0.43 | 727 MB | |
| `medium`, 5 bits | 15.60 | 1.06 | 870 MB | |
| **`large-v3-turbo`, 5 bits** | 9.30 | 1.13 | 766 MB | Chosen: smallest within 0.5 points of the best |
| `large-v3-turbo`, 8 bits | 8.86 | 1.01 | 1,093 MB | |
| `large-v3-turbo` | 8.95 | 0.99 | 1,899 MB | |
| `large-v3`, 5 bits | 9.78 | 1.88 | 1,569 MB | Above the limit of 1.5 seconds |

- **Precision hardly matters, size does.** Between 5, 8 and 16 bits the error rates of `large-v3-turbo` differ by less than half a point.
- **Beam search helps:** 8.41 against 9.30 with greedy search, for about 0.1 seconds more per recording.
- **A shorter window is a trap.** Whisper always reads 30 seconds. Reading less is a common way to save time. The turbo checkpoint then repeats words without end: its mean error rate rises to 54.88 for final text. For unfinished text we had planned the short
  window for all checkpoints. That was wrong, and [amendment A1](speech-protocol.md#amendment-log) corrected it before the lock (mean error rate 83.45 with the short window, 12.28 with a medium one, 8.35 with the full one).

## S2: Translation of written sentences

All 1,012 devtest sentences of FLORES-200, NLLB-200 distilled 600M with 8 bits and beam search with 4. Higher is better.

| Direction | chrF++ | 95% interval | BLEU |
| --- | ---: | ---: | ---: |
| English to Sorani | 40.61 | 39.92 to 41.31 | 9.68 |
| English to Kurmanji | 35.70 | 35.03 to 36.33 | 9.30 |
| Romanian to Sorani | 36.10 | 35.41 to 36.81 | 6.30 |
| Romanian to Kurmanji | 33.07 | 32.49 to 33.67 | 7.30 |

- **Outside check.** Meta published 40.5 and 36.1 for the first two rows. We are 0.1 points above and 0.4 below, so our conversion and our network behave like the original.
- **These are low scores.** They show that something of the content arrives. They do not show that a subtitle can be understood.
- **8 bits cost nothing, 4 bits do.** On 200 development sentences the mean chrF++ is 36.35 with 16 bits, 36.27 with 8 and 33.16 with 4.

## S3: What the live pipeline loses

200 test sentences per language, played as streams with pauses. The language is detected automatically. The reference is the human translation of the sentence that was read aloud.

| Direction | Live | From the true transcript | Difference |
| --- | ---: | ---: | ---: |
| English to Sorani | 40.48 | 42.15 | -1.67 (-2.46 to -0.90) |
| English to Kurmanji | 34.29 | 36.45 | -2.16 (-2.82 to -1.47) |
| Romanian to Sorani | 35.78 | 37.09 | -1.31 (-2.36 to -0.34) |
| Romanian to Kurmanji | 31.44 | 33.48 | -2.04 (-2.84 to -1.24) |

The error rate in the streams is 7.10 for English and 11.95 for Romanian. The language was right for 100% of the English and 97.28% of the Romanian segments. One English sentence of 200 got no text.

So most of the distance to a good subtitle comes from the translation model, not from listening. A better recognizer could win back about two points at most.

**False subtitles.** Whisper alone writes "you", "so" or "Thank you." when it hears silence, noise, hum, chords or key clicks. The live pipeline wrote nothing in one minute of each of the six sounds, because the voice detector never let them through.

## S4: Waiting time and resources

Measured once through the real server and its WebSocket, with 20 development sentences per language sent at the speed of speech. Everything was on: detection of the language, unfinished text, drafts, both dialects. All 54 segments arrived.

| Seconds | Median | 95th percentile | Longest | Limit set before |
| --- | ---: | ---: | ---: | --- |
| First text, from the first word | 2.00 | 4.04 | 4.43 | Median 2.0: met, just |
| First subtitle, from the first word | 3.35 | 4.78 | 5.61 | - |
| Final text, after the last word | 2.33 | 3.07 | 3.22 | - |
| **Final subtitle, after the last word** | 3.08 | 4.54 | 5.40 | Median 3.0: **missed**. 95th percentile 5.0: met |

| | English | Romanian |
| --- | ---: | ---: |
| Computing time per second of sound (limit: below 1) | 0.18 | 0.19 |
| CPU of the server, percent of one core | 15.6 | 18.6 |
| GPU of the whole Mac, percent | 91.7 | 93.2 |
| Memory of the server at most | 2,465 MB | 2,553 MB |

- **Three of four limits are met, one is missed by less than a tenth of a second.** The rule asks for all four. We did not repeat the measurement to get a better number.
- **The Mac was not idle.** A browser was playing something. Other programs used 11% of the GPU and between 0.3 and 2.7 processor cores. This probably cost some time, but we cannot say how much. A demonstration also runs next to a browser.
- **The system keeps up.** A file is processed five times faster than it plays, so it can catch up after a long sentence.
- **Where the time goes.** 2.33 of the 3.08 seconds pass before the final text exists: the pause of 0.6 seconds that marks the end, and the transcription of the whole segment. Translation takes most of the rest.
- **The GPU is the bottleneck,** because unfinished text is transcribed again and again. Choosing one dialect should shorten the delay. We did not measure that.
- The server took 536 MB before the first session, with the language identification loaded. The speech models add about 2 GB. Loading them took 3.4 seconds.
- The microphone, the browser and the screen add a delay that is not in these numbers.

## Expectations, checked

| Written before the runs | Outcome |
| --- | --- |
| 1. Romanian has at least twice the error rate of English | **Not met.** 1.8 times with the chosen model. It is 4.1 times with the small one |
| 2. Larger checkpoints win clearly on Romanian, precision hardly matters | Met |
| 3. Translation is better from English than from Romanian | Met, by 4.5 points for Sorani and 2.6 for Kurmanji |
| 4. Recognition errors cost more for Romanian than for English | **Not met.** The losses are about equal, although Romanian has more errors |
| 5. The pause and the final transcription make up most of the delay | Met: 2.33 of 3.08 seconds (medians) |

## Typical errors

Counted after the results were known, so this is a description and not a test ([counts](results/speech/posthoc-errors.json)).

- **Loops.** In 6 to 22 of 1,012 translations per direction the model repeats a word or phrase many times. In the live test this happened in 1 of 200 English and 5 of 200 Romanian sentences. The recognizer's text is checked for loops, the translation is not.
- **Numbers.** Of the sentences with digits, 80 to 87% keep all their numbers as digits. In the others a number is changed, missing or written as a word.
- **Names and terms.** "NextGen" was heard as "Next year" and "fuel" as "wool". The translation then reads fluently and says something else.
- **Cut sentences.** The segmenter cut 45 of 200 English and 51 of 200 Romanian sentences at a pause of the reader. Each piece is translated alone.
- **Wrong language.** In 7 of 200 Romanian sentences one piece was taken for English. Choosing the language by hand avoids this.

## Limitations

1. **No person has rated the translations.** chrF++ compares characters with one reference. The [rating forms](translation-rating-protocol.md) for 50 sentences per dialect are ready and need native speakers.
2. **Read speech only.** FLEURS was recorded in quiet rooms. Conversation, noise, a far microphone or several speakers will be worse, and we did not measure how much.
3. **Only recordings labelled as male for Romanian.** We cannot say how well women are recognized.
4. **Possible contact with the test sentences.** They come from public Wikimedia pages. We cannot exclude that Whisper or NLLB saw some of them in training.
5. **Beam search in whisper.cpp draws at random.** A repetition can differ slightly ([amendment A6](speech-protocol.md#amendment-log)).
6. **One computer.** Speed and memory hold for an Apple M1 Pro with 16 GB.
7. **Non-commercial license.** NLLB-200 may not be used commercially, so neither may this pipeline as a whole.
