# Rating protocol: Kurdish translations judged by native speakers

**State: prepared, no rating done yet.** It belongs to the [live speech study](speech-protocol.md). The automatic scores
compare our text with one reference translation. They do not show whether a reader understands the subtitles.

## What is rated

50 English sentences per dialect from FLORES-200 devtest, drawn by a seeded hash. Each comes with two translations: the one of our system
and the one by a professional translator. The order is random and nothing tells them apart. The human translation is there for comparison: raters differ in strictness, and references contain mistakes too.

The sentences are translated from the written English text. The rating therefore measures the translation alone, not speech recognition.

## Raters

- Native speakers of the dialect who read English well. Two per dialect are the aim; with one, agreement cannot be measured.
- They work separately and use a code instead of their name. The form works offline and sends nothing.
- They are told that some of the texts are machine translations, but not which or how many.

## Scale

| | Meaning | Fluency |
| ---: | --- | --- |
| 5 | All of the meaning | A native speaker would write this |
| 4 | Almost all | Small flaws |
| 3 | Most of it | Clearly odd, but readable |
| 2 | Little | Hard to read |
| 1 | None, or something wrong | Unreadable |

Both translations are rated separately. Spelling variants within the dialect are not mistakes.

## Steps

```bash
export PYTHONPATH=src
# 1. Write the forms (once; an existing sample is never replaced)
.venv-inference/bin/python -m kurdish_nlp.speech.human sample
# 2. Give rating-ckb.html or rating-kmr.html from artifacts/speech/rating/ to a rater. Never give away key.json
# 3. Score the returned files of one dialect
.venv-inference/bin/python -m kurdish_nlp.speech.human score ckb ratings-ckb-A.csv ratings-ckb-B.csv
```

## Analysis, fixed in advance

- Mean rating of meaning and fluency for the system and the reference, and the share of sentences where the system reaches 4 or better.
- The paired difference with a 95% bootstrap interval over sentences.
- With two raters: how often they differ by at most one point.
- Only sentences with all four ratings from every rater count. We report how many are missing.
- The ratings are not used to choose or change a model of this study.
