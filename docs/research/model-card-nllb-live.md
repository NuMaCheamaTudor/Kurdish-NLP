# Model card: NLLB-200 distilled 600M in the live translator

An external model by Meta AI. We converted the weights to another format and precision and removed output rows, but trained nothing.

> **Non-commercial use only.** The license is CC BY-NC 4.0. It covers our converted files too.

| | |
| --- | --- |
| Task here | English or Romanian to Sorani (`ckb_Arab`) and Kurmanji (`kmr_Latn`) |
| Checkpoint | `nllb-200-distilled-600M-kurdish-8bit`, 8-bit weights in groups of 64, 661 MB |
| Original | [facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M), revision `f8d333a098d19b4fd9a8b18f94170487ad3f821d` |
| Paper | [NLLB Team, 2022](https://arxiv.org/abs/2207.04672) |
| License | CC BY-NC 4.0 |
| Integrity | SHA-256 of the original and of every converted file in `configs/speech/checkpoints.lock.json` |
| Runtime | MLX 0.33.0 on Apple's GPU, network in `src/kurdish_nlp/speech/nllb.py` |
| Settings | Beam search with 4 for finished sentences, greedy search for drafts. [Chosen on development data](speech-results.md#s2-translation-of-written-sentences) |

## What we changed

1. **Precision.** Weights are stored with fewer bits. The protocol compares three versions.
2. **Output vocabulary.** The model may write 31,546 of its 256,206 subwords: those in the Sorani and Kurmanji text of our training releases, in English text for names, and all single letters, digits and marks. It reads all subwords.
   The list is `configs/speech/target-vocabulary-v1.json`. FLORES was not used for it.
3. **Input.** Typographic quotes and dashes, which the model does not know, become plain ones. Text is split into sentences first, because the model was trained on single sentences.

Checks: with 16 bits the scores of each subword differ by at most 0.02 from the original in Transformers, and the search finds the same text as Transformers on random small models.

## Results

chrF++ on all 1,012 devtest sentences of FLORES-200, with 95% intervals, and on the live output for 200 sentences that were read aloud. Details are in the [results](speech-results.md).

| Direction | Written text | Published by Meta | Live speech |
| --- | ---: | ---: | ---: |
| English to Sorani | 40.61 (39.92 to 41.31) | 40.5 | 40.48 |
| English to Kurmanji | 35.70 (35.03 to 36.33) | 36.1 | 34.29 |
| Romanian to Sorani | 36.10 (35.41 to 36.81) | - | 35.78 |
| Romanian to Kurmanji | 33.07 (32.49 to 33.67) | - | 31.44 |

The two kinds of scores use different sentences, so compare them only through the [paired differences](speech-results.md#s3-what-the-live-pipeline-loses). One sentence into both dialects takes about 0.5 seconds on an Apple M1 Pro, at 1.2 GB of memory.

## Limitations

- **No native speaker has rated the output.** chrF++ compares characters with one reference. It does not show whether a subtitle is understandable or right. The [rating protocol](translation-rating-protocol.md) is ready.
- The original authors describe the model as a research model that is *not* for production use, and not for medical, legal or other sensitive text.
- FLORES is edited encyclopedic and news text. Spoken language differs.
- Each sentence is translated alone, so pronouns and terms can change from one subtitle to the next.
- Mistakes of the speech recognizer are translated as if they were meant.
- In 1 to 2% of the sentences it repeats a word or phrase many times. Nothing removes this yet.
- Of the sentences with digits, 13 to 20% lose or change a number, or write it as a word.
- Sentences can come out fluent and wrong, with changed names, numbers or negation. Nothing in the output warns of it.
