# Model card: NLLB-200 distilled 600M in the live translator

An external model by Meta AI. We converted the weights to another format and precision and removed output rows, but trained nothing.

> **Non-commercial use only.** The license is CC BY-NC 4.0. It covers our converted files too.

| | |
| --- | --- |
| Task here | English or Romanian to Sorani (`ckb_Arab`) and Kurmanji (`kmr_Latn`) |
| Checkpoint | @CHECKPOINT@ |
| Original | [facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M), revision `f8d333a098d19b4fd9a8b18f94170487ad3f821d` |
| Paper | [NLLB Team, 2022](https://arxiv.org/abs/2207.04672) |
| License | CC BY-NC 4.0 |
| Integrity | SHA-256 of the original and of every converted file in `configs/speech/checkpoints.lock.json` |
| Runtime | MLX 0.33.0 on Apple's GPU, network in `src/kurdish_nlp/speech/nllb.py` |
| Settings | @SETTINGS@ |

## What we changed

1. **Precision.** Weights are stored with fewer bits. The protocol compares three versions.
2. **Output vocabulary.** The model may write 31,546 of its 256,206 subwords: those in the Sorani and Kurmanji text of our training releases, in English text for names, and all single letters, digits and marks. It reads all subwords.
   The list is `configs/speech/target-vocabulary-v1.json`. FLORES was not used for it.
3. **Input.** Typographic quotes and dashes, which the model does not know, become plain ones. Text is split into sentences first, because the model was trained on single sentences.

Checks: with 16 bits the scores of each subword differ by at most 0.02 from the original in Transformers, and the search finds the same text as Transformers on random small models.

## Results

@RESULTS@

## Limitations

- **No native speaker has rated the output.** chrF++ compares characters with one reference. It does not show whether a subtitle is understandable or right. The [rating protocol](translation-rating-protocol.md) is ready.
- The original authors describe the model as a research model that is *not* for production use, and not for medical, legal or other sensitive text.
- FLORES is edited encyclopedic and news text. Spoken language differs.
- Each sentence is translated alone, so pronouns and terms can change from one subtitle to the next.
- Mistakes of the speech recognizer are translated as if they were meant.
- Sentences can come out fluent and wrong, with changed names, numbers or negation. Nothing in the output warns of it.
