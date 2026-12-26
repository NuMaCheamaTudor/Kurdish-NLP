# Model card: teachers of the distillation study

Four specialists of the completed study. They were not retrained. The selection rule is in the
[distillation protocol](distillation-protocol.md#teachers), the comparison of all candidates in
[teacher-candidates.json](results/distillation/teacher-candidates.json).

| Task | Run | Labels | Passes | Development score | Labels made by |
| --- | --- | ---: | ---: | ---: | --- |
| Sorani NER | `single-ckb-ner-10-passes-s1729` | 31 | 10 | 85.70 | Mostly a lexicon |
| Sorani POS | `single-ckb-pos-10-passes-s1729` | 8 | 10 | 94.37 | CRF, corrected by experts |
| Kurmanji NER | `single-kmr-ner-s7` | 9 | 3 | 85.68 | Native speakers |
| Kurmanji POS | `pos-donors-kmr-s1729` | 17 | 3 | 80.46 | UD annotators |

NER scores are micro F1, POS scores are accuracy. All four use XLM-RoBERTa base with one linear layer, the
XLM-R tokenizer and windows of 160 subwords. Kurmanji POS was trained on Persian, Turkish and 119 Kurmanji sentences; its
development score covers UD and Bezeyni together.

## Held-out scores

The two ten-pass runs were scored once, after the students were locked.

| Task | Test set of the task | On independent human labels |
| --- | ---: | --- |
| Sorani NER | 84.57 | 32.58 (AgaCKNER, three types) |
| Sorani POS | 95.15 | - |
| Kurmanji NER | 84.84 | - |
| Kurmanji POS | 79.99 (UD) | 80.98 (Morad et al.) |

The Sorani NER teacher shows the problem of this study: ten passes instead of three raise its score on Adyan by about four
points and do nothing on human labels.

## How far their confidence can be trusted

Measured per word on development data, in percent. The temperature was fitted on the same data.

| Task | Temperature | Mean confidence | Accuracy | Calibration error | After scaling | Own training labels repeated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sorani NER | 1.55 | 98.81 | 96.84 | 1.97 | 0.60 | 99.50 |
| Sorani POS | 1.65 | 97.87 | 94.37 | 3.50 | 0.58 | 98.72 |
| Kurmanji NER | 1.25 | 98.02 | 96.73 | 1.34 | 0.50 | 98.57 |
| Kurmanji POS | 1.65 | 91.48 | 80.46 | 11.99 | 4.12 | 98.67 |

All four are overconfident. They repeat nearly all of their training labels, so on their own training sentences
they add little to the labels themselves.

## Limitations

- **Sorani NER is a reliable model of an unreliable corpus.** Its labels come mostly from a word list. The
  teacher repeats them, false persons included, and its calibration says nothing about human labels. The
  other models of this architecture reach only 27 to 34 F1 on human labels.
- **Kurmanji POS** learned from very little Kurmanji. About one word in five is wrong.
- **Kurmanji NER on Sorani text** serves only as a referee in the noise-aware arm. It finds about 22% of the place
  words in Adyan as written, and 31% when the text is also given in Latin letters. Its silence is not evidence.
- The teachers were chosen on development data. Their held-out scores were not used for any choice.
- Sorani NER v2, the released spaCy model, was not a candidate. It saw more data than the student and gives no
  probability per word and label.

## Integrity

SHA-256 of `artifacts/multitask/runs/<run>/model.safetensors`, checked before every use:

| Task | SHA-256 |
| --- | --- |
| Sorani NER | `4fae04a3eb16b679e949d9917157337a2836a484c6fdf5419709bbc1a9f24a1f` |
| Sorani POS | `12272a28d725347009b11100af6dc8a48fc5dd9c41f2d2fe6b284726afef4f17` |
| Kurmanji NER | `30fac337eba89253725582da8cb040bf0af9262156a88e10be964946724beec9` |
| Kurmanji POS | `f1a3675fe254cd58429624e6030d39be7278f00bff2a4a082a86ac273c1e9ceb` |

Label sets, tokenizer and encoder configuration are pinned in `configs/distillation/teachers-v1.lock.json`. The weights are not public.
