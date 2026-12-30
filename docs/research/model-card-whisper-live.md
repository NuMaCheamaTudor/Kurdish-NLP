# Model card: Whisper in the live translator

An external model that we use unchanged. OpenAI trained it, the whisper.cpp project converted it. This card records how we use it and what we measured.

| | |
| --- | --- |
| Task here | Speech recognition for English and Romanian; telling the two languages apart |
| Checkpoint | `large-v3-turbo` with 5-bit weights (`q5_0`), 574 MB |
| Source | [ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp), revision `5359861c739e955e79d9a303bcbc70fb988958b1`; original by [OpenAI](https://github.com/openai/whisper) |
| Paper | [Radford et al., 2022](https://arxiv.org/abs/2212.04356) |
| License | MIT. Commercial use is allowed |
| Integrity | SHA-256 in `configs/speech/checkpoints.lock.json`; checked before loading |
| Runtime | whisper.cpp 1.8.5 through pywhispercpp 1.5.3, on Apple's GPU |
| Settings | Beam search with 5, full window of 30 seconds, no text from earlier segments as context. [Chosen on development data](speech-results.md#how-the-checkpoint-was-chosen) |
| Together with | Silero VAD v6.3 (MIT), which decides what is speech at all |

## Results

Word error rate on the FLEURS test recordings, with 95% intervals. Details are in the [results](speech-results.md).

| | English (647 recordings) | Romanian (883 recordings) |
| --- | ---: | ---: |
| Single recordings | 6.14 (5.22 to 7.10) | 11.25 (10.18 to 12.38) |
| Live pipeline, 200 sentences | 7.10 (5.74 to 8.60) | 11.95 (10.37 to 13.64) |
| Language detected correctly, share of segments | 100% | 97.28% |

It needs about 1.1 seconds for a recording of 4 to 14 seconds on an Apple M1 Pro, and 0.8 GB of memory.

## Limitations

- FLEURS is read speech in quiet rooms. Expect clearly more errors in conversation, with noise or a far microphone. We did not measure that.
- All Romanian recordings of the evaluation are labelled as male speakers.
- Names, technical terms and foreign words often fail. We saw this in samples and did not count it.
- Do not shorten the window of its encoder to save time. This checkpoint then [repeats words without end](speech-results.md#how-the-checkpoint-was-chosen).
- Beam search in whisper.cpp draws at random, so the same recording can give slightly different text.
- Whisper can invent text for sounds without speech. The voice detector, the confidence limit and the check for loops reduce this. They do not exclude it.
- It was trained on web audio that OpenAI does not list. We cannot rule out that test sentences were in it.
- It has no Kurdish. It cannot transcribe Sorani or Kurmanji speech.

Do not use it for records that have legal or medical weight, and tell people when they are being transcribed.
