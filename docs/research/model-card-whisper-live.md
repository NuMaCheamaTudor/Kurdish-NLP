# Model card: Whisper in the live translator

An external model that we use unchanged. OpenAI trained it, the whisper.cpp project converted it. This card records how we use it and what we measured.

| | |
| --- | --- |
| Task here | Speech recognition for English and Romanian; telling the two languages apart |
| Checkpoint | @CHECKPOINT@ |
| Source | [ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp), revision `5359861c739e955e79d9a303bcbc70fb988958b1`; original by [OpenAI](https://github.com/openai/whisper) |
| Paper | [Radford et al., 2022](https://arxiv.org/abs/2212.04356) |
| License | MIT. Commercial use is allowed |
| Integrity | SHA-256 in `configs/speech/checkpoints.lock.json`; checked before loading |
| Runtime | whisper.cpp 1.8.5 through pywhispercpp 1.5.3, on Apple's GPU |
| Settings | @SETTINGS@ |
| Together with | Silero VAD v6.3 (MIT), which decides what is speech at all |

## Results

@RESULTS@

## Limitations

- FLEURS is read speech in quiet rooms. Expect clearly more errors in conversation, with noise or a far microphone. We did not measure that.
- All Romanian recordings of the evaluation are labelled as male speakers.
- Names, numbers and foreign words fail most often.
- Whisper can invent text for sounds without speech. The voice detector, the confidence limit and the check for loops reduce this. They do not exclude it.
- It was trained on web audio that OpenAI does not list. We cannot rule out that test sentences were in it.
- It has no Kurdish. It cannot transcribe Sorani or Kurmanji speech.

Do not use it for records that have legal or medical weight, and tell people when they are being transcribed.
