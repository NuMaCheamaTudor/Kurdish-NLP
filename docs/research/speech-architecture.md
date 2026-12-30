# Architecture of the live speech translator

Romanian or English speech becomes Sorani and Kurmanji subtitles, on one Mac with Apple Silicon and without a network. This page describes how. The measurements are in the
[results](speech-results.md), their rules in the [protocol](speech-protocol.md).

## Overview

```mermaid
flowchart LR
  subgraph browser["Browser (Studio, page Live)"]
    mic["Microphone<br/>AudioWorklet"] --> client
    file["Audio file<br/>decoded in the page"] --> client
    client["LiveClient<br/>16 kHz, keeps audio<br/>until it is confirmed"]
    view["Subtitles, transcript<br/>SRT, WebVTT, TXT"]
  end
  subgraph server["FastAPI server"]
    ws["WebSocket<br/>/api/v1/live/ws"]
    subgraph loop["Event loop"]
      vad["Silero VAD<br/>CPU, 32 ms frames"] --> seg["Segmenter"] --> state["LiveSession<br/>state machine"]
    end
    subgraph t1["Thread: speech"]
      asr["Whisper<br/>whisper.cpp, Metal"]
    end
    subgraph t2["Thread: translation"]
      mt["NLLB-200 600M<br/>MLX, Metal"]
    end
    text["Text analysis models<br/>(unchanged)"]
  end
  client -- "PCM + sample number" --> ws --> vad
  state -- "audio of a segment" --> asr -- "text, confidence" --> state
  state -- "text" --> mt -- "ckb, kmr" --> state
  state -- "numbered events" --> ws --> view
```

The live part is independent. It shares the process and the address with the text analysis API, but no model, no route and no thread. It loads nothing until the first
session starts, and a server without its packages or models works as before and says what is missing.

## From sound to subtitle

1. **Capture.** The page records mono audio at 16 kHz and sends blocks of 100 ms. Each block carries the number of its first sample. Files are decoded in the page and take the same way, only faster.
2. **Voice activity.** Silero VAD gives each 32 ms frame a speech probability.
3. **Segments.** Speech opens a segment, a pause closes it. After 8 seconds a shorter pause is enough. After 14 seconds the segment is cut at the quietest recent frame. Segments never overlap, so no sound is transcribed as final text twice.
4. **Partial text.** While a segment is open, Whisper transcribes all of it again whenever 0.6 seconds of new audio have arrived. Its encoder then reads less than the usual 30 seconds; how much less was [chosen on development data](speech-protocol.md#amendment-log), because too short a window makes Whisper repeat itself. Words on which two transcriptions in a row agree are shown as stable (LocalAgreement), the rest in grey.
5. **Draft subtitles.** The newest partial text is translated with greedy search. Older drafts that still wait are dropped.
6. **Final text.** When the segment closes, Whisper transcribes it once more with its full window. Text that is empty, very uncertain or a loop is discarded.
7. **Final subtitle.** Each sentence of the final text is translated once, into all chosen dialects together. Final jobs always go before drafts.

Partial, draft and final results have different event types from the model to the screen. Only final text enters the transcript that can be exported.

### Language

With automatic detection, Whisper scores the first seconds of each segment. Only Romanian and English compete, with a light preference for the language of the last segment. The decision is repeated on the whole segment if it was made on less than 3 seconds. If
another language is much likelier, the event says so. Detection fails for mixed sentences; choosing the language by hand avoids it.

## Protocol

One WebSocket per session. Control messages are JSON, audio is binary: a 32-bit sample number and 16-bit samples, all little-endian.

| From the browser | Meaning |
| --- | --- |
| `start` | Source language or `auto`, target dialects; or `resume` with the session and the last event number |
| *binary* | Audio, at most 2 seconds per message |
| `configure` | New languages, from the next segment on |
| `pause` | Finish the open sentence now |
| `stop` | No more audio; send the rest, then `done` |

| From the server | Meaning |
| --- | --- |
| `loading`, `ready` | State of the models; `ready` names the session and the next expected sample |
| `speech` | Speech began or ended |
| `partial`, `draft` | Unfinished text and its translation. May change or disappear |
| `final`, `translation` | Finished. Sent once per segment and dialect |
| `discard` | The segment had no usable text |
| `ack` | How much audio has arrived and how much is finished |
| `done`, `error` | The end. Errors have a code and a sentence for the user |

### Lost connections and duplicates

- The browser keeps audio until `ack` says that it is finished. The server keeps a session for 30 seconds without a connection.
- After a reconnection the browser names its last event. The server sends the missing final events, and the browser repeats unconfirmed audio. The sample numbers show the server what it already has.
- If the server has lost the session, a new one starts behind the last final segment. Earlier text stays.
- Every segment has one number and every event another one. The page keeps one entry per segment and ignores events that it has seen.

### Limits

- Two sessions at a time. They share the models and wait for each other. A new session replaces one that has lost its connection, for example after the page was reloaded.
- At most 30 seconds of unfinished audio from one browser. A server that falls 120 seconds behind ends the session with an error instead of growing without bound.
- The server accepts WebSockets only from the addresses in `KNLP_CORS_ORIGINS`, because browsers do not protect local servers from other web pages here.

## Privacy

Audio exists in the memory of the browser and the server until its segment is finished. No code path writes it to disk, and there is no option that turns this on. Text goes only to the page. The log
contains durations and counts. The transcript in the page is gone after a reload unless it is exported.

## Decisions

| Decision | Reason |
| --- | --- |
| whisper.cpp | Runs on Metal, reads quantized checkpoints, gives token probabilities, needs no Python ML framework |
| MLX for NLLB | Two to four times faster in our trials than the CPU runtime CTranslate2, and correct: PyTorch 2.6 with 16 bits on Metal gave wrong text. The network is about 250 lines (`nllb.py`) and is tested against Transformers |
| Only the output rows for Kurdish | NLLB scores 256,206 subwords at every step, Kurdish needs 31,546 of them. The other rows are cut when the model is converted |
| Two dialects in one batch | They share the encoder. The second dialect costs much less than the first |
| One state machine without threads (`session.py`) | The server, the benchmarks and the tests run the same code |
| Whole segments again instead of a sliding window | Whisper was trained on whole utterances. Segments of at most 14 seconds keep the repeated work small |

## Code

| Part | File |
| --- | --- |
| Segmenter, stable words, session | `src/kurdish_nlp/speech/segmenter.py`, `agreement.py`, `session.py` |
| Models | `engines.py`, `nllb.py`, `checkpoints.py` |
| Study | `data.py`, `benchmark.py`, `latency.py`, `scoring.py`, `human.py` |
| Server | `apps/api/app/services/live.py`, `apps/api/app/routes/live.py` |
| Page | `apps/web/src/pages/LivePage.tsx`, `apps/web/src/features/live/` |

## Known gaps

- One speaker at a time. There is no speaker separation, and overlapping voices are mixed up.
- Names and numbers are often wrong in either step, and nothing marks them.
- The microphone path was tested in Chromium. Firefox and Safari follow the same standards but were not tested.
- macOS on Apple Silicon only. MLX does not run elsewhere, so another system would need another translation runtime.
