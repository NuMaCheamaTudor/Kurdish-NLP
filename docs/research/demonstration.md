# Demonstration

A short tour of the system for a thesis defence. It runs locally and needs no network
after installation.

## Before the audience arrives

1. Install the models. They are not in Git; see the
   [Sorani NER guide](../sorani-ner-v2-deployment.md) and the model files section of the
   [README](../../README.md).
2. Start the server and the web app in two terminals, from the repository root:

   ```bash
   PYTHONPATH=src .venv-ner/bin/python -m uvicorn app.main:app --app-dir apps/api --port 8000
   ```

   ```bash
   cd apps/web && npm run dev
   ```

3. Open <http://localhost:5173/models>. Every model you plan to show must read *Ready* or
   *Installed*. A missing model is named there with the reason.
4. Analyze one sentence per task. The first use verifies and loads about 1.1 GB per model,
   so do it in advance; later requests are fast.

## The tour

| Step | Page | Show | Say |
| --- | --- | --- | --- |
| 1 | Studio, Language | The three built-in examples | Seven classes. Script gives much of it away: Sorani and Southern Kurdish share one, Kurmanji uses another |
| 2 | Studio, Language | Switch between TF-IDF and fastText | Both are frozen; the test data comes from the training sources |
| 3 | Studio, Entities | A Sorani news sentence; select an entity | Offsets point into the original text; text runs right to left |
| 4 | Studio, Entities | *Compare with* another model, if one is installed | Where the models disagree |
| 5 | Studio, Grammar | A Sorani and a Kurmanji sentence | Kurmanji POS comes from the unified model and is still experimental: about one word in eight is wrong on UD test text |
| 6 | Studio | *Export JSON* or *Export CSV* | The file holds the analyzer's own output, unchanged |
| 7 | Benchmarks | Choose a task, then select a baseline | Compare with simple systems first. On Sorani a linear model wins; on Kurmanji the neural model wins clearly |
| 8 | Benchmarks, Data | The label-quality tags | Sorani NER labels are mostly automatic. On human labels, systems trained on them fall to about 27 to 37 F1 |
| 9 | Studio, Grammar | A Kurmanji sentence; under *Analyzer* choose the joint, the distilled and the unified model in turn | Teachers that label sentences of other tasks help the task with the least data. More human annotations help further |
| 10 | Benchmarks, *Training on labels damaged on purpose* | Cross-entropy, teacher, trust weights and referee | A teacher passes on systematic label errors. Confidence does not reveal them |

## Live translation with a real microphone

The page **Live** turns spoken Romanian or English into Kurdish subtitles. It needs a Mac with Apple Silicon, a microphone and about 3 GB of free memory.

### Install once

```bash
uv venv --python 3.12 .venv-inference
uv pip install -p .venv-inference/bin/python -r configs/speech/requirements-macos-py312.lock.txt
export PYTHONPATH=src
.venv-inference/bin/python -m kurdish_nlp.speech.checkpoints fetch     # downloads the models that the study chose
.venv-inference/bin/python -m kurdish_nlp.speech.checkpoints convert   # prepares the translation model, one minute
.venv-inference/bin/python -m kurdish_nlp.speech.checkpoints verify
```

fastText needs the extra build step from the [README](../../README.md#run). After the download no network is needed.

### Before the audience arrives

1. Start the server and the web app as above, but with `.venv-inference/bin/python` for the server.
2. Open <http://localhost:5173/live> in Chrome. Use `localhost`, not the address of the computer in the network: browsers block the microphone there.
3. Press **Start microphone** and allow access. macOS may also ask: *System Settings, Privacy & Security, Microphone*, then restart the browser.
4. Say one sentence. The first session loads the models, which takes some seconds. After that they stay loaded.
5. Look at the waveform. It should move clearly when you speak and rest when you are silent. If it stays flat, choose another input in *System Settings, Sound*.
6. Use a headset or a microphone within half a meter. Close programs that use the graphics processor.

### The tour

| Step | Do | Say |
| --- | --- | --- |
| 1 | *Subtitles*: Sorani and Kurmanji. *Spoken*: Detect language | Everything runs on this computer. No audio is stored |
| 2 | Speak two English sentences with a short pause between them | Grey text is unfinished and may change. Black text is final |
| 3 | Continue in Romanian | The language is detected for each segment |
| 4 | Point at a Sorani and a Kurmanji line | Sorani runs right to left, Kurmanji left to right |
| 5 | Press *Pause*, talk, press *Resume* | Nothing is recorded during a pause |
| 6 | Open the fullscreen subtitles, leave with Escape | For a projector |
| 7 | *Stop*, then export SRT or WebVTT | The file is made in the browser |
| 8 | *Open audio file* with `tests/fixtures/speech/live-en-ro.wav` | The fallback if the room is too loud. It uses the same path. In two of six trials the second Sorani subtitle repeated one word many times: a real example of the known error |
| 9 | Page **Benchmarks**, speech sections | Measured error rates, chrF++ and waiting times, with their limits |

Good sentences are short and complete: *"Good morning, everyone. Today I will talk about language technology."* and *"Bună ziua. Astăzi vorbim despre limba kurdă."*

### What to be honest about

- A subtitle is final about three seconds after the last word. That is slightly more than our own limit for "near real time", so do not use these words.
- The subtitles contain mistakes, and no native speaker has checked their quality.
- Error rates were measured on read speech in quiet rooms, not on a talk in a hall.
- The translation model may be used only non-commercially.

### If the microphone does not work

| Message | Do this |
| --- | --- |
| The browser may not use the microphone | Click the icon left of the address, allow the microphone, start again. Also check the macOS setting above |
| No answer yet. Look for a permission question | macOS or the browser is asking, perhaps behind another window. Answer it, or press *Cancel* and start again |
| No microphone was found | Connect one or choose an input in the sound settings |
| The microphone does not respond | Close other programs that record, for example a video call |
| Live translation is not available | The page names the missing model or package. Run `checkpoints verify` |
| Connection lost. Reconnecting | Keep talking. Audio is kept for a minute and sent when the server is back |

## Questions to expect

- **Why is a common word marked as a person?** The Sorani NER corpus labels words such as گوتی
  ("said") as persons. See [the analysis](datasets.md#sorani-ner-v20-adyan).
- **Is 86.90 F1 good?** It measures agreement with those labels, not correctness. On human labels the
  same model reaches 33.99. See [RQ5](results-and-discussion.md#sorani-ner-judged-by-people-rq5).
- **Is the joint model better?** No. It is as good on three tasks and worse on Kurmanji POS. Its
  advantage is one file of weights instead of four.
- **Does distillation help?** Not by itself. It helps when teachers label sentences of other tasks, and when doubtful labels
  count less. See the [distillation results](distillation-results.md).
- **Why keep a weak Sorani NER model in the app?** It shows the problem that the thesis describes.
  The app says so next to the model.
- **Can the numbers be checked?** Yes. The tables are generated from saved predictions, and an
  independent script recomputes them:
  `python -m kurdish_nlp.multitask.audit runs`.

## If something fails

- *A model is unavailable*: the Models page gives the reason, usually a missing file or a hash that
  does not match. The other tasks keep working.
- *The web app cannot reach the server*: check that port 8000 answers at `/health`. To use another
  port, start the web app with `KNLP_API_URL=http://127.0.0.1:<port> npm run dev`.
- *Benchmarks are empty*: `docs/research/results/` has no `test.json` or `dev.json`.
