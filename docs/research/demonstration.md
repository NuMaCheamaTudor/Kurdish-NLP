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
