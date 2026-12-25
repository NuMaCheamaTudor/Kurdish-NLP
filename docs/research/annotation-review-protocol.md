# Review protocol: labels in the Sorani NER training data

**State: prepared, no review done yet.** We suspect that many person labels in the Sorani training corpus
(Adyan) are wrong. So far this rests on automatic signals and on examples read by non-speakers. This
protocol lets Sorani speakers settle it.

## Three kinds of labels, never mixed

| Kind | Made by | Used for |
| --- | --- | --- |
| Corpus label | Adyan's authors, mostly from word lists | Training |
| Automatic signal | Our models: trust between 0 and 1, group probabilities of the Kurmanji teacher | Weights in the loss. Never called a correction |
| Human label | A reviewer under this protocol | Measuring error rates. Not used for training in this study |

## Sample

400 words from the Sorani NER *training* sentences, drawn at random (seed 1729) within six strata:

| Stratum | Words in the corpus | In the sample |
| --- | ---: | ---: |
| Person, doubted by our rule (trust below 0.5) | 3,567 | 100 |
| Person, trusted | 7,260 | 100 |
| Place | 5,922 | 50 |
| Organization | 1,917 | 50 |
| Unlabelled, doubted | 5,141 | 50 |
| Unlabelled, trusted | 151,742 | 50 |

The trusted words are as important as the doubted ones. Without them we could count false alarms but not the
errors that the rule misses.

## Reviewers

- Two people who read Sorani fluently, working separately. One reviewer is useful, but then
  agreement cannot be measured.
- They see the sentence, the marked word and six answers. They do not see the corpus label, our trust value or the
  stratum, and they are not told how many labels we suspect.
- They use a code, not their name. The form works offline and sends nothing.

## Question and answers

> Is the marked word part of a name in this sentence? If it belongs to a longer name, answer for the whole name.

| Answer | Use it for | Example |
| --- | --- | --- |
| Person | Names of people, also nicknames used as names | ئازاد as a man's name |
| Place | Countries, cities, regions, rivers, mountains | هەولێر |
| Organization | Parties, companies, ministries, teams, media | فیفا |
| Other name | Any other name: a book, a law, an event | |
| Not a name | Ordinary words, also titles and professions | وەزیر |
| Unsure | The sentence does not settle it | |

- Many Kurdish names are also ordinary words. The sentence decides.
- A country that acts as a government is still a place.
- Do not look up the corpus. Looking up whether a person or place exists is allowed.

## Steps

```bash
# 1. Draw the sample (once; an existing sample is never replaced)
.venv-ner/bin/python -m kurdish_nlp.distillation.review sample
# 2. Give each reviewer only artifacts/distillation/review/review-form.html.
#    key.json holds the corpus labels and stays with us.
# 3. Each reviewer saves a CSV file. Then:
.venv/bin/python -m kurdish_nlp.distillation.review score review-A.csv review-B.csv
```

The form contains sentences from Adyan (CC BY 4.0). It is not in the repository.

## Analysis, fixed before any review

- Share of wrong labels per stratum with 95% Wilson intervals. Only items that both reviewers
  answered alike count. *Unsure* and disagreements are reported apart, and no model decides them.
- For persons, both strata are weighted by their size. This gives the share of wrong person labels in
  the corpus, and the share of wrong labels that our rule finds.
- "Other name" agrees with an unlabelled word, because Adyan's other types were not sampled.
- Cohen's kappa between the reviewers. Below 0.6 the guidelines need work before the result is used.

## What the result can change

The rule in the [distillation protocol](distillation-protocol.md) stays as registered. If reviewers find that it doubts mostly
correct labels, the conclusion about noise-aware training must say so. Corrected
labels would be a new corpus version with its own name, never a silent change to `sorani-ner-v2.0`.
