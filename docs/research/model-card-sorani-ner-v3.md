# Model card: Sorani NER v3

| | |
| --- | --- |
| Task | Named entities in Sorani (Arabic script), 15 types |
| Types | PER, GEO (countries, cities, regions), LOC (other places), ORG, DATE, TIME, NUMBER, MONEY, NATIONALITY, COMPETITION, MILITARY, ATTACK, PHONE, THANKS, BLOOD_TYPE |
| Architecture | XLM-RoBERTa base encoder with one linear layer |
| Run | `ner-text`, seed 1729. Arm and seed were fixed before the held-out evaluation |
| Training data | [Karim (2026)](datasets.md#sorani-ner-karim-v10): 11,263 human-labelled sentences and 8,910 automatic copies of them; 8,000 Wikipedia sentences labelled by three earlier models of this study |
| Size | 1.1 GB |
| Integrity | Digest pinned in `configs/datacentric/deployment-v1.lock.json`; the server checks it before loading |
| Availability | Local export; not hosted publicly |
| State | **Default for Sorani entities in the Studio** since 2026-12-27. It met the condition that was registered before the evaluation |
| Licenses of the training data | CC BY 4.0 (Karim), CC BY-SA 4.0 (Wikipedia) |

## Results

Scores of exactly these weights. Means of three seeds and the discussion are in the [results](data-centric-results.md).

| Held-out data | v3 | v2 | Labels made by |
| --- | ---: | ---: | --- |
| AgaCKNER, general news, 3 types | **59.44** | 34.03 | Two linguists, independent of the training data |
| Karim test, 3 types | 80.74 | 16.56 | Annotators of the training data |
| Karim test, 15 types | 84.36 | - | Annotators of the training data |

Micro F1 without punctuation. By type on AgaCKNER (three seeds): persons 68.30, places 64.88, organizations 42.31.

**Which number to expect?** On text like Karim's (news, sports, reports of attacks) about 84. On other news, closer to 59. The second number also contains differences between annotation guidelines.

## Differences from v2

- It marks far fewer ordinary words as persons. In a comparable earlier model, 17.37% of the marked persons were right; here 67.74%.
- Countries are GEO. v2 types such as POSITION, EVENT, EQUIPMENT and MISC do not exist here. DATE replaces DAY and MONTH, and MONEY marks whole amounts. TIME, NUMBER and PHONE are new.
- It reads both spellings of ە as one. Offsets always refer to the original text.

## Limitations

- **Organizations**: more than a third are missed on independent news.
- **Rare types** come from few kinds of text. THANKS, BLOOD_TYPE and ATTACK follow fixed phrases in the training corpus. Do not expect them to work elsewhere.
- عێراق ("Iraq") is often unlabelled in the training data, so the model may miss it.
- The training text has almost no punctuation. The Studio removes punctuation from the edges of entities.
- Only standard written Sorani in Arabic script was tested. No conversation, no social media.
- Confidence values are not calibrated.

## Intended use

Research, teaching and assisted annotation with human review. The model finds names, phone numbers and nationalities of people. Do not use it for screening, profiling or surveillance, or for decisions about people.
