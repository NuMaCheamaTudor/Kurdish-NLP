"""Machine-readable dataset facts for the Studio. Counts come from the frozen releases.

    python -m kurdish_nlp.corpora.cards

Only names, counts, licenses and label provenance are written, never text.
"""

from __future__ import annotations

import json
from pathlib import Path

from .releases import SPLITS, encoded, release_dir, verify

OUTPUT = Path("docs/research/results/datasets.json")
# label_quality: human, corrected (machine labels corrected by people), silver
# (mostly automatic), derived (by rules from human glosses), none (no labels) or
# source (implied by where a text was collected).
CARDS = {
    "sorani-ner-v2.0": {
        "title": "Adyan",
        "task": "Named entities",
        "language": "Sorani",
        "script": "Arabic",
        "license": "CC BY 4.0",
        "reference": "https://doi.org/10.17632/6gffcrcj75.2",
        "label_quality": "silver",
        "labels_made_by": "Matched against a 12,030-entry lexicon; a random 30% was validated by people",
        "caution": "Scores measure agreement with mostly automatic labels.",
    },
    "sorani-ner-external-v1.0": {
        "title": "AgaCKNER",
        "task": "Named entities",
        "language": "Sorani",
        "script": "Arabic",
        "license": "CC BY 4.0",
        "reference": "https://doi.org/10.17632/b3wvj6jgx8.2",
        "label_quality": "human",
        "labels_made_by": "Two linguists",
        "caution": "Evaluation only. News from one outlet.",
    },
    "kurmanji-ner-v1.0": {
        "title": "KuNER",
        "task": "Named entities",
        "language": "Kurmanji",
        "script": "Latin",
        "license": "CC BY 4.0",
        "reference": "https://aclanthology.org/2025.winlp-main.8/",
        "label_quality": "human",
        "labels_made_by": "Native speakers",
        "caution": "News text only.",
    },
    "sorani-pos-v1.0": {
        "title": "Kurdish_POS",
        "task": "Part of speech",
        "language": "Sorani",
        "script": "Arabic",
        "license": "CC BY 4.0",
        "reference": "https://doi.org/10.57967/hf/9940",
        "label_quality": "corrected",
        "labels_made_by": "Tagged by a CRF, then corrected by two experts",
        "caution": "The splits are made by this project. Eight coarse tags, not UPOS.",
    },
    "kurmanji-pos-v2.1": {
        "title": "UD Kurmanji and Bezeyni",
        "task": "Part of speech",
        "language": "Kurmanji",
        "script": "Latin",
        "license": "CC BY-SA 4.0",
        "reference": "https://universaldependencies.org/treebanks/kmr_kurmanji/",
        "label_quality": "human",
        "labels_made_by": "Universal Dependencies annotators",
        "caution": "Very little training data. Development scores are noisy.",
    },
    "ud-donors-v1.0": {
        "title": "UD Persian Seraji and Turkish BOUN",
        "task": "Part of speech",
        "language": "Persian, Turkish",
        "script": "Arabic, Latin",
        "license": "CC BY-SA 4.0",
        "reference": "https://universaldependencies.org/",
        "label_quality": "human",
        "labels_made_by": "Universal Dependencies annotators; Persian was converted from manual labels",
        "caution": "Training data only.",
    },
    "sorani-ner-karim-v1.0": {
        "title": "Karim 2026",
        "task": "Named entities",
        "language": "Sorani",
        "script": "Arabic",
        "license": "CC BY 4.0",
        "reference": "https://doi.org/10.17632/8xvxmpwrv6.1",
        "label_quality": "human",
        "labels_made_by": "The authors and two linguists; 8,910 training sentences are automatic copies",
        "caution": "Almost no punctuation. 7% of the labels of repeated sentences disagree.",
    },
    "kurmanji-pos-glossed-v1.0": {
        "title": "Multi-CAST Northern Kurdish",
        "task": "Part of speech",
        "language": "Kurmanji",
        "script": "Latin",
        "license": "CC BY 4.0",
        "reference": "https://multicast.aspra.uni-bamberg.de/#nkurd",
        "label_quality": "derived",
        "labels_made_by": "Derived by rules from the glosses of linguists",
        "caution": "Not gold tags. Three spoken narratives by two speakers. No test part.",
    },
    "ud-relatives-v1.0": {
        "title": "UD Mukri and Zazaki",
        "task": "Part of speech",
        "language": "Mukri Sorani, Zazaki",
        "script": "Latin",
        "license": "CC BY-SA 4.0",
        "reference": "https://universaldependencies.org/",
        "label_quality": "human",
        "labels_made_by": "Universal Dependencies annotators",
        "caution": "Training data only.",
    },
    "sorani-ud-darbest-v1.0": {
        "title": "Darbest",
        "task": "Part of speech, morphology, dependencies",
        "language": "Sorani",
        "script": "Arabic",
        "license": "CC BY-NC 4.0",
        "reference": "https://doi.org/10.17632/msy32gzj9j.3",
        "label_quality": "silver",
        "labels_made_by": "An LLM with targeted expert correction; people verified the 500 test sentences",
        "caution": "Non-commercial use. The error rate of the training labels is unknown.",
    },
    "kurmanji-text-v1.0": {
        "title": "Kurmanji Wikipedia sample",
        "task": "Text without labels",
        "language": "Kurmanji",
        "script": "Latin",
        "license": "CC BY-SA 4.0",
        "reference": "https://dumps.wikimedia.org/kuwiki/20261001/",
        "label_quality": "none",
        "labels_made_by": "Nobody; models predict labels during training",
        "caution": "Training data only.",
    },
    "sorani-text-v1.0": {
        "title": "Sorani Wikipedia sample",
        "task": "Text without labels",
        "language": "Sorani",
        "script": "Arabic",
        "license": "CC BY-SA 4.0",
        "reference": "https://dumps.wikimedia.org/ckbwiki/20260801/",
        "label_quality": "none",
        "labels_made_by": "Nobody; models predict labels during training",
        "caution": "Training data only.",
    },
    "dataset-v1": {
        "title": "Language ID Dataset V1",
        "task": "Language identification",
        "language": "Sorani, Kurmanji, Southern Kurdish and four others",
        "script": "Arabic, Latin",
        "license": "Several; see the documentation",
        "reference": "https://github.com/NuMaCheamaTudor/Kurdish-NLP/blob/main/docs/language-identification.md",
        "label_quality": "source",
        "labels_made_by": "The language each source declares",
        "caution": "Test data comes from the same sources as the training data.",
    },
    "speech-fleurs-v1.0": {
        "title": "FLEURS (dev and test)",
        "task": "Speech recognition",
        "language": "English, Romanian",
        "script": "Latin",
        "license": "CC BY 4.0",
        "reference": "https://huggingface.co/datasets/google/fleurs",
        "label_quality": "human",
        "labels_made_by": "Speakers read given sentences aloud",
        "caution": "Counts are recordings. Read speech, not conversation. All Romanian speakers are labelled male.",
    },
    "translation-flores200-v1.0": {
        "title": "FLORES-200",
        "task": "Translation",
        "language": "English, Romanian, Sorani, Kurmanji",
        "script": "Latin, Arabic",
        "license": "CC BY-SA 4.0",
        "reference": "https://arxiv.org/abs/2207.04672",
        "label_quality": "human",
        "labels_made_by": "Professional translators, reviewed by a second provider",
        "caution": "Evaluation only. One reference translation per sentence.",
    },
}


def counts(root: Path, name: str) -> dict[str, int]:
    if name == "sorani-ner-v2.0":
        lock = json.loads((root / "configs/ner/ner-v2.lock.json").read_text("utf-8"))
        return {s: lock["segments"][s] for s in SPLITS}
    if name == "dataset-v1":
        path = root / "configs/langid/dataset-v1.lock.json"
        by_label = json.loads(path.read_text("utf-8"))["counts"].values()
        return {s: sum(c[s] for c in by_label) for s in SPLITS}
    manifest = verify(root, name)
    return {s: manifest["splits"][s]["records"] for s in SPLITS}


def build(root: Path) -> dict:
    return {
        "datasets": [
            {"release": name, **card, "records": counts(root, name)}
            for name, card in CARDS.items()
        ]
    }


def main() -> None:
    root = Path.cwd()
    if not release_dir(root, "kurmanji-ner-v1.0").is_dir():
        raise SystemExit("Build the corpora first: python -m kurdish_nlp.corpora build")
    (root / OUTPUT).write_bytes(encoded(build(root)))
    print(OUTPUT)


if __name__ == "__main__":
    main()
