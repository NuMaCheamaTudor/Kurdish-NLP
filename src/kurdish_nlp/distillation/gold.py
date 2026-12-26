"""An independent human-labelled test set that the completed study never used.

    python -m kurdish_nlp.distillation.gold     # what is available, and its overlap

``morad2024`` (Kurmanji POS) splits izafe and case endings from their word. Our
models label whole words, so the pieces are joined again and the stem's tag kept.
The conversion was fixed before any model predicted on this text. The Sorani set
that external-gold.json names arrived after the study; the release
``sorani-ner-karim-v1.0`` holds it.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from kurdish_nlp.corpora.acquire import source_path, verify_source
from kurdish_nlp.corpora.readers import read_morad_gold
from kurdish_nlp.corpora.releases import encoded, screen
from kurdish_nlp.multitask.tasks import records
from kurdish_nlp.pos.conllu import UPOS

REPORT = Path("docs/research/results/distillation/external-gold.json")
SUFFIX = {"IZAFE", "DET"}  # Endings, if written together with the word before them.


def join_endings(record: dict) -> dict | None:
    """Whole words with UPOS labels, or None if tokens and raw text disagree.

    A word made of one stem and endings gets the stem's tag. Punctuation stays a
    word of its own. Anything else, such as a detached izafe, is masked.
    """
    pieces = [re.sub(r"\s", "", t) for t in record["tokens"]]
    if "".join(pieces) != re.sub(r"\s", "", record["text"]):
        return None
    starts, position = set(), 0
    for word in record["text"].split():
        starts.add(position)
        position += len(word)
    groups: list[list[tuple[str, str]]] = []
    position = 0
    for piece, tag in zip(pieces, record["labels"], strict=True):
        joined = groups and position not in starts and tag in SUFFIX
        if joined and groups[-1][0][1] != "PUNCT":
            groups[-1].append((piece, tag))
        else:
            groups.append([(piece, tag)])
        position += len(piece)
    labels = [g[0][1] if g[0][1] in UPOS else None for g in groups]
    return {
        "id": record["id"],
        "tokens": ["".join(p for p, _ in g) for g in groups],
        "labels": labels,
    }


def morad(root: Path) -> tuple[list[dict], dict]:
    source = verify_source(root, "morad2024")
    raw = read_morad_gold(source_path(root, source, "gold_data.tsv"))
    rows = [r for r in map(join_endings, raw) if r]
    pools = {t: records(root, t, "train") for t in ("kmr-ner", "kmr-pos")}
    protected = [r for pool in pools.values() for r in pool]
    protected += records(root, "kmr-pos", "dev")
    kept, overlapping = screen(rows, protected)
    return kept, {
        "sentences_in_file": len(raw),
        "sentences_whose_text_differs_from_tokens": len(raw) - len(rows),
        "sentences_overlapping_training_or_development_text": len(overlapping),
        "sentences": len(kept),
        "words": sum(len(r["tokens"]) for r in kept),
        "scored_words": sum(x is not None for r in kept for x in r["labels"]),
        "tags": dict(Counter(x or "masked" for r in kept for x in r["labels"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    root = parser.parse_args().root
    value = {"morad2024": morad(root)[1], "karim2026": "not available"}
    (root / REPORT).parent.mkdir(parents=True, exist_ok=True)
    (root / REPORT).write_bytes(encoded(value))
    print(json.dumps(value, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
