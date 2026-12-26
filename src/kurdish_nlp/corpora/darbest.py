"""Darbest: a Sorani treebank with labels that are mostly written by an LLM.

According to its description, two linguists annotated 100 seed sentences, 500
separate sentences were verified by humans, and the other 69,000 were annotated by
an LLM with corrections. Only the 500 count as human evidence here; the rest are
silver labels.
"""

from __future__ import annotations

from pathlib import Path

from kurdish_nlp.pos.conllu import UPOS, parse, words

SILVER = ("ku_darbest-ud-train.conllu", "ku_darbest-ud-dev.conllu")
VERIFIED = "ku_darbest-LLM-eval-500.conllu"


def read_darbest(path: Path, prefix: str) -> list[dict]:
    """Words with UPOS, lemma, features, head and relation, all word-aligned."""
    parsed, issues = parse(path.read_text("utf-8"))
    broken = {issue["sent_id"] for issue in issues if issue["errors"]}
    records = []
    for number, sentence in enumerate(parsed, 1):
        if sentence["sent_id"] in broken:
            continue
        rows = words(sentence)
        heads = [int(r[6]) if r[6].isdigit() else -1 for r in rows]
        if heads.count(0) != 1 or max(heads) > len(rows):
            heads = [-1] * len(rows)  # Not a tree: usable for tags, not for parsing.
        records.append(
            {
                "id": f"{prefix}-{number:05d}",
                "tokens": [r[1] for r in rows],
                "labels": [r[3] if r[3] in UPOS else None for r in rows],
                "lemmas": [r[2] for r in rows],
                "features": [r[5] for r in rows],
                "heads": heads,
                "relations": [r[7] for r in rows],
            }
        )
    return records
