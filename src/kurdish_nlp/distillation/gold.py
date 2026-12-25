"""Independent human-labelled test sets that the completed study never used.

    python -m kurdish_nlp.distillation.gold     # what is available, and its overlap

``morad2024`` (Kurmanji POS) splits izafe and case endings from their word. Our
models label whole words, so the pieces are joined again and the stem's tag kept.
``karim2026`` (Sorani NER) must be downloaded by hand; see external-gold.json.
Both conversions were fixed before any model predicted on these texts.
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

from kurdish_nlp.corpora.acquire import source_path, verify_source
from kurdish_nlp.corpora.readers import SHEET, read_morad_gold
from kurdish_nlp.corpora.releases import encoded, screen
from kurdish_nlp.multitask.tasks import records
from kurdish_nlp.ner.dataset import sha256
from kurdish_nlp.pos.conllu import UPOS

SOURCES = Path("configs/distillation/external-gold.json")
REPORT = Path("docs/research/results/distillation/external-gold.json")
SUFFIX = {"IZAFE", "DET"}  # Endings, if written together with the word before them.
KINDS = {
    "PER": ("PER", "PERSON"),
    "LOC": ("LOC", "LOCATION", "GPE", "COUNTRY", "CITY", "PLACE"),
    "ORG": ("ORG", "ORGANIZATION", "ORGANISATION", "POLITICAL_PARTY", "PARTY"),
}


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


def sheet_rows(path: Path):
    """Cells A to C as text. Streams, because the file has 420,896 rows."""
    with zipfile.ZipFile(path) as archive:
        shared = []
        with archive.open("xl/sharedStrings.xml") as stream:
            for _, node in ElementTree.iterparse(stream):
                if node.tag == SHEET + "si":
                    shared.append("".join(t.text or "" for t in node.iter(SHEET + "t")))
                    node.clear()
        with archive.open("xl/worksheets/sheet1.xml") as stream:
            for _, node in ElementTree.iterparse(stream):
                if node.tag != SHEET + "row":
                    continue
                cells = {}
                for cell in node.iter(SHEET + "c"):
                    value = cell.find(SHEET + "v")
                    if value is not None:
                        text = value.text or ""
                        column = re.match("[A-Z]+", cell.get("r")).group()
                        cells[column] = (
                            shared[int(text)] if cell.get("t") == "s" else text
                        )
                yield tuple(cells.get(c, "").strip() for c in "ABC")
                node.clear()


def read_karim(path: Path) -> tuple[list[dict], dict]:
    """Sentence, Word and Tag columns; only persons, places and organizations."""
    kind_of = {name: kind for kind, names in KINDS.items() for name in names}
    result, types, orphans, current = [], Counter(), 0, None
    rows = sheet_rows(path)
    if [c.casefold() for c in next(rows)] != ["sentence", "word", "tag"]:
        raise ValueError("Unexpected spreadsheet header")
    for sentence, word, tag in rows:
        if not word:
            continue
        if not result or (sentence and sentence != current):
            result.append(
                {"id": f"karim-{len(result) + 1:05d}", "tokens": [], "labels": []}
            )
            current = sentence
        prefix, _, name = tag.partition("-")
        types[name or tag] += prefix != "I"
        kind = kind_of.get(name.upper().replace(" ", "_"))
        label = f"{prefix}-{kind}" if kind and prefix in "BI" else "O"
        previous = result[-1]["labels"][-1] if result[-1]["labels"] else "O"
        if label.startswith("I-") and previous[2:] != kind:
            label, orphans = f"B-{kind}", orphans + 1
        result[-1]["tokens"].append(word)
        result[-1]["labels"].append(label)
    if not any(x != "O" for r in result for x in r["labels"]):
        raise ValueError("No person, place or organization label was recognized")
    return result, {"entity_types_in_file": dict(types), "orphan_inside_tags": orphans}


def karim(root: Path) -> tuple[list[dict], dict] | None:
    source = json.loads((root / SOURCES).read_text("utf-8"))["karim2026"]
    path = root / source["path"]
    if not path.is_file():
        return None
    if sha256(path) != source["sha256"]:
        raise ValueError(f"{path.name} is not the published file")
    rows, audit = read_karim(path)
    protected = [r for s in ("train", "dev") for r in records(root, "ckb-ner", s)]
    kept, overlapping = screen(rows, protected + records(root, "ckb-pos", "train"))
    return kept, {
        **audit,
        "sentences_in_file": len(rows),
        "sentences_overlapping_training_or_development_text": len(overlapping),
        "sentences": len(kept),
        "words": sum(len(r["tokens"]) for r in kept),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    root = parser.parse_args().root
    found = karim(root)
    value = {
        "morad2024": morad(root)[1],
        "karim2026": found[1] if found else "not available",
    }
    (root / REPORT).parent.mkdir(parents=True, exist_ok=True)
    (root / REPORT).write_bytes(encoded(value))
    print(json.dumps(value, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
