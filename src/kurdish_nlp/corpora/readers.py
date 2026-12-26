"""Strict readers. Labels are never guessed: an unusable label becomes ``None``."""

from __future__ import annotations

import re
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

from kurdish_nlp.pos.conllu import parse, words

SHEET = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

# Native labels of the Kurdish_POS spreadsheet -> English names used by its authors.
SORANI_POS = {
    "ناو": "NOUN",
    "کار": "VERB",
    "هاوەڵناو": "ADJ",
    "هاوەڵکار": "ADV",
    "جێناو": "PRON",
    "ئامڕاز": "PART",
    "ژمارە": "NUM",
    "هێماکان": "PUNCT",
}
SORANI_POS_TAGS = tuple(sorted(SORANI_POS.values()))
KUNER_TYPES = ("LOC", "MISC", "ORG", "PER")
AGACKNER_TYPES = ("DATE", "LOC", "MISC", "ORG", "PER")
KUNER_TAG = re.compile(r"O|[BI]-(?:LOC|MISC|ORG|PER)")


def read_conll_ner(path: Path, prefix: str) -> list[dict]:
    """CoNLL-2003 columns: token, two unused columns, BIO tag."""
    records, tokens, tags, first = [], [], [], 1

    def flush():
        if tokens:
            records.append(
                {
                    "id": f"{prefix}-{len(records) + 1:05d}",
                    "line": first,
                    "tokens": list(tokens),
                    "labels": list(tags),
                }
            )
            tokens.clear()
            tags.clear()

    for number, line in enumerate(path.read_text("utf-8").split("\n"), 1):
        if not line.strip():
            flush()
            continue
        fields = line.split("\t") if "\t" in line else line.split()
        if len(fields) != 4 or not fields[0].strip():
            raise ValueError(f"{path.name}:{number}: expected four columns")
        if not KUNER_TAG.fullmatch(fields[3]):
            raise ValueError(f"{path.name}:{number}: unknown tag {fields[3]!r}")
        if not tokens:
            first = number
        tokens.append(fields[0])
        tags.append(fields[3])
    flush()
    return records


def read_agackner(path: Path) -> tuple[list[dict], dict]:
    """``token tag`` lines. An I- tag that continues nothing starts an entity."""
    known = {"O", *(f"{p}-{kind}" for kind in AGACKNER_TYPES for p in "BI")}
    records, audit = [], Counter()
    for block in re.split(r"\n\s*\n", path.read_text("utf-8").strip()):
        tokens, labels = [], []
        for line in block.split("\n"):
            fields = line.split()
            if len(fields) != 2 or fields[1] not in known:
                raise ValueError(f"{path.name}: malformed row {line!r}")
            label, previous = fields[1], labels[-1] if labels else "O"
            if label.startswith("I-") and previous[2:] != label[2:]:
                label = "B" + label[1:]
                audit["orphan_inside_tags_read_as_begin"] += 1
            tokens.append(fields[0])
            labels.append(label)
        records.append(
            {"id": f"aga-{len(records) + 1:05d}", "tokens": tokens, "labels": labels}
        )
    return records, dict(audit)


def read_conllu(path: Path, prefix: str) -> list[dict]:
    """UD syntactic words with gold UPOS; structural errors are fatal."""
    parsed, issues = parse(path.read_text("utf-8"))
    broken = [issue for issue in issues if issue["errors"]]
    if broken:
        raise ValueError(f"{path.name}: invalid CoNLL-U {broken[0]}")
    return [
        {
            "id": f"{prefix}-{record['sent_id']}",
            "tokens": [row[1] for row in words(record)],
            "labels": [row[3] for row in words(record)],
        }
        for record in parsed
    ]


def _spreadsheet(path: Path):
    with zipfile.ZipFile(path) as archive:
        shared = [
            "".join(node.text or "" for node in item.iter(SHEET + "t"))
            for item in ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
        ]
        sheet = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
    for row in sheet.iter(SHEET + "row"):
        cells = {}
        for cell in row.iter(SHEET + "c"):
            value = cell.find(SHEET + "v")
            if value is not None:
                column = re.match("[A-Z]+", cell.get("r")).group()
                cells[column] = (
                    shared[int(value.text)] if cell.get("t") == "s" else value.text
                )
        yield int(row.get("r")), cells.get("A"), cells.get("B"), cells.get("C")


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


def read_sorani_pos(path: Path) -> tuple[list[dict], dict]:
    """Token/POS/Sentence rows -> passages.

    A passage ends when the Sentence cell changes, or when its tokens start
    again from the beginning of the same text (the file repeats passages).
    """
    rows = _spreadsheet(path)
    header = next(rows)
    if header[1:] != ("Token", "POS", "Sentence"):
        raise ValueError("Unexpected spreadsheet header")
    records, masked, audit = [], Counter(), Counter()
    current, text, cursor = None, None, 0
    for line, token, tag, sentence in rows:
        token = (token or "").strip()
        if not token or sentence is None:
            audit["rows_without_token_or_sentence"] += 1
            continue
        position = sentence.find(token, cursor if sentence == text else 0)
        restart = sentence == text and position < 0 and sentence.find(token) == 0
        if current is None or sentence != text or restart:
            current = {
                "id": f"ckb-pos-{len(records) + 1:05d}",
                "line": line,
                "tokens": [],
                "labels": [],
            }
            records.append(current)
            text, cursor = sentence, 0
            position = sentence.find(token)
            audit["restarted_passages"] += bool(restart)
        if position >= 0:
            cursor = position + len(token)
        else:
            audit["tokens_not_found_in_order"] += 1
        # Only invisible/blank padding is removed; misspelled labels stay unusable.
        native = (tag or "").strip(" \u200c\t")
        label = SORANI_POS.get(native)
        if label is None:
            masked[native or "<empty>"] += 1
        current["tokens"].append(token)
        current["labels"].append(label)
    audit["rows"] = sum(len(record["tokens"]) for record in records)
    return records, {**audit, "masked_labels": dict(sorted(masked.items()))}


def read_morad_gold(path: Path) -> list[dict]:
    """Raw sentence, blank row, then token/tag rows, repeated per sentence."""
    records, tokens, tags, text = [], [], [], None

    def flush():
        if tokens:
            records.append(
                {
                    "id": f"morad-{len(records) + 1:03d}",
                    "text": text,
                    "tokens": list(tokens),
                    "labels": list(tags),
                }
            )
            tokens.clear()
            tags.clear()

    for line in path.read_text("utf-8").split("\n"):
        fields = [field.strip() for field in line.rstrip("\r").split("\t")]
        if len(fields) > 1 and fields[0] and fields[1]:
            tokens.append(fields[0])
            tags.append(fields[1])
        elif fields[0]:
            flush()
            text = fields[0]
    flush()
    return records
