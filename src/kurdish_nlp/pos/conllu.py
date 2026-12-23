"""Lossless CoNLL-U records with structural checks, not silent row dropping.

This validates the supported UD v2 structure and annotation syntax, not every
language-specific constraint of the official UD validator. Original comments,
MWT/empty-node rows, FEATS, MISC and source text survive in prepared records.
UPOS scoring uses integer-ID syntactic words, not surface or subword tokens.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter, defaultdict

UPOS = (
    "ADJ",
    "ADP",
    "ADV",
    "AUX",
    "CCONJ",
    "DET",
    "INTJ",
    "NOUN",
    "NUM",
    "PART",
    "PRON",
    "PROPN",
    "PUNCT",
    "SCONJ",
    "SYM",
    "VERB",
    "X",
)
WORD = re.compile(r"[1-9][0-9]*\Z")
RANGE = re.compile(r"([1-9][0-9]*)-([1-9][0-9]*)\Z")
EMPTY = re.compile(r"(0|[1-9][0-9]*)\.([1-9][0-9]*)\Z")
FEATURE = re.compile(
    r"[A-Z][A-Za-z0-9]*(?:\[[a-z0-9]+\])?=[A-Za-z0-9]+(?:,[A-Za-z0-9]+)*\Z"
)


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def features(value: str) -> dict[str, str]:
    if value == "_":
        return {}
    parts = value.split("|")
    if any(not FEATURE.fullmatch(part) for part in parts):
        raise ValueError("invalid FEATS syntax")
    result = dict(part.split("=", 1) for part in parts)
    if len(result) != len(parts):
        raise ValueError("duplicate feature key")
    if any(
        len(value.split(",")) != len(set(value.split(","))) for value in result.values()
    ):
        raise ValueError("duplicate feature value")
    return result


def words(record: dict) -> list[list[str]]:
    return [row for row in record["rows"] if WORD.fullmatch(row[0])]


def source_group(sent_id: str, comments: list[str]) -> tuple[str, str]:
    for comment in comments:
        if comment.startswith("# newdoc id = "):
            return "document:" + comment.split(" = ", 1)[1], "explicit_document"
    parts = sent_id.rsplit(":", 2)
    # This is a conservative source-stream proxy, not proof of article identity.
    return "stream:" + (parts[0] if len(parts) == 3 else sent_id), "source_stream_proxy"


def parse(text: str) -> tuple[list[dict], list[dict]]:
    records, issues = [], []
    document = None
    for ordinal, block in enumerate(re.split(r"\n\s*\n", text.strip()), 1):
        if not block.strip():
            continue
        comments, rows = [], []
        errors, warnings = [], []
        for line in block.splitlines():
            if line.startswith("#"):
                comments.append(line)
                if line.startswith("# newdoc id = "):
                    document = line.split(" = ", 1)[1]
            elif line:
                row = line.split("\t")
                if len(row) != 10 or any(not field for field in row):
                    errors.append("row must have ten nonempty tab-separated fields")
                    continue
                rows.append(row)
        sids = [
            c.removeprefix("# sent_id = ")
            for c in comments
            if c.startswith("# sent_id = ")
        ]
        sid = sids[0] if sids else f"missing-id:{ordinal}"
        if len(sids) != 1:
            errors.append("exactly one sent_id is required")
        texts = [
            c.removeprefix("# text = ") for c in comments if c.startswith("# text = ")
        ]
        if len(texts) != 1:
            warnings.append("missing or repeated original # text comment")
        group, group_quality = source_group(sid, comments)
        if document is not None:
            group, group_quality = "document:" + document, "explicit_document"
        record = {
            "sent_id": sid,
            "comments": comments,
            "rows": rows,
            "text": texts[0] if texts else None,
            "group": group,
            "group_quality": group_quality,
        }
        integer = words(record)
        ids = [int(r[0]) for r in integer]
        if not integer or ids != list(range(1, len(integer) + 1)):
            errors.append("word IDs must be contiguous starting at one")
        if len({r[0] for r in rows}) != len(rows):
            errors.append("repeated row ID")
        order = []
        for row in rows:
            if WORD.fullmatch(row[0]):
                order.append((int(row[0]), 0))
            elif match := RANGE.fullmatch(row[0]):
                order.append((int(match[1]), -1))
            elif match := EMPTY.fullmatch(row[0]):
                order.append((int(match[1]), int(match[2])))
        if order != sorted(order):
            errors.append("rows are not in CoNLL-U ID order")
        roots, heads, ranges, empty_indices = 0, {}, [], defaultdict(list)
        for position, row in enumerate(rows):
            token_id = row[0]
            if any(" " in row[i] for i in (0, 3, 4, 5, 6, 7, 8)):
                errors.append("space in a restricted CoNLL-U field")
            if unicodedata.normalize("NFC", "\t".join(row)) != "\t".join(row):
                warnings.append("non-NFC annotation; original bytes retained")
            if WORD.fullmatch(token_id):
                if row[3] not in UPOS:
                    errors.append("unknown or missing UPOS")
                try:
                    features(row[5])
                except ValueError as error:
                    errors.append(str(error))
                if (
                    not row[6].isdigit()
                    or not 0 <= int(row[6]) <= len(integer)
                    or row[6] == token_id
                ):
                    errors.append("invalid dependency head")
                else:
                    head = int(row[6])
                    heads[int(token_id)] = head
                    roots += head == 0
                    if (head == 0) != (row[7] == "root"):
                        errors.append("root relation/head mismatch")
                if not re.fullmatch(r"[a-z]+(?::[a-z_]+)?", row[7]):
                    errors.append("invalid dependency relation")
            elif match := RANGE.fullmatch(token_id):
                start, end = map(int, match.groups())
                ranges.append((start, end))
                if not 1 <= start < end <= len(integer):
                    errors.append("invalid multiword-token range")
                if any(row[i] != "_" for i in (2, 3, 4, 6, 7, 8)) or row[5] not in (
                    "_",
                    "Typo=Yes",
                ):
                    errors.append("multiword token carries word-only annotations")
                if (
                    start not in ids
                    or next((i for i, r in enumerate(rows) if r[0] == str(start)), -1)
                    != position + 1
                ):
                    errors.append("multiword-token range must precede its first word")
            elif match := EMPTY.fullmatch(token_id):
                base, index = map(int, match.groups())
                empty_indices[base].append(index)
                if base > len(integer) or row[6:8] != ["_", "_"] or row[8] == "_":
                    errors.append("invalid empty-node annotations")
                if row[3] != "_" and row[3] not in UPOS:
                    errors.append("invalid empty-node UPOS")
                try:
                    features(row[5])
                except ValueError as error:
                    errors.append(str(error))
            else:
                errors.append("invalid CoNLL-U ID")
        if roots != 1:
            errors.append("exactly one basic dependency root is required")
        for token_id in heads:
            seen, node = set(), token_id
            while node:
                if node in seen or node not in heads:
                    errors.append("cyclic or disconnected basic dependency tree")
                    break
                seen.add(node)
                node = heads[node]
        covered = []
        for start, end in ranges:
            covered.extend(range(start, end + 1))
        if len(covered) != len(set(covered)):
            errors.append("overlapping multiword-token ranges")
        for indices in empty_indices.values():
            if indices != list(range(1, len(indices) + 1)):
                errors.append("empty-node suffixes must be consecutive")
        known_ids = {r[0] for r in rows if not RANGE.fullmatch(r[0])} | {"0"}
        for row in rows:
            if row[8] != "_":
                for edge in row[8].split("|"):
                    head, sep, relation = edge.partition(":")
                    if not sep or head not in known_ids or not relation:
                        errors.append("invalid enhanced dependency edge")
        if not text.endswith("\n\n"):
            warnings.append("file lacks final blank line")
        normalized = " ".join(
            unicodedata.normalize("NFC", r[1]).casefold() for r in integer
        )
        record.update(
            word_sha256=digest("\t".join(r[1] for r in integer)),
            normalized_sha256=digest(normalized),
            text_sha256=digest(record["text"]) if record["text"] is not None else None,
        )
        records.append(record)
        if errors or warnings:
            issues.append(
                {
                    "sent_id": sid,
                    "errors": sorted(set(errors)),
                    "warnings": sorted(set(warnings)),
                }
            )
    return records, issues


def statistics(records: list[dict]) -> dict:
    tag_counts, xpos, feats, bundles, groups = (
        Counter(),
        Counter(),
        Counter(),
        Counter(),
        Counter(),
    )
    mapping = defaultdict(set)
    mwt = empty = annotated = 0
    for record in records:
        groups[record["group"]] += 1
        for row in record["rows"]:
            mwt += bool(RANGE.fullmatch(row[0]))
            empty += bool(EMPTY.fullmatch(row[0]))
        for row in words(record):
            tag_counts[row[3]] += 1
            xpos[row[4]] += 1
            mapping[row[4]].add(row[3])
            bundles[row[5]] += 1
            if row[5] != "_":
                annotated += 1
                feats.update(row[5].split("|"))
    return {
        "sentences": len(records),
        "syntactic_words": sum(tag_counts.values()),
        "surface_tokens": sum(tag_counts.values())
        - sum(
            int(row[0].split("-")[1]) - int(row[0].split("-")[0])
            for r in records
            for row in r["rows"]
            if RANGE.fullmatch(row[0])
        ),
        "multiword_tokens": mwt,
        "empty_nodes": empty,
        "upos": dict(sorted(tag_counts.items())),
        "xpos": dict(sorted(xpos.items())),
        "feature_value_counts": dict(sorted(feats.items())),
        "feature_names": sorted({f.split("=", 1)[0] for f in feats}),
        "feature_bundles": dict(sorted(bundles.items())),
        "words_with_features": annotated,
        "source_groups": dict(sorted(groups.items())),
        "xpos_with_multiple_upos": {
            k: sorted(v) for k, v in sorted(mapping.items()) if len(v) > 1
        },
        "missing_upos": sorted(set(UPOS) - set(tag_counts)),
    }
