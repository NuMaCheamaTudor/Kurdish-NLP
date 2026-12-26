"""Unlabelled Kurdish sentences from the Wikipedia dumps pinned for language ID.

One sentence sample per language, chosen by seeded hash and not by any model:
complete sentences of ordinary length, at most two per article, and few copies of
the sentence patterns that bots wrote for villages and years.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

LENGTH = (6, 45)
PER_ARTICLE = 2
PER_PATTERN = 2
ENDINGS = (".", "!", "?", "؟")
SEED = 1729


def rank(*parts: object) -> bytes:
    return hashlib.sha256(":".join(map(str, (SEED, *parts))).encode()).digest()


def pattern(tokens: list[str]) -> tuple[str, ...]:
    """What remains of a bot sentence without its names and numbers."""
    words = [t for t in tokens if t[:1].isalpha() and t[:1] == t[:1].lower()]
    return (*words[:3], "...", *words[-3:])


def usable(text: str, tokens: list[str]) -> bool:
    letters = [c for c in text if c.isalpha()]
    numbers = sum(t[:1].isdigit() for t in tokens)
    return (
        LENGTH[0] <= len(tokens) <= LENGTH[1]
        and text.endswith(ENDINGS)
        and numbers <= len(tokens) / 4
        and len(letters) >= 0.6 * len(text)
    )


def articles(archive: Path, label: str, share: float):
    """(page id, usable sentences) for a hashed ``share`` of all articles."""
    from kurdish_nlp.langid.acquisition.importers.wikimedia_acquire import (
        iter_dump_pages,
    )
    from kurdish_nlp.langid.acquisition.importers.wikimedia_extract import (
        extract_segments,
    )
    from kurdish_nlp.multitask.tokenizer import segment

    limit = int(share * 2**32)
    for page in iter_dump_pages(archive):
        chosen = int.from_bytes(rank(page["page_id"])[:4], "big") < limit
        if page["namespace"] != "0" or page["redirect"] or not chosen:
            continue
        found, _ = extract_segments(page["wikitext"], label=label, mode="sentence")
        rows = []
        for item in found:
            tokens = [item.text[a:b] for a, b in segment(item.text)]
            if tokens:
                rows.append(
                    {
                        "id": f"wiki-{label}-{page['page_id']}-{item.index}",
                        "article": page["page_id"],
                        "revision": page["revision_id"],
                        "tokens": tokens,
                        "labels": [None] * len(tokens),
                        "usable": not item.flags and usable(item.text, tokens),
                    }
                )
        if rows:
            yield page["page_id"], rows


def sample(pages: list[list[dict]], size: int) -> tuple[list[dict], dict]:
    """``size`` sentences in hash order, limited per article and per pattern."""
    pool = [r for rows in pages for r in rows if r["usable"]]
    pool.sort(key=lambda r: rank(r["id"]))
    seen_articles, seen_patterns, texts, kept = Counter(), Counter(), set(), []
    for row in pool:
        text, shape = tuple(row["tokens"]), pattern(row["tokens"])
        if (
            text in texts
            or seen_articles[row["article"]] == PER_ARTICLE
            or seen_patterns[shape] == PER_PATTERN
        ):
            continue
        texts.add(text)
        seen_articles[row["article"]] += 1
        seen_patterns[shape] += 1
        kept.append({k: v for k, v in row.items() if k != "usable"})
        if len(kept) == size:
            break
    return sorted(kept, key=lambda r: r["id"]), {"usable_sentences": len(pool)}
