"""Typical errors in the saved test output. Not registered: written after the results.

    python -m kurdish_nlp.speech.posthoc

Runs no model. Writes ``docs/research/results/speech/posthoc-errors.json``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from . import data
from .benchmark import LANGUAGES, RUNS, TARGETS, config, one_per_sentence, write
from .engines import repetition

LOOP = 2.4  # The same limit as for recognized text in ``SessionConfig``.
WESTERN = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "0123456789" * 2)


def digits(text: str) -> list[str]:
    """Every number of a text, whatever its digits and its separators look like."""
    joined = re.sub(r"(?<=\d)[.,٫٬\s](?=\d)", "", text.translate(WESTERN))
    return sorted(re.findall(r"\d+", joined))


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def translations(root: Path) -> dict[str, dict[str, int]]:
    records = data.rows(root, data.PARALLEL, "test")
    found = read(root / RUNS / "translation-test.jsonl")
    result = {}
    for source in LANGUAGES:
        for target in TARGETS:
            pairs = [
                (r[source], f[f"{source}-{target}"])
                for r, f in zip(records, found, strict=True)
            ]
            numbers = [(a, b) for a, b in pairs if digits(a)]
            result[f"{source}-{target}"] = {
                "sentences": len(pairs),
                "loops": sum(repetition(b) > LOOP for _, b in pairs),
                "with_numbers": len(numbers),
                "numbers_kept": sum(digits(a) == digits(b) for a, b in numbers),
            }
    return result


def streams(root: Path) -> dict[str, dict[str, int]]:
    settings, result = config(root), {}
    for language in LANGUAGES:
        records = one_per_sentence(
            data.speech(root, language, "test"),
            settings["test"]["stream_sentences"],
            settings["seed"],
        )
        blocks = read(root / RUNS / f"stream-{language}-test.jsonl")
        rows = [row for block in blocks for row in block["rows"]]
        assert len(rows) == len(records)
        result[language] = {
            "sentences": len(rows),
            "cut_into_pieces": sum(r["segments"] > 1 for r in rows),
            "with_a_piece_in_the_wrong_language": sum(
                any(x != language for x in r["languages"]) for r in rows
            ),
            "loops_in_subtitles": sum(
                any(repetition(r[t]) > LOOP for t in TARGETS) for r in rows
            ),
        }
    return result


def main() -> None:
    root = Path.cwd()
    value = {
        "registered": False,
        "translation": translations(root),
        "live": streams(root),
    }
    write(root, "posthoc-errors", value)
    print(json.dumps(value, indent=1))


if __name__ == "__main__":
    main()
