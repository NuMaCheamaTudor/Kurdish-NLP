"""What KurCorpus 2B contains, measured on every line without unpacking it.

    python -m kurdish_nlp.corpora.kurcorpus

The archive holds one text file without any source or dialect labels. The audit
streams it once (about 25 GB of text) and stores counts, never text.
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

from .acquire import source_path, verify_source
from .releases import encoded

OUTPUT = Path("docs/research/results/datacentric/kurcorpus-audit.json")
PART = 5_000_000
ARABIC = re.compile(rb"[\xd8-\xdb][\x80-\xbf]")
LATIN = re.compile(rb"[A-Za-z]{2}")
FINAL = tuple(m.encode() for m in '.!?؟…"»')
# Function words of Badini, the Arabic-script Kurmanji. Sorani does not use them.
BADINI = tuple(f" {w} ".encode() for w in ("ژ", "ئەڤ", "یێن", "هاتیە", "دگەل"))


def audit(lines) -> dict:
    parts, total = [], 0
    for total, line in enumerate(lines, 1):
        if (total - 1) % PART == 0:
            parts.append(
                dict.fromkeys(
                    ("lines", "words", "unfinished", "badini", "latin_only"), 0
                )
            )
        part, text = parts[-1], line.rstrip()
        part["lines"] += 1
        part["words"] += text.count(b" ") + 1
        part["unfinished"] += not text.endswith(FINAL)
        part["badini"] += any(w in line for w in BADINI)
        part["latin_only"] += not ARABIC.search(line) and bool(LATIN.search(line))

    def share(rows, key):
        return round(sum(r[key] for r in rows) / sum(r["lines"] for r in rows), 5)

    return {
        "lines": total,
        "lines_in_latin_script": sum(p["latin_only"] for p in parts),
        "lines_with_a_badini_function_word": sum(p["badini"] for p in parts),
        "part_size": PART,
        "parts": [
            {
                "lines": p["lines"],
                "words_per_line": share([p], "words"),
                "without_final_mark": share([p], "unfinished"),
                "with_badini_word": share([p], "badini"),
            }
            for p in parts
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    root = parser.parse_args().root
    path = source_path(root, verify_source(root, "kurcorpus"), "KurCorpus.7z")
    command = ["bsdtar", "-xOf", str(path)]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        value = audit(process.stdout)
    if process.returncode:
        raise SystemExit("The archive could not be read")
    (root / OUTPUT).parent.mkdir(parents=True, exist_ok=True)
    (root / OUTPUT).write_bytes(encoded(value))
    print(encoded({k: v for k, v in value.items() if k != "parts"}).decode())


if __name__ == "__main__":
    main()
