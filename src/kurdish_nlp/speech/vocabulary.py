"""The part of NLLB's output vocabulary that Sorani and Kurmanji can need.

    python -m kurdish_nlp.speech.vocabulary

NLLB scores 256,206 subwords for each word it writes, for 200 languages. That is most
of the work on a CPU. The converted model keeps only the output rows listed in
``configs/speech/target-vocabulary-v1.json``. The input side keeps every subword.

The list holds the subwords of our Kurdish training texts, those of English training
texts (for names, which are often copied), and single letters, digits and marks, so
any other word can still be spelled out. FLORES was not used to make it.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

LIST = Path("configs/speech/target-vocabulary-v1.json")
RELEASES = {
    "ckb": ("sorani-text-v1.0", "sorani-ner-karim-v1.0", "sorani-pos-v1.0"),
    "kmr": ("kurmanji-text-v1.0", "kurmanji-ner-v1.0"),
    "en": (),
}


def single(piece: str) -> bool:
    """One Latin or Arabic letter, digit or ASCII mark, with or without a space."""
    text = piece.lstrip("▁")
    if not text:
        return True
    name = unicodedata.name(text, "") if len(text) == 1 else ""
    return len(text) == 1 and (
        ord(text) < 128 or name.startswith(("LATIN", "ARABIC", "EXTENDED ARABIC"))
    )


def collect(root: Path, pieces) -> dict:
    from kurdish_nlp.multitask.tasks import records

    from .data import rows

    identified = records(root, "lid", "train")
    kept, sizes = set(), {}
    for language, releases in RELEASES.items():
        texts = [r["tokens"] for name in releases for r in rows(root, name, "train")]
        texts += [r["tokens"] for r in identified if r["labels"] == language]
        found = {i for ids in pieces.encode([" ".join(t) for t in texts]) for i in ids}
        sizes[language] = {"sentences": len(texts), "subwords": len(found)}
        kept |= found
    kept |= {i for i in range(pieces.get_piece_size()) if single(pieces.id_to_piece(i))}
    # Without the unknown token the model cannot write "⁇".
    kept -= {pieces.unk_id(), pieces.bos_id(), pieces.eos_id()}
    return {
        "format": 1,
        "releases": {
            **{k: list(v) for k, v in RELEASES.items()},
            "all": ["dataset-v1"],
        },
        "part": "train",
        "found": sizes,
        "pieces": sorted(kept),
    }


def main() -> None:
    import sentencepiece

    from .checkpoints import directory

    root = Path.cwd()
    if (root / LIST).exists():
        raise SystemExit(f"{LIST} exists. Converted models depend on it.")
    path = directory("nllb-200-distilled-600M", root) / "sentencepiece.bpe.model"
    value = collect(root, sentencepiece.SentencePieceProcessor(model_file=str(path)))
    kept = value.pop("pieces")
    text = json.dumps(value, indent=1).removesuffix("\n}")
    (root / LIST).write_text(f'{text},\n "pieces": {json.dumps(kept)}\n}}\n', "utf-8")
    print(value["found"], "kept", len(kept))


if __name__ == "__main__":
    main()
