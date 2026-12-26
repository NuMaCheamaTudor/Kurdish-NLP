"""Build immutable, manifest-hashed releases from authenticated sources.

Official held-out files are never repartitioned. When a training record overlaps
a held-out record, the *training* record is quarantined and the held-out set is
left byte-for-byte as published.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from kurdish_nlp.ner.dataset import sha256
from kurdish_nlp.ner.grouping import group_records, normalized_tokens, shingles
from kurdish_nlp.pos.conllu import UPOS

from .acquire import load_lock, source_path, verify_source
from .darbest import SILVER, VERIFIED, read_darbest
from .karim import NAMES as KARIM_TYPES
from .karim import read_karim
from .multicast import read_multicast
from .readers import (
    AGACKNER_TYPES,
    KUNER_TYPES,
    SORANI_POS_TAGS,
    read_agackner,
    read_conll_ner,
    read_conllu,
    read_sorani_pos,
)
from .wikipedia import articles, sample

SPLITS = ("train", "dev", "test")
POLICY = {
    "seed": 1729,
    "near_duplicate_shingle": 5,
    "near_duplicate_containment": 0.5,
    "group_jaccard": 0.6,
    "group_min_tokens": 8,
    "sorani_pos_fractions": {"train": 0.8, "dev": 0.1, "test": 0.1},
}


def encoded(value) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode()


def finalize(record: dict, source: str) -> dict:
    if len(record["tokens"]) != len(record["labels"]) or not record["tokens"]:
        raise ValueError(f"{record['id']}: tokens and labels must align")
    text = " ".join(record["tokens"])
    return {
        **record,
        "source": source,
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }


def screen(candidates: list[dict], protected: list[dict]) -> tuple[list, list]:
    """Split candidates into (clean, overlapping-with-protected)."""
    width, limit = (
        POLICY["near_duplicate_shingle"],
        POLICY["near_duplicate_containment"],
    )
    exact, index, sizes = {}, defaultdict(set), []
    for i, record in enumerate(protected):
        norm = normalized_tokens(record["tokens"])
        if norm:
            exact.setdefault(norm, record["id"])
        grams = shingles(norm, width)
        sizes.append(len(grams))
        for gram in grams:
            index[gram].add(i)
    clean, removed = [], []
    for record in candidates:
        norm = normalized_tokens(record["tokens"])
        match = (exact[norm], 1.0) if norm in exact else None
        grams = shingles(norm, width)
        if match is None and grams:
            shared = Counter(i for gram in grams for i in index.get(gram, ()))
            scored = [
                (count / min(len(grams), sizes[i]), -i) for i, count in shared.items()
            ]
            if scored and max(scored)[0] >= limit:
                score, negative = max(scored)
                match = (protected[-negative]["id"], score)
        if match is None:
            clean.append(record)
        else:
            removed.append(
                {**record, "overlaps": match[0], "overlap_score": round(match[1], 4)}
            )
    return clean, removed


def collapse_exact(records: list[dict]) -> tuple[list[dict], dict]:
    """Merge identical token sequences; mask positions whose labels disagree."""
    merged: dict[tuple, dict] = {}
    copies, disagreements, compared = 0, 0, 0
    for record in records:
        key = tuple(record["tokens"])
        if key not in merged:
            merged[key] = {**record, "labels": list(record["labels"]), "copies": 1}
            continue
        kept = merged[key]
        kept["copies"] += 1
        copies += 1
        for i, (left, right) in enumerate(zip(kept["labels"], record["labels"])):
            if left is None or right is None:
                continue
            compared += 1
            if left != right:
                disagreements += 1
                kept["labels"][i] = None
    return list(merged.values()), {
        "duplicate_passages_removed": copies,
        "duplicate_token_pairs_compared": compared,
        "duplicate_token_labels_disagreeing": disagreements,
    }


def assign_groups(records: list[dict]) -> dict[str, list[dict]]:
    """Whole near-duplicate groups go to one split, by seeded hash order."""
    groups, _ = group_records(
        records, POLICY["group_jaccard"], POLICY["group_min_tokens"]
    )
    members = defaultdict(list)
    for record in records:
        record["group"] = groups[record["id"]]
        members[record["group"]].append(record)
    order = sorted(
        members, key=lambda g: hashlib.sha256(f"{POLICY['seed']}:{g}".encode()).digest()
    )
    total = sum(len(record["tokens"]) for record in records)
    fractions = POLICY["sorani_pos_fractions"]
    result, filled = {split: [] for split in SPLITS}, 0
    for group in order:
        position = filled / total
        split = (
            "test"
            if position < fractions["test"]
            else "dev"
            if position < fractions["test"] + fractions["dev"]
            else "train"
        )
        result[split].extend(members[group])
        filled += sum(len(record["tokens"]) for record in members[group])
    for split in SPLITS:
        result[split].sort(key=lambda record: record["id"])
    return result


def isolate(splits: dict[str, list[dict]]) -> tuple[dict, list[dict]]:
    """Protect test first, then dev. Never removes a test record."""
    dev, from_dev = screen(splits["dev"], splits["test"])
    train, from_train = screen(splits["train"], dev + splits["test"])
    quarantine = [{**r, "removed_from": "dev"} for r in from_dev]
    quarantine += [{**r, "removed_from": "train"} for r in from_train]
    return {"train": train, "dev": dev, "test": splits["test"]}, quarantine


def describe(records: list[dict]) -> dict:
    labels = Counter(
        "<masked>" if label is None else label for r in records for label in r["labels"]
    )
    lengths = sorted(len(r["tokens"]) for r in records) or [0]
    return {
        "records": len(records),
        "tokens": sum(len(r["tokens"]) for r in records),
        "by_source": dict(sorted(Counter(r["source"] for r in records).items())),
        "labels": dict(sorted(labels.items())),
        "length_median": lengths[len(lengths) // 2],
        "length_p95": lengths[int(0.95 * (len(lengths) - 1))],
        "length_max": lengths[-1],
    }


def kurmanji_ner(root: Path, lock: dict):
    source = lock["sources"]["kuner"]
    base = root / source["directory"]
    splits = {
        s: [
            finalize(r, "kuner")
            for r in read_conll_ner(base / f"{s}.txt", f"kuner-{s}")
        ]
        for s in SPLITS
    }
    splits, quarantine = isolate(splits)
    return splits, quarantine, {}, ["kuner"], ["O"] + _bio(KUNER_TYPES)


def sorani_pos(root: Path, lock: dict):
    source = lock["sources"]["kurdish-pos-hf"]
    records, audit = read_sorani_pos(root / source["directory"] / "Kurdish_POS.xlsx")
    records = [finalize(r, "kurdish-pos-hf") for r in records]
    records, collapsed = collapse_exact(records)
    splits, quarantine = isolate(assign_groups(records))
    return (
        splits,
        quarantine,
        {**audit, **collapsed},
        ["kurdish-pos-hf"],
        list(SORANI_POS_TAGS),
    )


def kurmanji_pos(root: Path, lock: dict):
    """UD test stays official. The 20 UD train sentences serve as in-domain dev."""
    pinned = json.loads((root / "configs/pos/source-v2.lock.json").read_text("utf-8"))
    ud = {}
    for split in ("train", "test"):
        path = root / pinned["files"][split]["path"]
        if sha256(path) != pinned["files"][split]["sha256"]:
            raise ValueError("Pinned UD Kurmanji source changed")
        ud[split] = [
            finalize(r, "ud-kmr-kurmanji") for r in read_conllu(path, f"ud-kmr-{split}")
        ]
    base = root / lock["sources"]["ud-kmr-bezeyni"]["directory"]
    bezeyni = {
        s: [
            finalize(r, "ud-kmr-bezeyni")
            for r in read_conllu(base / f"kmr_bezeyni-ud-{s}.conllu", f"bezeyni-{s}")
        ]
        for s in SPLITS
    }
    splits, quarantine = isolate(
        {
            "train": bezeyni["train"],
            "dev": ud["train"] + bezeyni["dev"],
            "test": ud["test"] + bezeyni["test"],
        }
    )
    notes = {
        "dev_note": "UD official train (20 sentences) is dev here; the declared final refit may add it to train.",
        "ud_release": pinned["release"],
        "ud_test_sha256": pinned["files"]["test"]["sha256"],
    }
    return splits, quarantine, notes, ["ud-kmr-bezeyni"], list(UPOS)


def ud_donors(root: Path, lock: dict):
    """Other-language UD training data only; donor dev/test are never acquired."""
    train = []
    for source_id, name in (
        ("ud-fa-seraji", "fa_seraji"),
        ("ud-tr-boun", "tr_boun"),
    ):
        base = root / lock["sources"][source_id]["directory"]
        train += [
            finalize(r, source_id)
            for r in read_conllu(base / f"{name}-ud-train.conllu", name)
        ]
    return (
        {"train": train, "dev": [], "test": []},
        [],
        {},
        ["ud-fa-seraji", "ud-tr-boun"],
        list(UPOS),
    )


def sorani_ner_external(root: Path, lock: dict):
    """Human-labelled evaluation data for models trained on Adyan. Never trained on."""
    from kurdish_nlp.ner.build import read_jsonl
    from kurdish_nlp.ner.build import verify as verify_ner

    path = root / lock["sources"]["agackner"]["directory"] / "AgaCorpus.txt"
    records, audit = read_agackner(path)
    adyan = root / "data/ner/builds/sorani-ner-v2.0"
    verify_ner(adyan, root / "configs/ner/ner-v2.lock.json")
    trained = [r for s in ("train", "dev") for r in read_jsonl(adyan / f"{s}.jsonl")]
    test, overlapping = screen([finalize(r, "agackner") for r in records], trained)
    notes = {
        **audit,
        "distinct_token_sequences": len({tuple(r["tokens"]) for r in test}),
        "screened_against": "sorani-ner-v2.0 train and dev",
    }
    return (
        {"train": [], "dev": [], "test": test},
        [{**r, "removed_from": "test"} for r in overlapping],
        notes,
        ["agackner"],
        ["O"] + _bio(AGACKNER_TYPES),
    )


# Named one by one: a list derived from the registered tasks would change with
# the modules that happen to be imported.
EVALUATED = {
    "ckb": ("sorani-ner-v2.0", "sorani-pos-v1.0", "sorani-ner-external-v1.0"),
    "kmr": ("kurmanji-ner-v1.0", "kurmanji-pos-v2.1"),
}
ADDED = {"ckb": "sorani-ner-karim-v1.0", "kmr": "kurmanji-pos-glossed-v1.0"}


def held_out(root: Path, language: str, *, added: bool = False) -> list[dict]:
    """Development and test text of one language that new training text must avoid.

    ``added`` includes the evaluation parts that the data-centric study adds. The
    builders of those releases themselves cannot ask for it.
    """
    from kurdish_nlp.multitask.tasks import TASKS, records

    by_release = {t.release: name for name, t in TASKS.items()}
    rows = []
    for name in EVALUATED[language]:
        for split in ("dev", "test"):
            task = by_release.get(name)
            rows += records(root, task, split) if task else load(root, name, split)
    rows += [
        r for s in ("dev", "test") for r in records(root, "lid", s)
        if r["labels"] == language
    ]  # fmt: skip
    if added:
        rows += [r for s in ("dev", "test") for r in load(root, ADDED[language], s)]
    if language == "ckb":
        return rows
    from kurdish_nlp.distillation.gold import morad

    return rows + morad(root)[0]


def sorani_ner_karim(root: Path, lock: dict):
    """Split the original sentences; automatic copies can only enter training."""
    from kurdish_nlp.multitask.tasks import records as frozen

    source = lock["sources"]["karim2026"]
    rows, audit = read_karim(source_path(root, source, "karim2026.xlsx"))
    rows = [finalize(r, "karim2026") for r in rows]
    originals = [r for r in rows if "copy_of" not in r]
    merged, collapsed = collapse_exact(originals)
    clean, overlapping = screen(merged, held_out(root, "ckb"))
    quarantine = [{**r, "removed_from": "all"} for r in overlapping]
    # Text that earlier models were trained on, and sentences that the authors
    # labelled in two ways, cannot test anything. Their whole group goes to train.
    known = [r for t in ("ckb-ner", "ckb-pos") for r in frozen(root, t, "train")]
    known += [r for r in frozen(root, "lid", "train") if r["labels"] == "ckb"]
    barred = {r["id"] for r in screen(clean, known)[1]}
    barred |= {r["id"] for r in clean if None in r["labels"]}
    splits = assign_groups(clean)
    for split in ("dev", "test"):
        groups = {r["group"] for r in splits[split] if r["id"] in barred}
        splits["train"] += [r for r in splits[split] if r["group"] in groups]
        splits[split] = [r for r in splits[split] if r["group"] not in groups]
    splits, removed = isolate(splits)
    text = {tuple(r["tokens"]) for r in splits["train"]}
    parents = {r["id"] for r in originals if tuple(r["tokens"]) in text}
    copies, _ = collapse_exact([r for r in rows if r.get("copy_of") in parents])
    copies = [r for r in copies if tuple(r["tokens"]) not in text]
    copies, leaking = screen(copies, splits["dev"] + splits["test"])
    copies, also = screen(copies, held_out(root, "ckb"))
    splits["train"] = sorted(splits["train"], key=lambda r: r["id"]) + copies
    quarantine += removed
    quarantine += [{**r, "removed_from": "copies"} for r in leaking + also]
    notes = {
        **audit,
        **collapsed,
        "training_only_because_seen_or_labelled_twice": len(barred),
        "automatic_copies_in_train": len(copies),
        "copies": "Training records with copy_of are automatic copies.",
    }
    return splits, quarantine, notes, ["karim2026"], ["O"] + _bio(KARIM_TYPES)


def kurmanji_pos_glossed(root: Path, lock: dict):
    """UPOS derived from human glosses. One whole narrative is development data."""
    source = lock["sources"]["multicast-kmr"]
    rows, audit = read_multicast(source_path(root, source, "utterances.csv"))
    rows = [finalize(r, "multicast-kmr") for r in rows]
    clean, overlapping = screen(rows, held_out(root, "kmr"))
    dev = [r for r in clean if r["document"] == "muserz02"]
    train = [r for r in clean if r["document"] != "muserz02"]
    splits, quarantine = isolate({"train": train, "dev": dev, "test": []})
    quarantine += [{**r, "removed_from": "all"} for r in overlapping]
    audit["labels"] = "derived from glosses by corpora/multicast.py, not UPOS gold"
    return splits, quarantine, audit, ["multicast-kmr"], list(UPOS)


def ud_relatives(root: Path, lock: dict):
    """Training files of the closest relatives with manual UD annotation."""
    train = []
    for source_id, name in (
        ("ud-ckb-mukri", "ckb_mukri"),
        ("ud-zza-zsd", "zza_zsd"),
    ):
        path = source_path(root, lock["sources"][source_id], f"{name}-ud-train.conllu")
        train += [finalize(r, source_id) for r in read_conllu(path, name)]
    train, overlapping = screen(train, held_out(root, "kmr") + held_out(root, "ckb"))
    quarantine = [{**r, "removed_from": "train"} for r in overlapping]
    splits = {"train": train, "dev": [], "test": []}
    return splits, quarantine, {}, ["ud-ckb-mukri", "ud-zza-zsd"], list(UPOS)


def sorani_ud_darbest(root: Path, lock: dict):
    """LLM labels train; only the 500 human-verified sentences are test data."""
    source = lock["sources"]["darbest"]
    test = read_darbest(source_path(root, source, VERIFIED), "darbest-verified")
    train, dev = (
        read_darbest(source_path(root, source, name), f"darbest-{split}")
        for name, split in zip(SILVER, ("train", "dev"))
    )
    splits = {"train": train, "dev": dev, "test": test}
    splits = {s: [finalize(r, "darbest") for r in rows] for s, rows in splits.items()}
    protected = held_out(root, "ckb", added=True)
    quarantine = []
    for split in ("train", "dev"):
        splits[split], found = screen(splits[split], protected)
        quarantine += [{**r, "removed_from": split} for r in found]
    splits, removed = isolate(splits)
    notes = {
        "labels": "train and dev: LLM with expert correction; test: human-verified"
    }
    return splits, quarantine + removed, notes, ["darbest"], list(UPOS)


def _wikipedia(language: str, size: int, share: float):
    def builder(root: Path, lock: dict):
        """Text only. An article that touches held-out text is left out entirely."""
        source = lock["sources"][f"wikipedia-{language}"]
        (name,) = source["files"]
        pages = dict(articles(source_path(root, source, name), language, share))
        rows = [
            {k: r[k] for k in ("id", "tokens", "article")}
            for page in pages.values()
            for r in page
        ]
        _, touched = screen(rows, held_out(root, language, added=True))
        barred = {r["article"] for r in touched}
        kept, audit = sample([p for n, p in pages.items() if n not in barred], size)
        kept = [finalize(r, f"wikipedia-{language}") for r in kept]
        audit |= {"articles": len(pages), "articles_touching_held_out": len(barred)}
        splits = {"train": kept, "dev": [], "test": []}
        return splits, [], audit, [f"wikipedia-{language}"], []

    return builder


def _bio(types) -> list[str]:
    return [f"{prefix}-{kind}" for kind in types for prefix in "BI"]


BUILDERS = {
    "kurmanji-ner-v1.0": kurmanji_ner,
    "sorani-pos-v1.0": sorani_pos,
    "kurmanji-pos-v2.1": kurmanji_pos,
    "ud-donors-v1.0": ud_donors,
    "sorani-ner-external-v1.0": sorani_ner_external,
    "sorani-ner-karim-v1.0": sorani_ner_karim,
    "kurmanji-pos-glossed-v1.0": kurmanji_pos_glossed,
    "ud-relatives-v1.0": ud_relatives,
    "sorani-ud-darbest-v1.0": sorani_ud_darbest,
    "kurmanji-text-v1.0": _wikipedia("kmr", 8000, 0.5),
    "sorani-text-v1.0": _wikipedia("ckb", 8000, 0.5),
}


def release_dir(root: Path, name: str) -> Path:
    return root / "data/corpora/releases" / name


def available(root: Path) -> list[str]:
    """Releases with a tracked identity. A builder without one was never run."""
    path = root / "configs/corpora/releases.lock.json"
    pinned = json.loads(path.read_text("utf-8")) if path.is_file() else {}
    return [name for name in BUILDERS if name in pinned]


def build(root: Path, name: str, output: Path | None = None) -> dict:
    output = output or release_dir(root, name)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"{output} is immutable; publish a new version instead")
    lock = load_lock(root)
    splits, quarantine, notes, sources, labels = BUILDERS[name](root, lock)
    for source_id in sources:
        verify_source(root, source_id, lock)
    known = set(labels)
    for records in splits.values():
        for record in records:
            if any(x is not None and x not in known for x in record["labels"]):
                raise ValueError(f"{record['id']}: label outside the inventory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".build-", dir=output.parent) as temporary:
        stage = Path(temporary) / "release"
        stage.mkdir()
        for file, records in {**splits, "quarantine": quarantine}.items():
            (stage / f"{file}.jsonl").write_bytes(
                b"".join(
                    json.dumps(r, ensure_ascii=False, sort_keys=True).encode() + b"\n"
                    for r in records
                )
            )
        manifest = {
            "format": 1,
            "release": name,
            "labels": labels,
            "policy": POLICY,
            "notes": notes,
            "sources": {
                s: {k: v for k, v in lock["sources"][s].items() if k != "files"}
                | {
                    "files": {
                        n: f["sha256"] for n, f in lock["sources"][s]["files"].items()
                    }
                }
                for s in sources
            },
            "splits": {split: describe(records) for split, records in splits.items()},
            "quarantined": dict(Counter(r["removed_from"] for r in quarantine)),
            "files": {p.name: sha256(p) for p in sorted(stage.iterdir())},
        }
        manifest["content_sha256"] = hashlib.sha256(encoded(manifest)).hexdigest()
        (stage / "manifest.json").write_bytes(encoded(manifest))
        os.rename(stage, output)
    return manifest


def verify(root: Path, name: str, directory: Path | None = None) -> dict:
    directory = directory or release_dir(root, name)
    manifest = json.loads((directory / "manifest.json").read_text("utf-8"))
    body = {k: v for k, v in manifest.items() if k != "content_sha256"}
    if hashlib.sha256(encoded(body)).hexdigest() != manifest["content_sha256"]:
        raise ValueError(f"{name}: manifest identity mismatch")
    present = {p.name for p in directory.iterdir()} - {"manifest.json"}
    if present != set(manifest["files"]) or any(
        sha256(directory / file) != digest for file, digest in manifest["files"].items()
    ):
        raise ValueError(f"{name}: release files changed")
    pinned = root / "configs/corpora/releases.lock.json"
    if pinned.is_file():
        expected = json.loads(pinned.read_text("utf-8")).get(name)
        if expected and expected != manifest["content_sha256"]:
            raise ValueError(f"{name}: differs from the tracked release lock")
    return manifest


def load(root: Path, name: str, split: str) -> list[dict]:
    if split not in SPLITS:
        raise ValueError("Unknown split")
    verify(root, name)
    lines = (release_dir(root, name) / f"{split}.jsonl").read_text("utf-8").split("\n")
    return [json.loads(line) for line in lines if line]
