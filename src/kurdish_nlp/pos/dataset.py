"""Audits and immutable, deterministic POS snapshots; held-out test is audit-only."""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import random
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path

from kurdish_nlp.ner.dataset import sha256

from .conllu import UPOS, parse, statistics, words


def encoded(value) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode()


def write_json(path: Path, value) -> None:
    path.write_bytes(encoded(value))


def tree_hashes(root: Path) -> dict[str, str]:
    paths = sorted(root.rglob("*"))
    if root.is_symlink() or any(p.is_symlink() for p in paths):
        raise ValueError("Dataset snapshots must not contain symlinks")
    return {p.relative_to(root).as_posix(): sha256(p) for p in paths if p.is_file()}


def _inside(root: Path, name: str) -> Path:
    path = root / name
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Source path escapes the project root")
    return path


def load_sources(
    root: Path, lock: dict
) -> tuple[dict[str, list[dict]], dict, dict[str, bytes]]:
    """Authenticate original source files against both their lock and cached release."""
    archive = _inside(root, lock["archive"]["path"])
    if sha256(archive) != lock["archive"]["sha256"]:
        raise ValueError("Cached UD release archive SHA-256 mismatch")
    records, issues, payloads = {}, {}, {}
    with tarfile.open(archive) as stream:
        for split, spec in lock["files"].items():
            if split not in {"train", "dev", "test"}:
                raise ValueError("Unknown official partition")
            path = _inside(root, spec["path"])
            if sha256(path) != spec["sha256"]:
                raise ValueError(f"Official {split} source SHA-256 mismatch")
            payload = path.read_bytes()
            member = stream.getmember(lock["archive"]["prefix"] + "/" + path.name)
            if not member.isfile() or stream.extractfile(member).read() != payload:
                raise ValueError("Raw CoNLL-U differs from the pinned UD archive")
            records[split], issues[split] = parse(payload.decode("utf-8"))
            payloads[f"sources/official-{split}.conllu"] = payload
        for name, expected in lock["archive_metadata"].items():
            if Path(name).name != name:
                raise ValueError("Invalid archive metadata filename")
            member = stream.getmember(lock["archive"]["prefix"] + "/" + name)
            if not member.isfile():
                raise ValueError("UD license/readme must be regular files")
            payload = stream.extractfile(member).read()
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError("Pinned UD license/readme identity changed")
            payloads[f"sources/{name}"] = payload
    records.setdefault("dev", [])
    issues.setdefault("dev", [])
    return records, issues, payloads


def duplicate_audit(partitions: dict[str, list[dict]]) -> dict:
    within, cross = [], []
    for kind in ("word_sha256", "normalized_sha256", "text_sha256"):
        index = defaultdict(list)
        for split, records in partitions.items():
            for record in records:
                if record[kind] is not None:
                    index[record[kind]].append(
                        {"split": split, "sent_id": record["sent_id"]}
                    )
        for value, occurrences in sorted(index.items()):
            if len(occurrences) > 1:
                entry = {"key": kind, "sha256": value, "occurrences": occurrences}
                (
                    cross if len({r["split"] for r in occurrences}) > 1 else within
                ).append(entry)
    near = []
    # Audit only. These test comparisons never determine a split or hyperparameter.
    train = partitions.get("train", [])
    test = partitions.get("test", [])
    for left in train:
        a = [r[1].casefold() for r in words(left)]
        for right in test:
            b = [r[1].casefold() for r in words(right)]
            if (
                min(len(a), len(b)) < 5
                or min(len(a), len(b)) / max(len(a), len(b)) < 0.9
            ):
                continue
            ratio = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
            if ratio >= 0.9:
                near.append(
                    {
                        "train": left["sent_id"],
                        "test": right["sent_id"],
                        "token_sequence_similarity": ratio,
                    }
                )
    split_groups = {s: {r["group"] for r in rs} for s, rs in partitions.items()}
    shared = sorted(split_groups.get("train", set()) & split_groups.get("test", set()))
    return {
        "within_partition": within,
        "cross_partition": cross,
        "near_train_test": near,
        "shared_train_test_group_proxies": shared,
        "group_note": "A shared source-stream proxy indicates unresolved document overlap, not proof of exact sentence leakage.",
    }


def historical_audit(root: Path, official_test: list[dict]) -> dict:
    notebook = root / "kurdish-pos-output (1)/PoS.ipynb"
    result = {"claim_reproduced": False, "model_inference_performed": False}
    if not notebook.is_file():
        return {**result, "reason": "Historical notebook unavailable"}
    content = json.loads(notebook.read_text())
    cells = ["".join(c.get("source", [])) for c in content["cells"]]
    split_cell = next(
        (
            i
            for i, s in enumerate(cells)
            if 'all_sents = load_conllu("kmr_kurmanji-ud-test.conllu")' in s
        ),
        None,
    )
    eval_cell = next(
        (
            i
            for i, s in enumerate(cells)
            if "spacy evaluate pos_output/model-last pos_dev.spacy" in s
        ),
        None,
    )
    result.update(
        notebook_sha256=sha256(notebook),
        split_cell_zero_based=split_cell,
        evaluation_cell_zero_based=eval_cell,
    )
    if split_cell is not None:
        order = list(official_test)
        random.Random(42).shuffle(order)
        first, second = int(len(order) * 0.8), int(len(order) * 0.9)
        parts = {
            "train": order[:first],
            "dev": order[first:second],
            "test": order[second:],
        }
        result["historical_recipe_only"] = {
            split: {
                "sentences": len(rows),
                "syntactic_words": sum(len(words(r)) for r in rows),
                "sent_id_order_sha256": hashlib.sha256(
                    encoded([r["sent_id"] for r in rows])
                ).hexdigest(),
            }
            for split, rows in parts.items()
        }
        result["official_test_reused_for_training"] = True
        result["historical_shared_train_dev_streams"] = sorted(
            {r["group"] for r in parts["train"]} & {r["group"] for r in parts["dev"]}
        )
    if eval_cell is not None:
        outputs = content["cells"][eval_cell].get("outputs", [])
        result["recorded_93_55_percent"] = any(
            "POS      93.55" in "".join(o.get("text", [])) for o in outputs
        )
        result["metric"] = (
            "spaCy CLI POS: 100 * pos_acc, token UPOS accuracy; this was development evaluation, not official held-out test"
        )
    result["models"] = {}
    for role in ("model-best", "model-last"):
        path = root / "kurdish-pos-output (1)" / role
        if (path / "meta.json").is_file():
            meta = json.loads((path / "meta.json").read_text())
            result["models"][role] = {
                "meta_sha256": sha256(path / "meta.json"),
                "config_sha256": sha256(path / "config.cfg"),
                "pos_acc_in_metadata": meta.get("performance", {}).get("pos_acc"),
                "spacy_version": meta.get("spacy_version"),
                "transformer_weights_present": (path / "transformer/model").is_file(),
            }
    result["reason"] = (
        "Missing transformer weights and original DocBins; recorded CLI score differs from available model metadata. Historical split recipe is reconstructible, score is not independently reproducible."
    )
    return result


def audit(
    root: Path, lock: dict
) -> tuple[dict, dict[str, list[dict]], dict[str, bytes]]:
    partitions, issues, payloads = load_sources(root, lock)
    ids = defaultdict(list)
    for split, records in partitions.items():
        for record in records:
            ids[record["sent_id"]].append(split)
    report = {
        "dataset_id": lock["dataset_id"],
        "release": lock["release"],
        "license": lock["license"],
        "source_identity_verified": True,
        "partitions": {s: statistics(rs) for s, rs in sorted(partitions.items())},
        "validation": issues,
        "repeated_sentence_ids": {k: v for k, v in sorted(ids.items()) if len(v) > 1},
        "duplicates": duplicate_audit(partitions),
        "history": historical_audit(root, partitions["test"]),
        "test_predictions_made": False,
        "scope": "Structural/annotation audit only; no official UD language-specific validator certification or model evaluation.",
        "inventory": {
            "unique_labeled_kurmanji_corpora": 1,
            "raw_files": lock["files"],
            "archive": lock["archive"],
            "archive_view": "Byte-identical duplicate release view; not additional training data",
            "derived_language_id_view": "data/langid/benchmarks/ud/v2.18/ud_kurdish.jsonl contains 754 kmr text records and no POS annotations; not an additional labeled corpus",
            "legacy_docbins": "pos_train.spacy, pos_dev.spacy and pos_test.spacy from the historical notebook are absent locally",
            "excluded": "tests/fixtures/langid/ud/synthetic.conllu is synthetic; Sorani NER and Garrusi sdh data are not labeled Kurmanji POS training sources",
        },
    }
    return report, partitions, payloads


def split_training(pool: list[dict], policy: dict) -> tuple[list[dict], list[dict]]:
    if not 0 < policy["dev_fraction"] < 1:
        raise ValueError("Development fraction must be strictly between zero and one")
    groups = sorted(
        {r["group"] for r in pool},
        key=lambda g: hashlib.sha256(f"{policy['seed']}:{g}".encode()).hexdigest(),
    )
    if len(groups) < 2:
        return list(pool), []
    count = max(1, min(len(groups) - 1, round(len(groups) * policy["dev_fraction"])))
    dev_groups = set(groups[:count])
    return [r for r in pool if r["group"] not in dev_groups], [
        r for r in pool if r["group"] in dev_groups
    ]


def readiness(train: list[dict], dev: list[dict], policy: dict) -> dict:
    observed = {
        "train_sentences": len(train),
        "train_words": sum(len(words(r)) for r in train),
        "train_groups": len({r["group"] for r in train}),
        "dev_sentences": len(dev),
    }
    reasons = [
        f"{name[4:]}={observed[name[4:]]} is below the predeclared floor {minimum}"
        for name, minimum in policy["readiness"].items()
        if observed[name[4:]] < minimum
    ]
    return {
        "decision": "NO-GO" if reasons else "REVIEW_REQUIRED",
        "observed": observed,
        "reasons": reasons,
        "note": "Passing engineering floors is not automatic training authorization or a sufficiency guarantee.",
    }


def prepare(root: Path, lock: dict, policy: dict, output: Path) -> dict:
    if output.exists() or output.is_symlink():
        raise FileExistsError(
            "Dataset snapshots are immutable; use a new version/directory"
        )
    for spec in lock["files"].values():
        if _inside(root, spec["path"]).resolve().is_relative_to(output.resolve()):
            raise ValueError("Snapshot output overlaps source files")
    report, official, payloads = audit(root, lock)
    if report["repeated_sentence_ids"] or report["duplicates"]["cross_partition"]:
        raise ValueError(
            "Repeated sentence identities or cross-split duplicates require a new reviewed source release"
        )
    if any(i["errors"] for issues in report["validation"].values() for i in issues):
        raise ValueError(
            "Invalid CoNLL-U records; inspect the audit and repair only a new source version"
        )
    if official["dev"]:
        train, dev = official["train"], official["dev"]
    else:
        train, dev = split_training(official["train"], policy)
    if {r["group"] for r in train} & {r["group"] for r in dev}:
        raise ValueError("Training and development groups overlap")
    for left, right in (
        (train, dev),
        (train, official["test"]),
        (dev, official["test"]),
    ):
        for key in ("normalized_sha256", "text_sha256"):
            if {r[key] for r in left if r[key]} & {r[key] for r in right if r[key]}:
                raise ValueError("Cross-partition duplicate content")
    assigned = {"train": train, "dev": dev, "test": official["test"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".pos-prepare-", dir=output.parent
    ) as temporary:
        stage = Path(temporary) / "snapshot"
        stage.mkdir()
        for name, payload in payloads.items():
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        for split, records in assigned.items():
            (stage / f"{split}.jsonl").write_bytes(
                b"".join(
                    json.dumps(r, ensure_ascii=False, sort_keys=True).encode() + b"\n"
                    for r in records
                )
            )
        write_json(stage / "audit.json", report)
        manifest = {
            "format": 1,
            "dataset_id": lock["dataset_id"],
            "source_lock": lock,
            "policy": policy,
            "labels": list(UPOS),
            "files": tree_hashes(stage),
            "splits": {s: statistics(rs) for s, rs in assigned.items()},
            "readiness": readiness(train, dev, policy),
            "code": {
                name: sha256(Path(__file__).with_name(name))
                for name in ("conllu.py", "dataset.py")
            },
            "test_predictions_made": False,
        }
        manifest["content_sha256"] = hashlib.sha256(encoded(manifest)).hexdigest()
        write_json(stage / "manifest.json", manifest)
        if output.exists():
            raise FileExistsError("Snapshot destination appeared during preparation")
        os.rename(stage, output)
    return manifest


def verify(snapshot: Path) -> dict:
    manifest = json.loads((snapshot / "manifest.json").read_text())
    payload = {k: v for k, v in manifest.items() if k != "content_sha256"}
    if (
        manifest["format"] != 1
        or hashlib.sha256(encoded(payload)).hexdigest() != manifest["content_sha256"]
    ):
        raise ValueError("Snapshot manifest identity mismatch")
    actual = tree_hashes(snapshot)
    actual.pop("manifest.json")
    if actual != manifest["files"]:
        raise ValueError("Immutable dataset snapshot files changed")
    for name, expected in manifest["code"].items():
        if (
            name not in {"conllu.py", "dataset.py"}
            or sha256(Path(__file__).with_name(name)) != expected
        ):
            raise ValueError("Preparation code changed; prepare a new snapshot")
    return manifest


def load_partition(snapshot: Path, split: str) -> list[dict]:
    if split not in {"train", "dev"}:
        raise ValueError(
            "Held-out test is audit-only in this phase; no evaluation/training access"
        )
    verify(snapshot)
    return [
        json.loads(line)
        for line in (snapshot / f"{split}.jsonl").read_text().splitlines()
    ]
