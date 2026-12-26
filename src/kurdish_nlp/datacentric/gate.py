"""One-way gate to held-out data for the data-centric study.

    python -m kurdish_nlp.datacentric lock | test | references

``lock`` records the weight hash of every finished run. ``test`` refuses a run
that is not in the committed lock and never replaces a result. ``references``
gives earlier models their first and only look at the new Karim test part.
"""

from __future__ import annotations

import json
from pathlib import Path

from kurdish_nlp.corpora.releases import encoded, load
from kurdish_nlp.distillation import gold
from kurdish_nlp.multitask import external
from kurdish_nlp.ner.dataset import sha256

from . import experiment, selection
from .tasks import TASKS, respell, rows

LOCK = Path("configs/datacentric/selection-v1.lock.json")
PROTOCOL = Path("docs/research/data-centric-protocol.md")
CONFIGS = tuple(
    Path(f"configs/datacentric/{name}-v1.json")
    for name in ("specialists", "darbest", "text", "unified")
)
TEXT = Path("configs/datacentric/text-v1.json")
# Scored on development data only; never locked, never selected.
ABLATIONS = Path("configs/datacentric/ablations-v1.json")
CONTROLS = Path("configs/datacentric/controls-v1.json")
REFERENCE = Path("artifacts/datacentric/reference")
# Earlier Sorani NER systems, as study/arm. All were trained on Adyan's labels.
EARLIER = (
    "multitask/single-ckb-ner",
    "multitask/joint",
    "distillation/kd-noise-aware",
    "distillation/kd-noise-aware-cross-task",
)
RELEASED = "released-v2"
KARIM = "ckb-ner-v3"
SPELLINGS = ("normalized", "published")


def lock(root: Path) -> dict:
    """Freeze every trained run. Written once, before any test access."""
    if (root / LOCK).exists():
        raise FileExistsError("The selection lock already exists")
    chosen = {name: selection.group(root, name) for name in selection.GROUPS}
    for name, value in chosen.items():
        if value["selected"] is None or value["not_yet_trained"]:
            raise ValueError(f"{name}: registered runs are missing")
    entries = {}
    for path in CONFIGS:
        config = experiment.load_config(root, path)
        for arm in config["arms"]:
            for seed in config["seeds"]:
                directory = experiment.run_directory(root, arm, seed)
                if not (directory / "run.json").is_file():
                    continue  # Stopped after one seed, by the registered rule.
                run = json.loads((directory / "run.json").read_text("utf-8"))
                if run["identity"]["config"] != experiment.resolve(config, arm, seed):
                    raise ValueError(f"{directory.name} differs from its configuration")
                if sha256(directory / "model.safetensors") != run["model_sha256"]:
                    raise ValueError(f"{directory.name}: weights changed")
                entries[directory.name] = {
                    "arm": arm,
                    "seed": seed,
                    "model_sha256": run["model_sha256"],
                    "development": {
                        t: round(r["headline"], 6)
                        for t, r in run["development"].items()
                    },
                }
    value = {
        "format": 1,
        "configs_sha256": {p.name: sha256(root / p) for p in CONFIGS},
        "protocol_sha256": sha256(root / PROTOCOL),
        "selected": {name: value["selected"] for name, value in chosen.items()},
        "runs": entries,
        "test_evaluated_before_lock": False,
    }
    (root / LOCK).write_bytes(encoded(value))
    return value


def held_out(root: Path, name: str) -> tuple[list[dict], str]:
    """(records as a new model reads them, task whose head labels them)."""
    if name == "agackner":
        return respell(load(root, external.RELEASE, "test")), KARIM
    if name == "morad2024":
        return gold.morad(root)[0], "kmr-pos"
    return rows(root, name, "test"), name


def sets_for(evaluated: list[str]) -> list[str]:
    """The glossed narratives have no test part; two tasks have a second set."""
    names = [t for t in evaluated if t != "kmr-pos-glossed"]
    names += ["agackner"] * (KARIM in names) + ["morad2024"] * ("kmr-pos" in names)
    return names


def test(root: Path, arm: str, seed: int, *, device="auto") -> dict:
    """One evaluation per locked run on every held-out set of its tasks."""
    entry = json.loads((root / LOCK).read_text("utf-8"))["runs"].get(f"{arm}-s{seed}")
    if entry is None:
        raise ValueError("This run is not in the selection lock; test access refused")
    directory = experiment.run_directory(root, arm, seed)
    if (directory / "test.json").exists():
        raise FileExistsError("The test result of this run already exists")
    run = json.loads((directory / "run.json").read_text("utf-8"))
    if run["model_sha256"] != entry["model_sha256"]:
        raise ValueError("Weights differ from the selection lock")
    model, config, target = experiment.restore(root, directory, device)
    tokenizer, files = experiment.tokenizer_for(root), {}
    for name in sets_for(config["evaluate"]):
        data, task = held_out(root, name)
        found = experiment.label(model, tokenizer, data, task, config, target)
        path = directory / f"predictions-test-{name}.jsonl"
        experiment.write(path, data, found)
        files[name] = {"records": len(data), "sha256": sha256(path)}
    result = {"model_sha256": entry["model_sha256"], "predictions": files}
    (directory / "test.json").write_bytes(encoded(result))
    return result


def references(root: Path, *, device="auto") -> list[str]:
    """Predictions of earlier systems on the new Karim test part, each once."""
    if not (root / LOCK).is_file():
        raise ValueError("The selection lock is missing; test access refused")
    data = {
        "normalized": rows(root, KARIM, "test"),
        "published": load(root, TASKS[KARIM].release, "test"),
    }
    names = [f"{arm}-s{s}" for arm in EARLIER for s in selection.SEEDS] + [RELEASED]
    done = []
    for name in names:
        output = root / REFERENCE / name.rpartition("/")[2]
        if (output / "run.json").is_file():
            continue
        if name == RELEASED:
            tagger = external.released_v2(root, "cpu")
            found = {k: [{"labels": x} for x in tagger(v)] for k, v in data.items()}
            source = {"system": name}
        else:
            directory = experiment.find_run(root, name)
            model, config, target = experiment.restore(root, directory, device)
            tokenizer = experiment.tokenizer_for(root)
            found = {
                k: experiment.label(model, tokenizer, v, "ckb-ner", config, target)
                for k, v in data.items()
            }
            run = json.loads((directory / "run.json").read_text("utf-8"))
            source = {"system": name, "model_sha256": run["model_sha256"]}
            del model
        output.mkdir(parents=True, exist_ok=True)
        for spelling, predictions in found.items():
            path = output / f"predictions-test-karim-{spelling}.jsonl"
            experiment.write(path, data[spelling], predictions)
        (output / "run.json").write_bytes(encoded(source))
        done.append(name)
    return done
