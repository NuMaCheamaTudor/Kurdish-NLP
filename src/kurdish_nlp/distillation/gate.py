"""One-way gate to held-out data for distilled students.

``lock`` records the weight hash of every finished student. ``test`` refuses a run
that is not in the committed lock and never replaces a result. Finished runs of
the completed study may be evaluated on the independent Kurmanji set only.
"""

from __future__ import annotations

import json
from pathlib import Path

from kurdish_nlp.corpora.releases import encoded, load
from kurdish_nlp.multitask import experiment as study
from kurdish_nlp.multitask import external
from kurdish_nlp.multitask.evaluation import predict, report
from kurdish_nlp.multitask.inference import package
from kurdish_nlp.ner.dataset import sha256

from . import experiment, gold
from .soft_labels import blind

LOCK = Path("configs/distillation/selection-v1.lock.json")
PROTOCOL = Path("docs/research/distillation-protocol.md")
# Ablations are scored on development data and AgaCKNER only. The combined arm was one
# of them until the protocol amendment that gave it three seeds; the later entry counts.
ABLATIONS = Path("configs/distillation/ablations-v1.json")
CONFIGS = (
    Path("configs/distillation/experiments-v1.json"),
    ABLATIONS,
    Path("configs/distillation/combined-v1.json"),
)
REFERENCE = Path("artifacts/distillation/reference")
# Runs of the completed study that the registered comparisons need.
REFERENCES = ("joint", "pos-donors-kmr")


def lock(root: Path) -> dict:
    """Freeze every registered student. Written once, before any test access."""
    if (root / LOCK).exists():
        raise FileExistsError("The selection lock already exists")
    entries = {}
    for path in CONFIGS:
        config = experiment.load_config(root, path)
        for seed in config["seeds"]:
            for arm in config["arms"]:
                directory = experiment.run_directory(root, arm, seed)
                run = json.loads((directory / "run.json").read_text("utf-8"))
                if run["identity"]["config"] != experiment.resolve(
                    root, config, arm, seed
                ):
                    raise ValueError(f"{directory.name} differs from its configuration")
                if sha256(directory / "model.safetensors") != run["model_sha256"]:
                    raise ValueError(
                        f"{directory.name}: weights changed since training"
                    )
                entries[directory.name] = {
                    "arm": arm,
                    "seed": seed,
                    "registered": path != ABLATIONS,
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
        "teachers_lock_sha256": sha256(root / experiment.TEACHERS),
        "runs": entries,
        "test_evaluated_before_lock": False,
    }
    (root / LOCK).write_bytes(encoded(value))
    return value


def label(model, tokenizer, rows, task, config, device) -> list[dict]:
    """Predictions without passing the human labels along."""
    return predict(
        model, tokenizer, blind(rows), task,
        device=device, max_subwords=config["max_subwords"],
    )  # fmt: skip


def write(path: Path, rows, predictions) -> None:
    with path.open("w") as stream:
        for row, prediction in zip(rows, predictions, strict=True):
            stream.write(json.dumps({"id": row["id"], **prediction}) + "\n")


def independent(root, model, tokenizer, config, device, directory) -> dict:
    """The Kurmanji gold set that no model of the completed study was scored on."""
    rows, _ = gold.morad(root)
    predictions = label(model, tokenizer, rows, "kmr-pos", config, device)
    write(directory / "predictions-test-morad2024.jsonl", rows, predictions)
    return report("kmr-pos", rows, predictions)


def test(root: Path, arm: str, seed: int, *, device="auto") -> dict:
    """One evaluation per locked run on every held-out set the protocol allows it."""
    entry = json.loads((root / LOCK).read_text("utf-8"))["runs"].get(f"{arm}-s{seed}")
    if entry is None:
        raise ValueError("This run is not in the selection lock; test access refused")
    directory = experiment.run_directory(root, arm, seed)
    if (directory / "test.json").exists():
        raise FileExistsError("The test result of this run already exists")
    model, config, target, _ = study.restore(root, directory, device)
    run = json.loads((directory / "run.json").read_text("utf-8"))
    if run["model_sha256"] != entry["model_sha256"]:
        raise ValueError("Weights differ from the selection lock")
    tokenizer = study.tokenizer_for(root)
    result = {}
    if entry["registered"]:
        result = study.evaluate(
            root, model, tokenizer, config, "test", target, directory
        )
        result["morad2024"] = independent(
            root, model, tokenizer, config, target, directory
        )
    rows = load(root, external.RELEASE, "test")
    predictions = label(model, tokenizer, rows, "ckb-ner", config, target)
    write(directory / "predictions-test-agackner.jsonl", rows, predictions)
    result["agackner"] = external.score(rows, [p["labels"] for p in predictions])
    (directory / "test.json").write_bytes(encoded(result))
    return result


def export(root: Path, arm: str, seed: int, destination: Path) -> dict:
    """Package one locked and tested student for the Studio."""
    source = experiment.run_directory(root, arm, seed)
    entry = json.loads((root / LOCK).read_text("utf-8"))["runs"].get(source.name)
    if entry is None or not entry["registered"]:
        raise ValueError("Only a registered, locked student can be exported")
    return package(root, source, arm, seed, entry["model_sha256"], destination)


def references(root: Path, *, device="auto") -> dict:
    """Held-out scores of finished models that the comparisons need, each once.

    The joint model and the Kurmanji POS specialists label the independent set.
    Teachers without a test result label the test set of their own task, and the
    Sorani NER teacher also AgaCKNER, because D2 asks who repeats its errors.
    """
    if not (root / LOCK).is_file():
        raise ValueError("The selection lock is missing; test access refused")
    result, tokenizer = {}, study.tokenizer_for(root)

    def save(name: str, part: str, value: dict) -> None:
        path = root / REFERENCE / name / f"{part}.json"
        path.write_bytes(encoded(value))
        result[f"{name}/{part}"] = value["headline"]

    for arm in REFERENCES:
        for seed in study.load_config(root, experiment.STUDY)["seeds"]:
            output = root / REFERENCE / f"{arm}-s{seed}"
            if (output / "morad2024.json").is_file():
                continue
            model, config, target, _ = study.load_run(root, arm, seed, device)
            output.mkdir(parents=True, exist_ok=True)
            save(
                output.name,
                "morad2024",
                independent(root, model, tokenizer, config, target, output),
            )
            del model
    frozen = json.loads((root / experiment.TEACHERS).read_text("utf-8"))["teachers"]
    for task, entry in frozen.items():
        source, output = (
            root / study.RUNS / entry["run"],
            root / REFERENCE / entry["run"],
        )
        if (source / "test.json").is_file() or (output / "test.json").is_file():
            continue
        if sha256(source / "model.safetensors") != entry["model_sha256"]:
            raise ValueError(f"{task}: the teacher differs from its lock")
        model, config, target, _ = study.restore(root, source, device)
        output.mkdir(parents=True, exist_ok=True)
        if task == "ckb-ner":
            rows = load(root, external.RELEASE, "test")
            predictions = label(model, tokenizer, rows, task, config, target)
            write(output / "predictions-test-agackner.jsonl", rows, predictions)
            save(
                output.name,
                "agackner",
                external.score(rows, [p["labels"] for p in predictions]),
            )
        value = study.evaluate(root, model, tokenizer, config, "test", target, output)
        (output / "test.json").write_bytes(encoded(value))
        result[f"{output.name}/{task}"] = value[task]["headline"]
        del model
    return result
