"""Configured runs of the data-centric study and their development scores.

    python -m kurdish_nlp.datacentric run [arms] --config configs/datacentric/...

Encoder, batching, losses and training loop are those of the earlier studies. The
word embeddings are frozen, so a run stores only the parameters it trained.
"""

from __future__ import annotations

import gc
import json
import shutil
from pathlib import Path

from kurdish_nlp.corpora.releases import encoded
from kurdish_nlp.distillation import experiment as distilled
from kurdish_nlp.multitask import experiment as study
from kurdish_nlp.ner.dataset import sha256

from . import teachers
from .tasks import TASKS, rows

RUNS = Path("artifacts/datacentric/runs")
FROZEN = "encoder.embeddings.word_embeddings.weight"
CODE = ("experiment.py", "tasks.py", "teachers.py")
FOLDERS = {
    "datacentric": RUNS,
    "distillation": distilled.RUNS,
    "multitask": study.RUNS,
}
KNOWN = {"train", "evaluate", "settings", "soft", "cross"}
tokenizer_for = study.tokenizer_for


def load_config(root: Path, path: Path) -> dict:
    config = json.loads((root / path).read_text("utf-8"))
    for name, arm in config["arms"].items():
        if unknown := set(arm) - KNOWN:
            raise ValueError(f"Arm {name} has unknown settings: {sorted(unknown)}")
        if unknown := {*arm["train"], *arm["evaluate"]} - set(TASKS):
            raise ValueError(f"Arm {name} names unknown tasks: {sorted(unknown)}")
        for kind in ("soft", "cross"):
            for task, spec in arm.get(kind, {}).items():
                if (
                    task not in arm["train"]
                    or spec["teacher"] not in config["teachers"]
                ):
                    raise ValueError(
                        f"Arm {name}: {kind} target of {task} is undefined"
                    )
    return config


def resolve(config: dict, arm: str, seed: int) -> dict:
    spec = config["arms"][arm]
    used = {t["teacher"] for k in ("soft", "cross") for t in spec.get(k, {}).values()}
    return {
        **config["defaults"],
        **spec.get("settings", {}),
        "arm": arm,
        "seed": seed,
        "encoder": "base",
        "train": spec["train"],
        "evaluate": spec["evaluate"],
        "soft": spec.get("soft", {}),
        "cross": spec.get("cross", {}),
        "teachers": {name: config["teachers"][name] for name in sorted(used)},
    }


def run_directory(root: Path, arm: str, seed: int) -> Path:
    return root / RUNS / f"{arm}-s{seed}"


def find_run(root: Path, name: str) -> Path:
    """``study/run`` of any of the three studies."""
    folder, _, run = name.partition("/")
    return root / FOLDERS[folder] / run


def restore(root: Path, directory: Path, device: str = "auto"):
    """(model, config, device) after checking the weights against run.json."""
    from safetensors.torch import load_file

    from kurdish_nlp.multitask.training import pick_device

    if directory.parent != root / RUNS:
        model, config, target, _ = study.restore(root, directory, device)
        return model, config, target
    result = json.loads((directory / "run.json").read_text("utf-8"))
    if sha256(directory / "model.safetensors") != result["model_sha256"]:
        raise ValueError(f"{directory.name}: weights changed since training")
    config, target = result["identity"]["config"], pick_device(device)
    model = study.build_model(root, config)
    missing, unexpected = model.load_state_dict(
        load_file(directory / "model.safetensors"), strict=False
    )
    if missing != [FROZEN] or unexpected:
        raise ValueError(f"{directory.name}: weights do not fit the model")
    return model.to(target).eval(), config, target


def code_identity() -> dict:
    here = Path(__file__).parent
    own = {f"datacentric/{name}": sha256(here / name) for name in CODE}
    own["orthography.py"] = sha256(here.parent / "corpora/orthography.py")
    return distilled.code_identity() | own


def training_rows(root: Path, config: dict) -> dict[str, list[dict]]:
    return {
        task: rows(root, task, "train", **options)
        for task, options in config["train"].items()
    }


def run(root: Path, config_path: Path, arm: str, seed: int, *, device="auto") -> dict:
    from safetensors.torch import save_file

    from kurdish_nlp.distillation.training import attach, train
    from kurdish_nlp.multitask.encoding import encode
    from kurdish_nlp.multitask.training import pick_device

    config = resolve(load_config(root, config_path), arm, seed)
    directory = run_directory(root, arm, seed)
    if (directory / "run.json").is_file():
        raise FileExistsError(f"{directory.name} is already complete")
    directory.mkdir(parents=True, exist_ok=True)
    target = pick_device(device)
    pools = training_rows(root, config)
    members = {r for t in config["teachers"].values() for r in t["runs"]}
    identity = {
        "config": config,
        "code": code_identity(),
        "records": {t: len(r) for t, r in pools.items()},
        "teachers": {
            name: json.loads((find_run(root, name) / "run.json").read_text("utf-8"))[
                "model_sha256"
            ]
            for name in sorted(members)
        },
        "device": target.type,
    }
    tokenizer = tokenizer_for(root)
    datasets = {}
    for task, pool in pools.items():
        datasets[task] = encode(tokenizer, pool, task, config["max_subwords"])
        if task in config["soft"] or task in config["cross"]:
            extra = teachers.targets(root, task, pool, config, device=device)
            attach(datasets[task], extra)
    settings = {
        "temperature": config["temperature"],
        "robust": {},
        "cross": {
            task: config["teachers"][spec["teacher"]]["task"]
            for task, spec in config["cross"].items()
        },
    }
    model = study.build_model(root, config)
    summary = train(
        model, tokenizer, datasets, config, settings, directory,
        device=target, identity=identity,
    )  # fmt: skip
    weights = directory / "model.safetensors"
    save_file(
        {
            k: v.detach().cpu().contiguous()
            for k, v in model.state_dict().items()
            if k != FROZEN
        },
        weights,
    )
    result = {
        "identity": identity,
        "training": summary,
        "model_sha256": sha256(weights),
        "model_bytes": weights.stat().st_size,
        "development": evaluate(
            root, model, tokenizer, config, "dev", target, directory
        ),
    }
    (directory / "run.json").write_bytes(encoded(result))
    shutil.rmtree(directory / "state", ignore_errors=True)  # Now redundant.
    del model
    gc.collect()
    return result


def parts_of(task: str, data: list[dict]) -> dict[str, list[int]]:
    """Two very different Kurmanji varieties; never hide one behind the other."""
    if task != "kmr-pos":
        return {}
    return {
        f"{task}@{name}": [i for i, r in enumerate(data) if r["id"].startswith(prefix)]
        for prefix, name in (("ud-kmr-", "ud"), ("bezeyni-", "bezeyni"))
    }


def write(path: Path, data: list[dict], predictions: list[dict]) -> None:
    with path.open("w") as stream:
        for row, prediction in zip(data, predictions, strict=True):
            stream.write(json.dumps({"id": row["id"], **prediction}) + "\n")


def label(model, tokenizer, data, task, config, device) -> list[dict]:
    """Predictions. Human labels are not passed to the model code."""
    from kurdish_nlp.distillation.soft_labels import blind
    from kurdish_nlp.multitask.evaluation import predict

    shown = data if TASKS[task].kind == "lid" else blind(data)
    return predict(
        model, tokenizer, shown, task,
        device=device, max_subwords=config["max_subwords"],
    )  # fmt: skip


def evaluate(root, model, tokenizer, config, split, device, directory) -> dict:
    from kurdish_nlp.multitask.evaluation import report

    results = {}
    for task in config["evaluate"]:
        data = rows(root, task, split)
        if not data:
            continue  # The glossed narratives have no test part.
        predictions = label(model, tokenizer, data, task, config, device)
        results[task] = report(task, data, predictions)
        for name, part in parts_of(task, data).items():
            results[name] = report(
                task, [data[i] for i in part], [predictions[i] for i in part]
            )
        write(directory / f"predictions-{split}-{task}.jsonl", data, predictions)
    return results
