"""Speed and size of installed bundles, in turns. Run it on an otherwise idle machine.

python -m kurdish_nlp.distillation.latency kurdish-joint-v1 kurdish-distilled-v1
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

from kurdish_nlp.corpora.releases import encoded
from kurdish_nlp.multitask.evaluation import predict
from kurdish_nlp.multitask.inference import Tagger, pinned_digest
from kurdish_nlp.multitask.tasks import records

MODELS = Path("models/multitask")
OUTPUT = Path("docs/research/results/distillation/latency-cpu.json")


def measure(root: Path, names: list[str], task: str, sentences: int, device: str):
    """Milliseconds per sentence, one at a time as in the Studio.

    Models take turns on every sentence, so a change of machine load hits all alike.
    """
    taggers = {
        name: Tagger.load(
            root / MODELS / name, device=device, pinned=pinned_digest(root, name)
        )
        for name in names
    }
    rows = records(root, task, "dev", limit=sentences)

    def once(tagger, row) -> float:
        settings = {
            "device": tagger.device,
            "max_subwords": tagger.manifest["max_subwords"],
        }
        begin = time.perf_counter()
        predict(tagger.model, tagger.tokenizer, [row], task, **settings)
        return 1000 * (time.perf_counter() - begin)

    times = {name: [] for name in names}
    for tagger in taggers.values():
        for row in rows[:4]:
            once(tagger, row)  # Warm-up.
    for index, row in enumerate(rows):
        for name in names if index % 2 else names[::-1]:
            times[name].append(once(taggers[name], row))
    return [
        {
            "bundle": name,
            "arm": taggers[name].manifest["arm"],
            "device": device,
            "task": task,
            "sentences": len(rows),
            "median_ms": round(statistics.median(values), 1),
            "p95_ms": round(sorted(values)[int(0.95 * (len(values) - 1))], 1),
            "weights_mb": round(
                (root / MODELS / name / "model.safetensors").stat().st_size / 1e6, 1
            ),
            "parameters_millions": round(
                sum(p.numel() for p in taggers[name].model.parameters()) / 1e6, 1
            ),
        }
        for name, values in times.items()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundles", nargs="+")
    parser.add_argument("--task", default="ckb-ner")
    parser.add_argument("--sentences", type=int, default=200)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    result = {
        "machine": f"{platform.system()} {platform.machine()}",
        "measurements": measure(
            args.root, args.bundles, args.task, args.sentences, args.device
        ),
    }
    (args.root / OUTPUT).write_bytes(encoded(result))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
