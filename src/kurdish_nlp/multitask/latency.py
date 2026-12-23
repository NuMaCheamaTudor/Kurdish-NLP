"""Size and speed of finished runs. Run it on an otherwise idle machine.

python -m kurdish_nlp.multitask.latency joint single-kmr-ner --device cpu
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from . import experiment
from .evaluation import predict
from .tasks import TASKS, records


def measure(root: Path, arm: str, seed: int, device: str, sentences: int, repeats: int):
    """Milliseconds per sentence, one at a time (as in the Studio) and batched."""
    model, config, target, directory = experiment.load_run(root, arm, seed, device)
    tokenizer = experiment.tokenizer_for(root)
    task = next(t for t in config["evaluate"] if TASKS[t].kind != "lid")
    rows = records(root, task, "dev", limit=sentences)
    settings = {"device": target, "max_subwords": config["max_subwords"]}
    predict(model, tokenizer, rows[:4], task, **settings)  # Warm-up.
    single = []
    for row in rows:
        begin = time.perf_counter()
        predict(model, tokenizer, [row], task, **settings)
        single.append(1000 * (time.perf_counter() - begin))
    batched = []
    for _ in range(repeats):
        begin = time.perf_counter()
        predict(model, tokenizer, rows, task, **settings)
        batched.append(1000 * (time.perf_counter() - begin) / len(rows))
    single.sort()
    return {
        "arm": arm,
        "task_measured": task,
        "device": target.type,
        "sentences": len(rows),
        "mean_tokens": round(statistics.mean(len(r["tokens"]) for r in rows), 1),
        "single_ms_median": round(statistics.median(single), 1),
        "single_ms_p95": round(single[int(0.95 * (len(single) - 1))], 1),
        "batched_ms_per_sentence": round(statistics.median(batched), 1),
        "weights_mb": round((directory / "model.safetensors").stat().st_size / 1e6, 1),
        "parameters_millions": round(
            sum(p.numel() for p in model.parameters()) / 1e6, 1
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sentences", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    for arm in args.arms:
        result = measure(
            args.root, arm, args.seed, args.device, args.sentences, args.repeats
        )
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
