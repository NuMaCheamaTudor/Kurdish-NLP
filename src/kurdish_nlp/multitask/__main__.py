"""Commands: run (train + dev), lock (freeze selection), test (locked runs only)."""

import argparse
import json
import time
from pathlib import Path

from . import experiment

CONFIG = Path("configs/multitask/experiments-v1.json")


def pairs(root: Path, args) -> list[tuple[str, int]]:
    config = experiment.load_config(root, args.config)
    arms = args.arms or [a for a, s in config["arms"].items() if not s.get("pilot")]
    return [(a, s) for s in args.seeds or config["seeds"] for a in arms]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "lock", "test"))
    parser.add_argument("arms", nargs="*")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    selected = pairs(args.root, args)
    if args.command == "lock":
        result = experiment.lock(args.root, args.config, selected)
        print(json.dumps(result, indent=2))
        return
    marker = "run.json" if args.command == "run" else "test.json"
    for arm, seed in selected:
        directory = experiment.run_directory(args.root, arm, seed)
        if (directory / marker).is_file():
            print(f"SKIP {directory.name}: {marker} exists", flush=True)
            continue
        begin = time.monotonic()
        if args.command == "run":
            result = experiment.run(
                args.root, args.config, arm, seed, device=args.device
            )["development"]
        else:
            result = experiment.test(args.root, arm, seed, device=args.device)
        scores = {t: round(100 * r["headline"], 2) for t, r in result.items()}
        elapsed = round(time.monotonic() - begin)
        print(f"DONE {directory.name} {elapsed}s {json.dumps(scores)}", flush=True)


if __name__ == "__main__":
    main()
