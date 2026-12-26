"""Commands: run (train and development scores), lock, test, references and export.

``test`` accepts locked runs only. ``references`` scores the models of the completed
study that the registered comparisons need. ``export ARM --seeds SEED --output DIR``
packages a tested student and prints the hash to register for deployment.
"""

import argparse
import json
import time
from pathlib import Path

from kurdish_nlp.multitask.inference import manifest_digest

from . import experiment, gate

CONFIG = Path("configs/distillation/experiments-v1.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("run", "lock", "test", "references", "export")
    )
    parser.add_argument("arms", nargs="*")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, help="export: the new bundle folder")
    args = parser.parse_args()
    if args.command == "lock":
        print(json.dumps(gate.lock(args.root), indent=2))
        return
    if args.command == "references":
        print(json.dumps(gate.references(args.root, device=args.device), indent=2))
        return
    if args.command == "export":
        if len(args.arms) != 1 or len(args.seeds or []) != 1 or args.output is None:
            parser.error("export needs one arm, one --seeds value and --output")
        manifest = gate.export(args.root, args.arms[0], args.seeds[0], args.output)
        print(json.dumps({manifest["bundle_id"]: manifest_digest(manifest)}, indent=2))
        return
    config = experiment.load_config(args.root, args.config)
    for seed in args.seeds or config["seeds"]:
        for arm in args.arms or config["arms"]:
            name = experiment.run_directory(args.root, arm, seed)
            marker = "run.json" if args.command == "run" else "test.json"
            if (name / marker).is_file():
                print(f"SKIP {name.name}: {marker} exists", flush=True)
                continue
            begin = time.monotonic()
            if args.command == "run":
                result = experiment.run(
                    args.root, args.config, arm, seed, device=args.device
                )["development"]
            else:
                result = gate.test(args.root, arm, seed, device=args.device)
            scores = {t: round(100 * r["headline"], 2) for t, r in result.items()}
            elapsed = round(time.monotonic() - begin)
            print(f"DONE {name.name} {elapsed}s {json.dumps(scores)}", flush=True)


if __name__ == "__main__":
    main()
