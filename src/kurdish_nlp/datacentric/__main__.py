"""Train, freeze and test configured runs.

Finished runs are skipped and interrupted ones resume. ``lock`` freezes all
weights once; only then can ``test`` and ``references`` read held-out data.
"""

import argparse
import json
from pathlib import Path

from . import experiment

DEFAULT = Path("configs/datacentric/specialists-v1.json")


def train(args) -> None:
    config = experiment.load_config(args.root, args.config)
    for seed in args.seeds or config["seeds"]:
        for arm in args.arms or config["arms"]:
            directory = experiment.run_directory(args.root, arm, seed)
            if (directory / "run.json").is_file():
                print(f"{directory.name}: finished earlier", flush=True)
                continue
            result = experiment.run(
                args.root, args.config, arm, seed, device=args.device
            )
            scores = {
                t: round(100 * r["headline"], 2)
                for t, r in result["development"].items()
            }
            print(
                json.dumps({"finished": directory.name, "development": scores}),
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("run")
    training.add_argument("arms", nargs="*", help="default: every arm")
    training.add_argument("--seeds", type=int, nargs="*")
    training.add_argument("--config", type=Path, default=DEFAULT)
    others = [commands.add_parser(n) for n in ("lock", "test", "references")]
    for command in (training, *others):
        command.add_argument("--device", default="auto")
        command.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if args.command == "run":
        train(args)
        return
    from . import gate

    if args.command == "lock":
        value = gate.lock(args.root)
        print(json.dumps({"selected": value["selected"], "runs": len(value["runs"])}))
    elif args.command == "references":
        print("\n".join(gate.references(args.root, device=args.device)))
    else:
        for name, entry in json.loads((args.root / gate.LOCK).read_text("utf-8"))[
            "runs"
        ].items():
            try:
                gate.test(args.root, entry["arm"], entry["seed"], device=args.device)
                print(f"DONE {name}", flush=True)
            except FileExistsError:
                print(f"SKIP {name}", flush=True)


if __name__ == "__main__":
    main()
