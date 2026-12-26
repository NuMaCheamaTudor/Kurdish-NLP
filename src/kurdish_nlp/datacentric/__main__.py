"""Train configured runs. Finished runs are skipped, interrupted ones resume."""

import argparse
import json
from pathlib import Path

from . import experiment

DEFAULT = Path("configs/datacentric/specialists-v1.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("run")
    training.add_argument("arms", nargs="*", help="default: every arm")
    training.add_argument("--seeds", type=int, nargs="*")
    training.add_argument("--config", type=Path, default=DEFAULT)
    for command in (training,):
        command.add_argument("--device", default="auto")
        command.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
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


if __name__ == "__main__":
    main()
