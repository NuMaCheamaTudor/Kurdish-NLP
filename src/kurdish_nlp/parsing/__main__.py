"""python -m kurdish_nlp.parsing labels | run [arms] | lock | test | results"""

import argparse
import json
from pathlib import Path

from . import experiment, results


def run(args) -> None:
    config = json.loads((args.root / experiment.CONFIG).read_text("utf-8"))
    for arm, seed in experiment.planned(config):
        directory = experiment.run_directory(args.root, arm, seed)
        if args.arms and arm not in args.arms:
            continue
        if (directory / "run.json").is_file():
            print(f"{directory.name}: finished earlier", flush=True)
            continue
        found = experiment.run(args.root, arm, seed, device=args.device)
        scores = found["development"]["all_words"]
        shown = {k: round(100 * v, 2) for k, v in scores.items()}
        print(
            json.dumps({"finished": directory.name, "development": shown}), flush=True
        )


def test(args) -> None:
    locked = json.loads((args.root / experiment.LOCK).read_text("utf-8"))["runs"]
    for name in locked:
        try:
            experiment.test(args.root, name, device=args.device)
            print(f"DONE {name}", flush=True)
        except FileExistsError:
            print(f"SKIP {name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("labels", "run", "lock", "test", "results"):
        command = commands.add_parser(name)
        command.add_argument("--device", default="auto")
        command.add_argument("--root", type=Path, default=Path.cwd())
        if name == "run":
            command.add_argument("arms", nargs="*", help="default: every arm")
    args = parser.parse_args()
    if args.command == "labels":
        value = experiment.write_inventory(args.root)
        print(json.dumps({k: len(v) for k, v in value.items()}))
    elif args.command == "run":
        run(args)
    elif args.command == "lock":
        print(json.dumps(sorted(experiment.lock(args.root)["runs"])))
    elif args.command == "test":
        test(args)
    else:
        results.main(args.root)


if __name__ == "__main__":
    main()
