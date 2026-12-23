"""POS audit/preparation commands; no command evaluates the held-out test."""

import argparse
import json
from pathlib import Path

from .dataset import audit, prepare, verify
from .evaluation import development, save_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "prepare"):
        child = commands.add_parser(name)
        child.add_argument(
            "--lock", type=Path, default=Path("configs/pos/source-v2.lock.json")
        )
        child.add_argument("--output", type=Path, required=True)
        if name == "prepare":
            child.add_argument(
                "--policy", type=Path, default=Path("configs/pos/policy-v2.json")
            )
    for name in ("verify", "baseline", "evaluate-dev"):
        child = commands.add_parser(name)
        child.add_argument("--snapshot", type=Path, required=True)
        if name != "verify":
            child.add_argument("--output", type=Path, required=True)
        if name == "evaluate-dev":
            child.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command in {"audit", "prepare"}:
            lock = json.loads((args.root / args.lock).read_text())
            if args.command == "audit":
                report, _, _ = audit(args.root, lock)
                save_report(args.output, report)
                result = {
                    "report": str(args.output),
                    "partitions": {
                        s: {
                            k: v
                            for k, v in counts.items()
                            if k in {"sentences", "syntactic_words", "multiword_tokens"}
                        }
                        for s, counts in report["partitions"].items()
                    },
                }
            else:
                policy = json.loads((args.root / args.policy).read_text())
                manifest = prepare(args.root, lock, policy, args.output)
                result = {
                    "snapshot": str(args.output),
                    "content_sha256": manifest["content_sha256"],
                    "readiness": manifest["readiness"],
                }
        elif args.command == "verify":
            manifest = verify(args.snapshot)
            result = {
                "content_sha256": manifest["content_sha256"],
                "readiness": manifest["readiness"],
            }
        else:
            predictions = None
            if args.command == "evaluate-dev":
                predictions = [
                    json.loads(line)
                    for line in args.predictions.read_text().splitlines()
                ]
            result = development(args.snapshot, predictions=predictions)
            save_report(args.output, result)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
