"""Commands: fetch, build, verify. No command trains or evaluates a model."""

import argparse
import json
from pathlib import Path

from .acquire import defaults, fetch, load_lock
from .releases import available, build, verify


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch", "build", "verify"))
    parser.add_argument("names", nargs="*", help="default: everything")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        if args.command == "fetch":
            lock = load_lock(args.root)
            names = args.names or defaults(lock)
            result = [fetch(args.root, name, lock) for name in names]
        else:
            action = build if args.command == "build" else verify
            result = {}
            for name in args.names or available(args.root):
                manifest = action(args.root, name)
                result[name] = {
                    "content_sha256": manifest["content_sha256"],
                    "quarantined": manifest["quarantined"],
                    "splits": {
                        s: {k: v[k] for k in ("records", "tokens", "by_source")}
                        for s, v in manifest["splits"].items()
                    },
                }
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{type(error).__name__}: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
