from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="dailycoh", description="Daily radar coherence from ICEYE repeat images")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (("download", "read the 16 image parts and line them up"), ("run", "coherence, maps and tables")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--data", type=Path, default=Path("data"))
        if name == "run":
            p.add_argument("--outputs", type=Path, default=Path("outputs"))
            p.add_argument("--results", type=Path, default=Path("results"))
            p.add_argument("--workers", type=int, default=2, help="processes at a time, each needs about 2 GB of memory")
    args = parser.parse_args(argv)
    if args.command == "download":
        from . import stack

        stack.build(args.data)
    else:
        from . import analyse

        print(json.dumps(analyse.run(args.data, args.outputs, args.results, args.workers), indent=1))
