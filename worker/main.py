"""Worker entry point: polls/claims jobs and dispatches to the engine."""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Scene reconstruction worker")
    parser.add_argument("--once", action="store_true", help="Process one job and exit")
    args = parser.parse_args()
    print(f"Worker starting (once={args.once})")
    # TODO: connect to SQLite job queue, claim next job, launch engine subprocess
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
