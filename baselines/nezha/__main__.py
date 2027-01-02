"""CLI entry point for ``python -m baselines.nezha --selftest``."""

from __future__ import annotations

import argparse
import sys

from baselines.nezha.model import selftest


def main() -> int:
    parser = argparse.ArgumentParser(description="Nezha baseline self-test")
    parser.add_argument("--selftest", action="store_true", required=True)
    parser.parse_args()
    return selftest()


if __name__ == "__main__":
    sys.exit(main())
