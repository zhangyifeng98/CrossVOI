#!/usr/bin/env python
"""Paint a per-residue attention score onto a PDB file as B-factors.

兼容 CLI：核心实现位于 :mod:`crossvoi.report.export`。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from crossvoi.report.export import (  # noqa: E402,F401
    load_scores,
    paint,
    run as _run,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--pdb", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--column", default="fold_change_smoothed")
    parser.add_argument("--chain", default=None,
                        help="only paint this chain id (default: all chains)")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    _run(
        pdb=args.pdb,
        csv_path=args.csv,
        out=args.out,
        column=args.column,
        chain=args.chain,
        command=" ".join(sys.argv),
    )
    return 0


if __name__ == "__main__":
    main()
