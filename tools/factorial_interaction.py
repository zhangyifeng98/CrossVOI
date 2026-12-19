#!/usr/bin/env python
"""2x2 factorial: protein representation x attention.

兼容 CLI：核心实现位于 :mod:`crossvoi.probes.factorial`。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from crossvoi.probes.factorial import (  # noqa: E402,F401
    CELLS,
    OUT_DIR,
    ROOT,
    load_oof,
    metrics,
    run as _run,
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="sequence")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default=OUT_DIR)
    ap.add_argument("--runs_root", default=None,
                    help="包含 runs_poolfix/ 的根目录（默认项目根目录）")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    _run(
        split=args.split,
        n_boot=args.n_boot,
        seed=args.seed,
        out_dir=args.out_dir,
        runs_root=args.runs_root,
        command=" ".join(sys.argv),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
