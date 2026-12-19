#!/usr/bin/env python3
"""Paired bootstrap of AUC differences between ablation configs.

兼容入口（P3 迁移）：核心逻辑位于 ``crossvoi.probes.paired_auc``。
本文件仅保留原有命令行参数与历史导出名。

Usage
-----
    python tools/paired_auc_bootstrap.py
    python tools/paired_auc_bootstrap.py --pairs "T1-B,A5-B,CAP-CONCAT-B"
    python tools/paired_auc_bootstrap.py --n-boot 5000 --out reports/paired_auc.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from crossvoi.probes.paired_auc import (  # noqa: E402,F401
    DEFAULT_PAIRS,
    N_BOOT_DEFAULT,
    PREFIXES,
    boot_auc,
    run as _run,
)


def build_parser():
    ap = argparse.ArgumentParser(
        description="Paired (fold-stratified) bootstrap of AUC differences between runs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--runs-root", default="runs_poolfix", help="Root holding the run directories.")
    ap.add_argument("--n-boot", type=int, default=N_BOOT_DEFAULT, help="Bootstrap resamples.")
    ap.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed.")
    ap.add_argument("--pairs", default=None,
                    help="Comma-separated 'A-B' comparisons; default = all vs B plus key pairs.")
    ap.add_argument("--configs", default=None,
                    help="Comma-separated config names to load (default: all known prefixes).")
    ap.add_argument("--out", default="reports/_paired_bootstrap_all.csv", help="CSV output path.")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    _run(
        runs_root=args.runs_root,
        n_boot=args.n_boot,
        seed=args.seed,
        pairs=args.pairs,
        configs=args.configs,
        out=args.out,
        command=" ".join(sys.argv),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
