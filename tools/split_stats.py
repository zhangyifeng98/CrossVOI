#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A1 — cross-validation split statistics and cross-fold leakage audit.

兼容 CLI：核心实现位于 :mod:`crossvoi.report.split_stats`，保留原有命令行参数、
默认值和模块级导出名。
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from crossvoi.report.split_stats import (  # noqa: E402,F401
    DEFAULT_DATASET,
    DEFAULT_IDENTITY_THRESHOLD,
    DEFAULT_LIGAND_THRESHOLD,
    DEFAULT_OUT_DIR,
    DEFAULT_PAIRS_CACHE,
    DEFAULT_REPORT,
    DEFAULT_RUNS_ROOT,
    DEFAULT_SEEDS,
    DEFAULT_SPLITS,
    NEAR_DUP_THRESHOLDS,
    ROOT,
    SPLIT_SPECS,
    _fmt,
    _rel,
    build_parser,
    cross_fold_max,
    cross_fold_neighbours,
    fold_of_groups,
    load_dataset,
    load_folds,
    load_idx_split_csvs,
    log,
    main as _main,
    newest_run,
    run as _run,
    self_consistency_checks,
    set_sharing,
    verdict,
    write_report,
)


def main(argv=None) -> int:
    return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
