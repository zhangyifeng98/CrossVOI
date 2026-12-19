#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AUROC / AUPRC 汇总表与图（兼容 CLI）。

核心实现位于 :mod:`crossvoi.report.figures`，本文件保留原有命令行参数、
默认值与模块级导出名。
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from crossvoi.report.figures import (  # noqa: E402,F401
    DEFAULT_ORDER,
    GRID_POINTS,
    METRICS,
    MULTI_SEED_SPLITS,
    SPLIT_LABEL,
    _plt,
    _sk,
    _step_curve,
    build_parser,
    build_table,
    discover_runs,
    grid_rows,
    interp_curves,
    load_oof,
    log,
    main as _main,
    plot_ci,
    plot_curves,
    run as _run,
    save,
    seed_curve,
)


def main(argv=None) -> int:
    return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
