#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ligand-similarity-aware CV split generator（兼容 CLI）。

核心实现位于 :mod:`crossvoi.core.ligand_split`，本文件保留原有命令行参数、
默认值与模块级导出名。
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from crossvoi.core.ligand_split import (  # noqa: E402,F401
    DEFAULT_DATASET,
    DEFAULT_OUTPUT,
    DEFAULT_THRESHOLD,
    MORGAN_NBITS,
    MORGAN_RADIUS,
    aggregate_clusters,
    assign_folds,
    build_parser,
    cluster_by_components,
    load_dataset,
    log,
    main as _main,
    morgan_fingerprints,
    run as _run,
    tanimoto_matrix,
)


def main(argv=None) -> int:
    return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
