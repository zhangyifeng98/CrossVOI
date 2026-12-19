#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sequence-similarity-aware split generator（兼容 CLI）。

核心实现位于 :mod:`crossvoi.core.sequence_split`，本文件保留原有命令行参数、
默认值与模块级导出名。
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from crossvoi.core.sequence_split import (  # noqa: E402,F401
    DEFAULT_CACHE,
    DEFAULT_DATASET,
    DEFAULT_THRESHOLD,
    MIN_MEANINGFUL_THRESHOLD,
    _fingerprint,
    _init_worker,
    _make_aligner,
    _ordering,
    _refine_assignments,
    _renumber_by_size,
    _row_weights,
    _score_block,
    assign_folds,
    assign_train_test,
    build_clusters,
    build_parser,
    compute_identity,
    compute_pairwise_scores,
    load_dataset,
    log,
    main as _main,
    run as _run,
    unique_sequences,
    verify_split,
    write_split_file,
)


def main(argv=None) -> int:
    return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
