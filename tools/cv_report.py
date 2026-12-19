#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Summarize cross-validation runs and attach bootstrap confidence intervals.

兼容 CLI：核心实现位于 :mod:`crossvoi.report.cv_report`，保留原有命令行参数、
默认值和模块级导出名。
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from crossvoi.report.cv_report import (  # noqa: E402,F401
    ALIASES,
    DEFAULT_SPLIT_REGEX,
    GROUP_COLUMN_BY_SPLIT,
    METRIC_NAMES,
    THRESHOLDED_METRICS,
    WeightedScorer,
    _fmt,
    _fmt_cell,
    _markdown_group_diag,
    _markdown_per_run,
    _markdown_pooled,
    _markdown_split_summary,
    _normalize_oof,
    _percentile_interval,
    _read_metrics_json,
    _read_oof,
    _resolve_group,
    bootstrap_folds,
    bootstrap_groups,
    bootstrap_samples,
    build_group_codes,
    build_parser,
    build_per_run_rows,
    build_pooled_summary,
    build_split_summary,
    check_coverage,
    collect_run_dirs,
    compute_metrics,
    discover_run_dirs,
    evaluate_run,
    group_stats,
    load_expected_idx,
    load_group_keys,
    load_runs,
    log,
    main as _main,
    parse_metrics_arg,
    resolve_group_column,
    run as _run,
)


def main(argv=None) -> int:
    return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
