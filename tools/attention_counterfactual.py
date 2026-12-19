#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pairwise substitution negative control for cross attention.

兼容 CLI：核心实现位于 :mod:`crossvoi.probes.counterfactual`，保留原有命令行
参数、默认值和模块级导出名。
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from crossvoi.probes.counterfactual import (  # noqa: E402,F401
    CROSS_CONDITIONS,
    DEFAULT_ATTN_ROOT,
    DEFAULT_DATASET,
    DEFAULT_FEATURE_CACHE,
    DEFAULT_OUT_DIR,
    DEFAULT_RUNS_ROOT,
    LABELS,
    MAX_LEN,
    SELF_CONDITIONS,
    _pairs,
    _stats,
    _window,
    analyze_cross,
    analyze_self,
    build_conditions,
    build_context,
    build_parser,
    build_partner_map,
    build_position_prior,
    extract_shard,
    load_counterfactual,
    load_self_attention,
    main as _main,
    make_figure,
    positive_ligand_pool,
    resolve_device,
    run as _run,
    run_extraction,
    write_report,
    write_tables,
)


def main(argv=None) -> int:
    return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
