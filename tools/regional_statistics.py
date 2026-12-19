#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""区域级一致性/富集分析的可复用统计核心（兼容 CLI）。

核心实现位于 :mod:`crossvoi.probes.regional`，本文件保留原有命令行参数、
默认值以及模块级导出名（供旧脚本与 ``paper_revision`` import 使用）。
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from crossvoi.core.attention_io import (  # noqa: E402,F401
    load_attention,
    load_attention_layers,
)
from crossvoi.metrics.scales import (  # noqa: E402,F401
    DEFAULT_NB_PRIOR,
    DEFAULT_N_DRAWS,
    DEFAULT_WINDOWS,
    block_mean,
    circular_shift,
    pearson,
    rankdata,
    spearman,
    summarize_scan,
)
from crossvoi.probes.regional import (  # noqa: E402,F401
    _fmt_scan,
    build_parser,
    consensus_diagnostics,
    log,
    main as _main,
    make_figure,
    position_prior_control,
    relative_position_hist,
    run as _run,
    scale_scan,
    selftest,
    spearman_brown,
)


def main(argv=None) -> int:
    return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
