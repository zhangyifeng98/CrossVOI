#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Project per-residue cross attention onto an arbitrary reference frame.

兼容 CLI：核心实现位于 :mod:`crossvoi.probes.reference_frame`。本文件保留原有
命令行参数与默认值之外，通用化了参考轴入口（``--frame_dir`` / ``--attn_root``
必须显式指定，不再默认绑定 OR51E2），并保留所有旧模块级导出名。
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from crossvoi.probes.reference_frame import (  # noqa: E402,F401
    DEFAULT_ATTN_ROOT,
    DEFAULT_FRAME_DIR,
    DEFAULT_OUT_DIR,
    DEFAULT_SPLIT,
    N_BINS,
    SELF_CHECK_BIN_MASS,
    SHARD_RE,
    _align_stack,
    _block_average,
    _sliding_sums,
    _windowed_pearson,
    bins_check,
    build_parser,
    coarse_check,
    domain_mass,
    domain_table,
    fold_average,
    load_frame,
    load_split,
    log,
    main as _main,
    make_figure,
    project_shard,
    residue_domain,
    run as _run,
    seed_profiles,
    union_keys,
    windowed_reliability,
)


def main(argv=None) -> int:
    return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
