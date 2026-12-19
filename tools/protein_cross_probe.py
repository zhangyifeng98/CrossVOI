#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""protein_cross / ligand_cross 是否读取配体身份的多层探针。

兼容 CLI：核心实现位于 :mod:`crossvoi.probes.protein_cross`，本文件保留原有
命令行参数、默认值和模块级导出名。
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from crossvoi.core.adapter import true_length  # noqa: E402,F401
from crossvoi.core.data import load_feature_cache  # noqa: E402,F401
from crossvoi.core.model import (  # noqa: E402,F401
    build_arch_config,
    load_model,
    load_run_config,
    log,
)
from crossvoi.probes.attention_extract import (  # noqa: E402,F401
    ProgressBar,
    build_shards,
    discover_runs,
    ensure_key,
    usable_ligands,
)
from crossvoi.probes.protein_cross import (  # noqa: E402,F401
    ALL_KEYS,
    CONDITIONS,
    CONTRIB_KEYS,
    DEFAULT_DATASET,
    DEFAULT_FEATURE_CACHE,
    DEFAULT_OUT_DIR,
    DEFAULT_RUNS_ROOT,
    MAX_PROT,
    OBJ_LABEL,
    PROFILE_KEYS,
    _group_pairs,
    analyse,
    analysis_vector,
    build_context,
    build_parser,
    build_plan,
    load_shards,
    masked_mean,
    merge_shards,
    norm,
    paired_cosines,
    rank_separation,
    resolve_device,
    row_entropy_normalised,
    row_max_normalised,
    run as _run,
    run_shard,
    stat,
    write_report,
)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    _run(args, command=" ".join(sys.argv))
    return 0


if __name__ == "__main__":
    main()
