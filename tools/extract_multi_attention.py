#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extract per-residue attention for every unique protein using all 25 sequence-CV models.

兼容 CLI：核心实现位于 :mod:`crossvoi.probes.attention_extract`，本文件保留原有
命令行参数、默认值和模块级导出名。
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from crossvoi.core.adapter import true_length  # noqa: E402,F401
from crossvoi.core.data import (  # noqa: E402,F401
    build_display_labels,
    collect_unique_sequences,
    load_feature_cache,
)
from crossvoi.core.model import (  # noqa: E402,F401
    ProteinLigandInteractionModel,
    build_arch_config,
    load_model,
    load_run_config,
    log,
)

from crossvoi.probes.attention_extract import (  # noqa: E402,F401
    ALL_KINDS,
    CROSS_KINDS,
    DEFAULT_DATASET,
    DEFAULT_FEATURE_CACHE,
    DEFAULT_OUT_DIR,
    DEFAULT_RUNS_ROOT,
    SELF_KINDS,
    SUM_PRESERVING_HEADS,
    VOC_SELECTIONS,
    ProgressBar,
    _npy_mirror_dir,
    build_context,
    build_mmap_cache,
    build_parser,
    build_shards,
    discover_runs,
    ensure_key,
    extract_cross_shard,
    extract_self_shard,
    fmt_duration,
    load_cache,
    load_responsive,
    normalise_axes,
    output_dir_for,
    reduce_heads,
    reduce_heads_torch_to_numpy,
    reduce_layers,
    resolve_torch_device,
    run as _run,
    run_shard,
    shard_path,
    usable_ligands,
)

def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return _run(args, command=" ".join(sys.argv))


if __name__ == "__main__":
    sys.exit(main())
