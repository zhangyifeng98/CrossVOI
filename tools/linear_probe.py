#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Layer-wise linear probe for ligand/protein identity.

兼容 CLI：核心实现位于 :mod:`crossvoi.probes.linear_probe`，保留原有命令行参数、
默认值和模块级导出名。
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from crossvoi.probes.linear_probe import (  # noqa: E402,F401
    DEFAULT_DATASET,
    DEFAULT_FEATURE_CACHE,
    DEFAULT_OUT_DIR,
    DEFAULT_RUNS_ROOT,
    DEFAULT_SPLIT,
    LAYERS,
    LAYER_LABEL,
    LIGAND_LAYERS,
    PROTEIN_LAYERS,
    _write_manifest,
    analyse,
    build_context,
    build_parser,
    evaluate,
    group_kfold_indices,
    kfold_indices,
    load_shards,
    main as _main,
    masked_mean_np,
    resolve_device,
    ridge_probe,
    run as _run,
    run_shard,
    shared_ligand_mask,
    write_report,
)


def main(argv=None) -> int:
    return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
