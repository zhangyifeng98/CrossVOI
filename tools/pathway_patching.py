#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""通路级 activation patching：模型的**信息流动方向**能不能被因果分解？

Thin CLI wrapper around :mod:`crossvoi.probes.pathway`.

METHOD（noising 式 patching）
-----------------------------
对同一批行：

1. **clean** 前向 → ``logit_clean``，同时采集 4 个中间张量；
2. **corrupted** 前向（输入换成同 batch 内另一个样本） → ``logit_corr``，采集同样的
   中间张量；
3. **patched** 前向：输入仍为 clean，但把某一条通路的中间张量替换成 corrupted 的
   → ``logit_patch``。

    Δ        = logit_patch − logit_clean
    Δ_corr   = logit_corr  − logit_clean
    recovery = Δ / Δ_corr        （该通路把效应"搬运"了百分之多少）

四条并行通路（`models.py` 的 forward 是菱形）：

| 通路 | 定义（被注入 corrupted 激活的位置） |
|---|---|
| ``P_to_P`` | ``protein_cross[0]`` 的 **query** ← corrupted ``protein_x`` |
| ``L_to_P`` | ``protein_cross[*]`` 的 **key/value** ← corrupted ``ligand_x`` |
| ``L_to_L`` | ``ligand_cross[0]`` 的 **query** ← corrupted ``ligand_x`` |
| ``P_to_L`` | ``ligand_cross[*]`` 的 **key/value** ← corrupted ``protein_x`` |

**自校验**：把 4 条通路同时注入（``ALL``）时 `recovery` 应接近 1；若显著小于 1，
任何单通路读数都不该被引用。corrupted donor 强制与 target 的 mask 逐位相同，
找不到匹配的行标记 ``matched=False``，不进入统计。

口径与红线
----------
* 只在 val 行上跑（不碰训练样本）；不需要标签。
* 只读 checkpoint，不训练。产物写 ``--out_dir``。

USAGE
-----
    python tools/pathway_patching.py --smoke
    python tools/pathway_patching.py --seeds 1 --out_dir tmp/pp
    python tools/pathway_patching.py --out_dir reports/pathway_patching

OUTPUTS
-------
``<out_dir>/patching_by_shard.csv``   每 (shard, corrupted 类型, 通路) 一行聚合
``<out_dir>/residual_flow.csv``       每 (shard, 分支, 层) 一行
``<out_dir>/SUMMARY.json``            pathway_recovery schema
``<out_dir>/run_meta.json``           来源/配置/口径 manifest
``<out_dir>/REPORT.md``
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crossvoi.probes.pathway import (  # noqa: E402,F401
    ALL_TAG,
    CORRUPTION_KINDS,
    DEFAULT_DATASET,
    DEFAULT_FEATURE_CACHE,
    DEFAULT_RUNS_ROOT,
    DEFAULT_SPLIT,
    Capture,
    PATHWAYS,
    Patcher,
    ResidualBook,
    cross_layer_count,
    log,
    matched_permutation,
    run as _run,
    run_shard,
    seed_list,
    summarise,
    write_report,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="通路级 activation patching + 残差流记账",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--runs_root", default=DEFAULT_RUNS_ROOT)
    p.add_argument("--split", default=DEFAULT_SPLIT)
    p.add_argument("--run_pattern", default=None)
    p.add_argument("--feature_cache", default=DEFAULT_FEATURE_CACHE)
    p.add_argument("--dataset_path", default=DEFAULT_DATASET)
    p.add_argument("--out_dir", default="reports/pathway_patching")
    p.add_argument("--seeds", default="1,2,3,4,5")
    p.add_argument("--n_rows", type=int, default=1024, help="每个 shard 采样的 val 行数")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--kinds", default="ligand_swap,protein_swap",
                   help="逗号分隔；可选 ligand_swap / protein_swap")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--gpu_fraction", type=float, default=0.35)
    p.add_argument("--sample_rng", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    _run(
        runs_root=args.runs_root,
        split=args.split,
        run_pattern=args.run_pattern,
        feature_cache=args.feature_cache,
        dataset_path=args.dataset_path,
        out_dir=args.out_dir,
        seeds=args.seeds,
        n_rows=args.n_rows,
        batch_size=args.batch_size,
        kinds=args.kinds,
        gpu=args.gpu,
        device=args.device,
        gpu_fraction=args.gpu_fraction,
        sample_rng=args.sample_rng,
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
