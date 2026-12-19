#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""逐层 (d_eff, I(Z_k;Y)) 轨迹：标签信息在哪一级进来、在哪一级被丢掉？

Thin CLI wrapper around :mod:`crossvoi.probes.information`.

WHY THIS EXISTS
---------------
这是 ``reports/INTERPRETABILITY_FRAMEWORK.md`` §3.2(d) 那条"类别错误"的修法。

`effective_rank.py` 测的是**无监督**的方差谱参与比 —— 它描述表示的冗余度，
**不是**"可迁移的标签信息有多少"。`linear_probe.py` 测的是"身份可解码性"，
也不是标签信息量。两者之间缺一个量：**每一层携带多少 bit 的标签信息，以及
这些 bit 分布在多少个有效方向上。**

本脚本把两个量放进同一个坐标系：

    横轴 x_k = d_eff(Z_k)            该层表示的有效维数（方差谱参与比）
    纵轴 y_k = I(Z_k; Y)             该层表示里的标签信息（bit，binormal 代理）
    派生量   = y_k / x_k             每有效维承载多少 bit

口径与红线
----------
* 只用 fold 的 **val** 行（不用训练样本）。
* 分折是**行级随机**：这里问"表示里有没有标签信息"，不是"能不能泛化到新蛋白"。
  后者是 ``linear_probe.py`` 的 GroupKFold 口径，两者不可混用。
* 所有 bit 都是 ``I(Z_k;Y)`` 的**代理**（binormal / 分箱），不是真互信息。
  绝对数值依赖等方差高斯假设；**排序与假设无关**。
* 线性读数只能给出 ``I(Z_k;Y)`` 的**下界**（探针不比真后验强）。
* 若某层单类（阳性数为 0），该层 AUC 记 NaN 并跳过。

USAGE
-----
    python tools/layerwise_information.py --smoke
    python tools/layerwise_information.py --seeds 1 --n_rows 512 --out_dir tmp/lw
    python tools/layerwise_information.py --out_dir reports/layerwise_information

OUTPUTS
-------
``<out_dir>/layerwise_per_shard.csv``   每 (shard, representation) 一行
``<out_dir>/layerwise_summary.csv``     按 representation 跨 shard 聚合
``<out_dir>/SUMMARY.json``
``<out_dir>/REPORT.md``
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crossvoi.probes.information import (  # noqa: E402,F401
    DEFAULT_DATASET,
    DEFAULT_FEATURE_CACHE,
    DEFAULT_RUNS_ROOT,
    DEFAULT_SPLIT,
    build_layer_spec,
    run as _run,
    run_shard,
    seed_list,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="逐层 (d_eff, I(Z;Y)) 轨迹",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--runs_root", default=DEFAULT_RUNS_ROOT)
    p.add_argument("--split", default=DEFAULT_SPLIT)
    p.add_argument("--run_pattern", default=None)
    p.add_argument("--feature_cache", default=DEFAULT_FEATURE_CACHE)
    p.add_argument("--dataset_path", default=DEFAULT_DATASET)
    p.add_argument("--out_dir", default="reports/layerwise_information")
    p.add_argument("--seeds", default="1,2,3,4,5")
    p.add_argument("--n_rows", type=int, default=1536, help="每个 shard 采样的 val 行数")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--probe_folds", type=int, default=5)
    p.add_argument("--alpha", type=float, default=10.0, help="ridge 正则强度")
    p.add_argument("--binned_null_reps", type=int, default=20,
                   help="分箱 MI 的置换基线次数（0 = 不减基线）")
    p.add_argument("--split_mode", default="row",
                   choices=("row", "group_protein", "group_ligand"),
                   help="探针分折方式。row = 行级随机（默认）；group_* = 按某侧实体"
                        "分组，同组只在一侧（跨模态比较必须用这个复核）")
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
        probe_folds=args.probe_folds,
        alpha=args.alpha,
        binned_null_reps=args.binned_null_reps,
        split_mode=args.split_mode,
        gpu=args.gpu,
        device=args.device,
        gpu_fraction=args.gpu_fraction,
        sample_rng=args.sample_rng,
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
