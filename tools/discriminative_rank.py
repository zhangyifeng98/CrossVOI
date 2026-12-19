#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""判别有效秩：标签信息分布在**几个主方向**上？

Thin CLI wrapper around :mod:`crossvoi.probes.discriminative`.

两件事必须分开：

    d_eff   方差谱的参与比          "表示铺开在多少个方向上"
    d_disc  标签信息谱的参与比      "预测 y 的信息铺开在多少个方向上"

若 ``d_disc ≪ d_eff``，说明绝大多数有效方差方向与任务是**正交**的 —— 这才是
"容量过剩"这个词在证据层面的正确用法。

DEFINITION
----------
对中心化后的 ``X (n, d)`` 做 SVD，得成分得分 ``t_i = X v_i``。每个成分单独对 y
做一维判别，得到 ``AUC_i``；用 Hanley–McNeil 标准误把它折算成 z 值，再对 AUC
做偏倚校正（James–Stein 式收缩）并用 binormal 代理折成 bit：

    z_i          = (AUC_i − 0.5) / SE_i
    AUC_i^shrunk = 0.5 + (AUC_i − 0.5)(1 − 1/z_i²)     (|z_i| > 1)
    bit_i        = mi_binormal(AUC_i^shrunk, p1)

只保留 ``|z_i| ≥ z_thresh`` 的成分（默认 2.0），在其上归一化

    π_i = bit_i / Σ_j bit_j
    d_disc = exp( −Σ_i π_i log π_i )

三条附带的量：``top_component_auc`` / ``top_component_var_share`` / ``bit_total``，
以及 ``resid_eff_rank``（条件有效维，蛋白侧对配体侧岭回归后的残差 eff_rank）。

零假设
------
``--null_reps B`` > 0 时，在每个 shard 上对 y 做 B 次行置换，复用同一 SVD，得到
``d_disc`` / ``n_sig`` 的 null 分布。**没有这一步，``n_sig`` 不是可引用的数字**。

口径与红线
----------
* 只用 fold 的 val 行；行级随机分折（与 `layerwise_information.py` 一致）。
* 全是 ``I(Z;Y)`` 的 binormal **代理**，不是真互信息。
* 主方向是无监督的（PCA），不是 LDA。二分类下 LDA 只有 1 维，没有意义。

USAGE
-----
    python tools/discriminative_rank.py --smoke
    python tools/discriminative_rank.py --seeds 1 --n_rows 512 --out_dir tmp/dr
    python tools/discriminative_rank.py --out_dir reports/discriminative_rank

OUTPUTS
-------
``<out_dir>/discriminative_per_shard.csv``
``<out_dir>/discriminative_summary.csv``
``<out_dir>/null_distribution.csv``      （仅 --null_reps > 0）
``<out_dir>/SUMMARY.json``
``<out_dir>/run_meta.json``
``<out_dir>/REPORT.md``
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crossvoi.probes.discriminative import (  # noqa: E402,F401
    DEFAULT_DATASET,
    DEFAULT_FEATURE_CACHE,
    DEFAULT_RUNS_ROOT,
    DEFAULT_SPLIT,
    TARGETS,
    capture_shard,
    component_scan,
    fast_auc,
    fit_spectrum,
    hanley_se,
    residual_eff_rank,
    run as _run,
    scan_spectrum,
    seed_list,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="判别有效秩：标签信息分布在几个主方向上",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--runs_root", default=DEFAULT_RUNS_ROOT)
    p.add_argument("--split", default=DEFAULT_SPLIT)
    p.add_argument("--run_pattern", default=None)
    p.add_argument("--feature_cache", default=DEFAULT_FEATURE_CACHE)
    p.add_argument("--dataset_path", default=DEFAULT_DATASET)
    p.add_argument("--out_dir", default="reports/discriminative_rank")
    p.add_argument("--seeds", default="1,2,3,4,5")
    p.add_argument("--n_rows", type=int, default=1536)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--max_components", type=int, default=200)
    p.add_argument("--z_thresh", type=float, default=2.0)
    p.add_argument("--null_reps", type=int, default=20,
                   help=">0 时在每个 shard 上做行置换零假设（强烈建议保留）")
    p.add_argument("--null_rng", type=int, default=0)
    p.add_argument("--resid_alpha", type=float, default=1.0,
                   help="条件有效维的岭正则强度")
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
        max_components=args.max_components,
        z_thresh=args.z_thresh,
        null_reps=args.null_reps,
        null_rng=args.null_rng,
        resid_alpha=args.resid_alpha,
        gpu=args.gpu,
        device=args.device,
        gpu_fraction=args.gpu_fraction,
        sample_rng=args.sample_rng,
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
