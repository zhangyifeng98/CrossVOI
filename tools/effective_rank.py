#!/usr/bin/env python
"""读出层有效秩（effective rank）测量 —— 纯零成本分析，不涉及任何重训练。

Thin CLI wrapper around :mod:`crossvoi.probes.representation`.

回答“hidden_dim=256 的读出向量是否存在严重维度冗余/坍缩”，即模型是否用了远小于
名义容量的自由度来表达蛋白-配体关系。在分类头输入端挂钩子拿到
``combined = [protein_pooled ; ligand_pooled]``，对 fold 的 val 子集做 SVD，用
Roy & Vetterli (2007) 的谱熵定义有效秩，同时给出 rank90/rank95、平均两两余弦，
以及原始输入特征做掩码均值后的同口径参照。

输出（默认 ``reports/effective_rank``）：
    effrank_per_model.csv
    SUMMARY.json
    effrank_distribution.png

用法
----
    python tools/effective_rank.py --gpu 0
    python tools/effective_rank.py --gpu 0 --n_rows 512 --smoke
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crossvoi.metrics.rank import (  # noqa: E402,F401
    effective_rank,
    masked_mean_np,
    mean_pairwise_cosine,
)
from crossvoi.probes.representation import run as _run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="读出层有效秩测量（零成本，不重训）")
    ap.add_argument("--runs_root", default="runs_poolfix")
    ap.add_argument("--split", default="sequence")
    ap.add_argument("--feature_cache_path", default="data/Origin_data_features.npz")
    ap.add_argument("--out_dir", default="reports/effective_rank")
    ap.add_argument("--n_rows", type=int, default=2048, help="每个 fold 抽取的 val 行数")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--sample_rng", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    _run(
        runs_root=args.runs_root,
        split=args.split,
        feature_cache_path=args.feature_cache_path,
        out_dir=args.out_dir,
        n_rows=args.n_rows,
        batch_size=args.batch_size,
        gpu=args.gpu,
        sample_rng=args.sample_rng,
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
