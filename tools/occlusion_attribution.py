#!/usr/bin/env python
"""Residue-level occlusion attribution — thin CLI over ``crossvoi.probes.occlusion``.

All analysis logic lives in :mod:`crossvoi.probes.occlusion`; this module keeps
the original command-line interface (same flags and defaults) and re-exports
the helper names that older scripts may import from this path.

Usage
-----
    python tools/occlusion_attribution.py --gpu 0
    python tools/occlusion_attribution.py --gpu 0 --n_pos 50 --n_neg 50 --smoke
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crossvoi.probes.occlusion import (  # noqa: E402
    ATTENTION_CROSS_R,
    ATTENTION_NULL_P99,
    ATTENTION_SAME_CKPT_SPLIT_HALF,
    ATTENTION_SELF_R,
    DEFAULT_DATASET,
    DEFAULT_FEATURE_CACHE,
    DEFAULT_OUT_DIR,
    DEFAULT_RUNS_ROOT,
    DEFAULT_SPLIT,
    MAX_PROTEIN_LEN,
    _circular_shift,
    _gini,
    _logit,
    _pad_stack,
    _rankdata,
    _safe_pearson,
    _safe_spearman,
    _top_share,
    build_fold_maps,
    consistency_block,
    discover_runs,
    log,
    occlude_ligand,
    occlude_residues,
    progress,
    run as _run,
)

__all__ = [
    "ATTENTION_CROSS_R",
    "ATTENTION_NULL_P99",
    "ATTENTION_SAME_CKPT_SPLIT_HALF",
    "ATTENTION_SELF_R",
    "MAX_PROTEIN_LEN",
    "build_fold_maps",
    "build_parser",
    "consistency_block",
    "discover_runs",
    "log",
    "main",
    "occlude_ligand",
    "occlude_residues",
    "progress",
]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="残基级遮挡归因分析")
    ap.add_argument("--runs_root", default=DEFAULT_RUNS_ROOT)
    ap.add_argument("--split", default=DEFAULT_SPLIT)
    ap.add_argument("--dataset_path", default=DEFAULT_DATASET)
    ap.add_argument("--feature_cache_path", default=DEFAULT_FEATURE_CACHE)
    ap.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--n_pos", type=int, default=500)
    ap.add_argument("--n_neg", type=int, default=500)
    ap.add_argument("--n_robust", type=int, default=200,
                    help="零替换稳健性检查使用的样本数（从主样本里抽子集）")
    ap.add_argument("--n_ligand_ctrl", type=int, default=200,
                    help="配体侧正对照的样本数")
    ap.add_argument("--n_null_draws", type=int, default=20, help="循环平移零假设重复次数")
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--sample_rng", type=int, default=0)
    ap.add_argument("--max_minutes", type=float, default=0.0, help=">0 时超时安全退出")
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="冒烟模式：少量样本，不做绘图")
    return ap


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    command = " ".join(sys.argv)
    _run(
        runs_root=args.runs_root,
        split=args.split,
        dataset_path=args.dataset_path,
        feature_cache_path=args.feature_cache_path,
        out_dir=args.out_dir,
        seeds=args.seeds,
        n_pos=args.n_pos,
        n_neg=args.n_neg,
        n_robust=args.n_robust,
        n_ligand_ctrl=args.n_ligand_ctrl,
        n_null_draws=args.n_null_draws,
        chunk=args.chunk,
        gpu=args.gpu,
        sample_rng=args.sample_rng,
        max_minutes=args.max_minutes,
        skip_existing=args.skip_existing,
        smoke=args.smoke,
        command=command,
    )


if __name__ == "__main__":
    main()
