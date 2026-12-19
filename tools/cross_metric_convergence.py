#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""跨指标收敛：注意力区域是否与"模型真正依赖的区域"重合？

Thin CLI wrapper around :mod:`crossvoi.probes.convergence`.

DESIGN
------
对每个遮挡样本（蛋白 P、配体 L、标签 y）与每个 seed s：

    aligned   r( attn[P, s](w) ,  |Δ|[sample, s](w) )
    mismatch  r( attn[Q, s](w) ,  |Δ|[sample, s](w) )      Q = 长度匹配的另一个蛋白
    shift     r( attn[P, s](w) ,  circshift(|Δ|[sample, s])(w) )   n_draws 次

另加位置先验残差化版本（``residual``）：把两个谱各自对它自己的位置先验做
最小二乘残差化（先验在**另一半**样本上估计，避免泄漏），再求相关。

OUTPUTS
-------
``<out_dir>/summary.json`` / ``tables.md`` / ``REPORT.md`` / ``convergence_curve.png``
``<out_dir>/run_meta.json``（provenance manifest）

USAGE
-----
    python tools/cross_metric_convergence.py --out_dir reports/cross_metric
    python tools/cross_metric_convergence.py --kinds protein_self ligand_cross_positive
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from crossvoi.metrics.scales import (  # noqa: E402,F401
    DEFAULT_WINDOWS,
    block_mean,
    pearson,
    summarize_scan,
)
from crossvoi.probes.convergence import (  # noqa: E402,F401
    DEFAULT_ATTN_ROOT,
    DEFAULT_FEATURE_CACHE,
    DEFAULT_OCC,
    DEFAULT_OUT_DIR,
    DEFAULT_SAMPLE_INDEX,
    build_partner_map,
    build_prior,
    half_masks,
    load_attention_index,
    make_figure,
    read_sample_index,
    residualize,
    sample_mean_abs,
    scan_kind,
    write_report,
    write_tables,
    run as _run,
)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="注意力 ↔ 遮挡的跨指标收敛（floor 分块 + 错配控制 + 位置先验残差化）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--occlusion_npz", default=DEFAULT_OCC)
    p.add_argument("--sample_index", default=DEFAULT_SAMPLE_INDEX)
    p.add_argument("--attn_root", default=DEFAULT_ATTN_ROOT)
    p.add_argument("--feature_cache", default=DEFAULT_FEATURE_CACHE)
    p.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--kinds", nargs="*",
                   default=["protein_self", "ligand_cross_positive"])
    p.add_argument("--windows", default=None, help="逗号分隔，默认 1,2,5,10,20,50")
    p.add_argument("--block_mode", default="floor", choices=("floor", "ceil"))
    p.add_argument("--n_null_draws", type=int, default=200)
    p.add_argument("--partner_tol", type=int, default=5)
    p.add_argument("--max_samples", type=int, default=0, help="0 = 全部")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threshold", type=float, default=0.0,
                   help="只保留遮挡效应量高于此值的 (样本,残基)，默认保留全部")
    p.add_argument("--report_only", action="store_true",
                   help="只读已有 summary.json 重生成 tables/figure/REPORT，"
                        "不重算扫描")
    p.add_argument("--dump_pairs", default="",
                   help="非空则把逐 (样本, seed) 的观测 r 及其对应 seed/label "
                        "存成 npz 到该路径（供单图脚本使用）")
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    windows = (tuple(int(x) for x in args.windows.split(","))
               if args.windows else None)
    _run(
        occlusion_npz=args.occlusion_npz,
        sample_index=args.sample_index,
        attn_root=args.attn_root,
        feature_cache=args.feature_cache,
        out_dir=args.out_dir,
        kinds=args.kinds,
        windows=windows,
        block_mode=args.block_mode,
        n_null_draws=args.n_null_draws,
        partner_tol=args.partner_tol,
        max_samples=args.max_samples,
        seed=args.seed,
        threshold=args.threshold,
        report_only=args.report_only,
        dump_pairs=args.dump_pairs,
        command=" ".join(sys.argv),
    )


if __name__ == "__main__":
    main()
