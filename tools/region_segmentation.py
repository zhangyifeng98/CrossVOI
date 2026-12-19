# -*- coding: utf-8 -*-
"""无监督区段发现：注意力能不能把蛋白切成**跨 seed 可复现**的片段？

兼容 CLI：核心实现位于 :mod:`crossvoi.probes.region_segmentation`。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from crossvoi.core.attention_io import load_attention, load_attention_layers  # noqa: E402,F401
from crossvoi.core.model import log  # noqa: E402,F401
from crossvoi.metrics.scales import block_mean  # noqa: E402,F401
from crossvoi.probes.region_segmentation import (  # noqa: E402,F401
    DEFAULT_ATTN_ROOT,
    DEFAULT_KIND,
    DEFAULT_OUT_DIR,
    _stats,
    adjusted_rand,
    boundary_f1,
    build_partner_map,
    dp_segment,
    labels_from_breaks,
    make_figure,
    run as _run,
    scan,
    write_report,
    write_tables,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="注意力谱的无监督分段跨 seed 可复现性",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--attn_root", default=DEFAULT_ATTN_ROOT)
    p.add_argument("--kind", default=DEFAULT_KIND)
    p.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--windows", type=int, nargs="*", default=[5, 10, 20])
    p.add_argument("--ks", type=int, nargs="*", default=[2, 3, 4])
    p.add_argument("--max_blocks", type=int, default=80,
                   help="块数超过此值直接跳过（DP 是 K^2 的）")
    p.add_argument("--min_length", type=int, default=100,
                   help="蛋白长度下限；太短的蛋白连 2 段都切不出来")
    p.add_argument("--partner_tol", type=int, default=5)
    p.add_argument("--n_shift_draws", type=int, default=8,
                   help="循环平移零假设每个蛋白的抽样次数（全枚举太贵）")
    p.add_argument("--max_pairs_obs", type=int, default=10,
                   help="每个蛋白参与 ARI 统计的 seed 对数上限")
    p.add_argument("--max_pairs_mismatch", type=int, default=2,
                   help="每个蛋白做换蛋白对照的 seed 对数上限")
    p.add_argument("--n_random_partitions", type=int, default=50,
                   help="随机分段的 ARI 参照（验证 ARI 的实现与零期望）")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--block_mode", default="floor", choices=("floor", "ceil"))
    p.add_argument("--prior_mode", nargs="*", default=["none", "position"],
                   choices=("none", "position"),
                   help="position：先减掉两折绝对位置先验再分段（去共享位置模板）；"
                        "none：直接在原谱上分段。两个都给时会同时输出、便于对照")
    p.add_argument("--report_only", action="store_true",
                   help="只读已有的 summary.json 重新生成 tables/figure/REPORT，"
                        "不重算分段（改报告口径时用，省一次完整扫描）")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    _run(
        attn_root=args.attn_root,
        kind=args.kind,
        out_dir=args.out_dir,
        windows=args.windows,
        ks=args.ks,
        max_blocks=args.max_blocks,
        min_length=args.min_length,
        partner_tol=args.partner_tol,
        n_shift_draws=args.n_shift_draws,
        max_pairs_obs=args.max_pairs_obs,
        max_pairs_mismatch=args.max_pairs_mismatch,
        n_random_partitions=args.n_random_partitions,
        limit=args.limit,
        seed=args.seed,
        block_mode=args.block_mode,
        prior_mode=args.prior_mode,
        report_only=args.report_only,
        command=" ".join(sys.argv),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
