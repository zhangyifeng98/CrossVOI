# -*- coding: utf-8 -*-
"""配体置换探针：模型的**预测**在多大程度上依赖配体身份？

兼容入口（P3 迁移）：核心逻辑位于 ``crossvoi.probes.ligand_swap``。
本文件仅保留原有命令行参数与历史导出名，便于既有脚本/文档直接调用。

USAGE
-----
    python tools/ligand_swap_probe.py --dry_run
    python tools/ligand_swap_probe.py --seeds 1 --limit 5 --out_dir tmp/swap_smoke
    python tools/ligand_swap_probe.py --out_dir reports/ligand_swap
    python tools/ligand_swap_probe.py --analyze_only --out_dir reports/ligand_swap

OUTPUTS
-------
``<out_dir>/shards/<model>_seed<S>_fold<K>.npz``
``<out_dir>/metrics.json``
``<out_dir>/REPORT.md``
``<out_dir>/run_meta.json``
"""

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from crossvoi.core.data import (  # noqa: E402,F401
    ensure_key,
    load_feature_cache,
    usable_ligands,
)
from crossvoi.core.model import (  # noqa: E402,F401
    build_arch_config,
    build_shards,
    discover_runs,
    load_model,
    load_run_config,
    log,
)
from crossvoi.core.progress import ProgressBar  # noqa: E402,F401
from crossvoi.probes.ligand_swap import (  # noqa: E402,F401
    COND_FOREIGN,
    COND_LABEL,
    COND_ORIG,
    COND_PROT,
    COND_SELF,
    CONDITIONS,
    DEFAULT_DATASET,
    DEFAULT_FEATURE_CACHE,
    DEFAULT_OUT_DIR,
    DEFAULT_RUNS_ROOT,
    DEFAULT_SPECS,
    PERM_NAMES,
    analyse,
    build_context,
    build_groups,
    expand_triples,
    load_oof,
    load_shards,
    parse_specs,
    resolve_device,
    roc_auc,
    run_batch,
    run_shard,
    stat,
    stratified_subsample,
    write_report,
    run as _run,
)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="配体置换探针：预测在多大程度上依赖配体身份",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--runs_root", default=DEFAULT_RUNS_ROOT)
    p.add_argument("--feature_cache", default=DEFAULT_FEATURE_CACHE)
    p.add_argument("--dataset_path", default=DEFAULT_DATASET)
    p.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--specs", nargs="+", default=DEFAULT_SPECS,
                   help="模型规格列表，格式 '<标签>=<run 前缀>:<seed,seed,...>'")

    p.add_argument("--seeds", default="1,2,3,4,5",
                   help="仅在这些 seed 上运行（与 --specs 里的 seed 取交集）")
    p.add_argument("--limit", type=int, default=0,
                   help="每个 shard 只处理前 N 个蛋白（0 = 全部），冒烟用")
    p.add_argument("--max_ligands", type=int, default=4,
                   help="每个蛋白最多取几个阳性配体作为 orig 组")
    p.add_argument("--n_swap", type=int, default=3,
                   help="每个条件每种替换采几个目标")

    p.add_argument("--perm_rows", type=int, default=2000,
                   help="整列置换 AUC 每个 fold 抽多少行（0 = 全部验证行）")
    p.add_argument("--no_perm", action="store_true", help="跳过整列置换 AUC 部分")

    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--gpu_fraction", type=float, default=0.35)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--sample_seed", type=int, default=0)
    p.add_argument("--max_minutes", type=float, default=0.0)
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--analyze_only", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    _run(
        runs_root=args.runs_root,
        feature_cache=args.feature_cache,
        dataset_path=args.dataset_path,
        out_dir=args.out_dir,
        specs=args.specs,
        seeds=args.seeds,
        limit=args.limit,
        max_ligands=args.max_ligands,
        n_swap=args.n_swap,
        perm_rows=args.perm_rows,
        no_perm=args.no_perm,
        gpu=args.gpu,
        device=args.device,
        gpu_fraction=args.gpu_fraction,
        batch_size=args.batch_size,
        sample_seed=args.sample_seed,
        max_minutes=args.max_minutes,
        skip_existing=args.skip_existing,
        analyze_only=args.analyze_only,
        dry_run=args.dry_run,
        command=" ".join(sys.argv),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
