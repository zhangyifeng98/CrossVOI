#!/usr/bin/env python
"""Convert a run's ``folds.json`` into the ``idx,dataset`` CSVs that
``train.py --split_strategy idx`` reads.

兼容入口（P3 迁移）：核心逻辑位于 ``crossvoi.core.splits``。
本文件仅保留原有命令行参数与历史导出名。

Output layout (one file per fold, lexicographic order = fold order)::

    <out_dir>/<prefix>1.csv
    <out_dir>/<prefix>2.csv
    ...

Each file has two columns: ``idx`` (int) and ``dataset`` (``train`` / ``val``).

Usage
-----
    python tools/folds_json_to_idx_csv.py \
        --folds runs_poolfix/sequence_cv_seed1_20261024_185441/folds.json \
        --out_dir splits/shuffle_sequence_s1 --prefix fold
"""
import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from crossvoi.core.splits import fold_sort_key, run as _run  # noqa: E402,F401


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", required=True, help="path to a run's folds.json")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--prefix", default="fold")
    ap.add_argument("--overwrite", action="store_true")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    _run(
        folds=args.folds,
        out_dir=args.out_dir,
        prefix=args.prefix,
        overwrite=args.overwrite,
        command=" ".join(sys.argv),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
