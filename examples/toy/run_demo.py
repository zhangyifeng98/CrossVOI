#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run the complete toy pipeline on CPU: extract -> metrics -> report.

Steps
-----
1. Train two 3-fold sequence-CV models on the synthetic toy data.
2. Extract ligand->protein cross-attention from every fold checkpoint
   (``tools/extract_multi_attention.py``).
3. Aggregate the per-(seed, fold) shards into per-protein profiles
   (``tools/aggregate_attention.py``).
4. Run the reproducibility diagnostics on the raw shards
   (``tools/attention_reproducibility.py``).
5. Rebuild the prediction metrics and markdown report from the CV run
   (``tools/cv_report.py``).

Everything runs on CPU in about a minute. Usage (from ``project/``)::

    python examples/toy/run_demo.py
    python examples/toy/run_demo.py --out-dir /tmp/toy_demo
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOY_DIR = Path(__file__).resolve().parent


def run(cmd: list[str], cwd: Path, env: dict[str, str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="runs_toy_demo",
                    help="Directory for all demo outputs (wiped at start).")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--n-splits", type=int, default=3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    args = ap.parse_args(argv)

    py = sys.executable
    dataset = TOY_DIR / "toy_dataset.csv"
    features = TOY_DIR / "toy_features.npz"
    if not dataset.exists() or not features.exists():
        run([py, str(TOY_DIR / "make_toy_data.py")], PROJECT_ROOT, os.environ.copy())

    out = Path(args.out_dir)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    if out.exists():
        shutil.rmtree(out)
    runs_root = out / "runs"
    attn_root = out / "attn"
    agg_dir = out / "aggregated_attention"
    repro_dir = out / "reproducibility"
    report_dir = out / "cv_report"

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["MPLBACKEND"] = "Agg"

    # 1. Train CV models. The run name follows the <split>_cv_seed<N> convention
    #    expected by extract_multi_attention.py.
    for seed in args.seeds:
        run(
            [
                py, "train.py",
                "--dataset_path", str(dataset),
                "--feature_cache_path", str(features),
                "--split_strategy", "sequence",
                "--cross_validation",
                "--n_splits", str(args.n_splits),
                "--epochs", str(args.epochs),
                "--batch_size", "32",
                "--hidden_dim", "64",
                "--fc_hidden_dims", "64",
                "--seed", str(seed),
                "--run_name", f"sequence_cv_seed{seed}",
                "--output_dir", str(runs_root),
                "--tensorboard_dir", str(out / "tb"),
            ],
            PROJECT_ROOT, env,
        )

    # 2. Extract ligand->protein cross-attention from every checkpoint.
    run(
        [
            py, "tools/extract_multi_attention.py",
            "--attention_kind", "ligand_cross",
            "--runs_root", str(runs_root),
            "--feature_cache", str(features),
            "--dataset_path", str(dataset),
            "--device", "cpu",
            "--out_dir", str(attn_root),
        ],
        PROJECT_ROOT, env,
    )
    shard_dir = attn_root / "ligand_cross_positive"

    # 3. Aggregate shards into per-protein profiles.
    run(
        [
            py, "tools/aggregate_attention.py",
            "--input_dir", str(shard_dir),
            "--out_dir", str(agg_dir),
            "--strategy", "cv",
            "--min_seeds", str(len(args.seeds)),
            "--top_k", "5",
        ],
        PROJECT_ROOT, env,
    )

    # 4. Reproducibility diagnostics on the raw shards.
    run(
        [
            py, "tools/attention_reproducibility.py",
            "--input_dir", str(shard_dir),
            "--out_dir", str(repro_dir),
            "--windows", "1,3,5,10",
        ],
        PROJECT_ROOT, env,
    )

    # 5. Prediction metrics and markdown report for the first seed's CV run.
    first_run = sorted(runs_root.glob("sequence_cv_seed1_*"))
    if not first_run:
        first_run = sorted(runs_root.glob(f"sequence_cv_seed{args.seeds[0]}_*"))
    run(
        [
            py, "tools/cv_report.py",
            "--run_dir", str(first_run[0]),
            "--dataset_path", str(dataset),
            "--out_dir", str(report_dir),
            "--n_bootstrap", "200",
        ],
        PROJECT_ROOT, env,
    )

    print("\nToy pipeline finished. Key outputs:")
    for path in (
        agg_dir / "report.md",
        agg_dir / "protein_summary.csv",
        agg_dir / "seed_agreement.csv",
        repro_dir / "reproducibility.md",
        report_dir / "cv_report.md",
        report_dir / "per_split_summary.csv",
    ):
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
