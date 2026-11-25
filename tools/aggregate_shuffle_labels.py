#!/usr/bin/env python
"""Aggregate the label-shuffle null-control runs.

Reads every run in ``runs_poolfix/shflab_s*_*`` and reports:

  * pooled out-of-fold AUROC / AUPRC with a bootstrap 95% CI,
  * the no-skill baselines (AUROC 0.5, AUPRC = positive rate),
  * per-fold AUROC / AUPRC,
  * the training-loss trajectory (first -> last epoch per fold), which
    separates "the labels carry no signal" from "the model failed to fit".

Writes ``reports/shuffle_label_null/runs.csv`` and ``summary.json``.

Usage
-----
    python tools/aggregate_shuffle_labels.py
    ... --glob 'runs_poolfix/shflab_s*_20261112_140040'
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import statistics as stats
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

DEFAULT_GLOB = "runs_poolfix/shflab_s*_2026*"
OUT_DIR = Path("reports/shuffle_label_null")
BOOT = 500


def train_loss_trajectory(run_dir: Path) -> dict[int, tuple[float, float]]:
    """First and last epoch training loss per fold, parsed from the log."""
    tag = run_dir.name.rsplit("_2026", 1)[0]
    log = Path("tools/logs") / f"{tag}.log"
    if not log.exists():
        return {}
    txt = log.read_text(errors="ignore").replace("\n", "")
    found: dict[int, list[tuple[int, float]]] = {}
    for m in re.finditer(r"Fold (\d+) \| epoch (\d+)/\d+ \| loss=([\d.]+)", txt):
        found.setdefault(int(m.group(1)), []).append((int(m.group(2)), float(m.group(3))))
    out = {}
    for fold, seq in found.items():
        seq.sort()
        out[fold] = (seq[0][1], seq[-1][1])
    return out


def bootstrap_ci(y: np.ndarray, p: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = np.arange(len(y))
    vals = []
    for _ in range(BOOT):
        s = rng.choice(idx, len(idx), replace=True)
        if y[s].min() == y[s].max():
            continue
        vals.append(roc_auc_score(y[s], p[s]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--glob", default=DEFAULT_GLOB)
    ap.add_argument("--out_dir", default=str(OUT_DIR))
    ap.add_argument("--boot", type=int, default=BOOT)
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    rows = []
    for run in sorted(glob.glob(args.glob)):
        run_dir = Path(run)
        metrics_p = run_dir / "metrics.json"
        oof_p = run_dir / "oof_preds.csv"
        if not (metrics_p.exists() and oof_p.exists()):
            print(f"[skip] {run_dir.name}: incomplete")
            continue
        metrics = json.loads(metrics_p.read_text())
        cfg = metrics["config"]
        oof = pd.read_csv(oof_p)
        y = oof["label"].to_numpy()
        p = oof["prob"].to_numpy()
        pooled_auc = float(roc_auc_score(y, p))
        pooled_pr = float(average_precision_score(y, p))
        lo, hi = bootstrap_ci(y, p, rng)

        fold_rows = list(csv.DictReader((run_dir / "fold_metrics.csv").open()))
        fold_auc = [float(r["roc_auc"]) for r in fold_rows]
        fold_pr = [float(r["pr_auc"]) for r in fold_rows]
        traj = train_loss_trajectory(run_dir)

        rows.append(
            dict(
                run=run_dir.name,
                split=Path(cfg.get("idx_split_dir", "")).name,
                shuffle_seed=cfg.get("shuffle_labels"),
                model_seed=cfg.get("seed"),
                pooled_auroc=pooled_auc,
                pooled_auroc_lo=lo,
                pooled_auroc_hi=hi,
                pooled_auprc=pooled_pr,
                base_rate=float(y.mean()),
                fold_auroc=";".join(f"{v:.4f}" for v in fold_auc),
                fold_auprc=";".join(f"{v:.4f}" for v in fold_pr),
                mean_fold_auroc=stats.mean(fold_auc),
                mean_fold_auprc=stats.mean(fold_pr),
                train_loss_first=stats.mean(v[0] for v in traj.values()) if traj else None,
                train_loss_last=stats.mean(v[1] for v in traj.values()) if traj else None,
            )
        )

    if not rows:
        raise SystemExit("no complete runs found")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with (out_dir / "runs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    by_split = {}
    for split in sorted({r["split"] for r in rows}):
        sub = [r for r in rows if r["split"] == split]
        by_split[split] = dict(
            n_runs=len(sub),
            pooled_auroc_mean=stats.mean(r["pooled_auroc"] for r in sub),
            pooled_auroc_min=min(r["pooled_auroc"] for r in sub),
            pooled_auroc_max=max(r["pooled_auroc"] for r in sub),
            pooled_auprc_mean=stats.mean(r["pooled_auprc"] for r in sub),
            pooled_auprc_min=min(r["pooled_auprc"] for r in sub),
            pooled_auprc_max=max(r["pooled_auprc"] for r in sub),
            base_rate=sub[0]["base_rate"],
            all_ci_include_half=all(r["pooled_auroc_lo"] <= 0.5 <= r["pooled_auroc_hi"] for r in sub),
        )

    summary = dict(
        control="label-shuffle retraining (permuted Responsive, identical features/splits/arch)",
        reference_split_paths="splits/shuffle_<split>/fold*.csv (val membership identical to the real split)",
        by_split=by_split,
        runs=rows,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"{'run':34s} {'AUROC':>6s} {'95% CI':>17s} {'AUPRC':>6s} {'base':>6s} {'loss':>13s}")
    for r in rows:
        loss = f"{r['train_loss_first']:.3f}->{r['train_loss_last']:.3f}"
        ci = f"[{r['pooled_auroc_lo']:.4f},{r['pooled_auroc_hi']:.4f}]"
        print(f"{r['run'].rsplit('_2026',1)[0]:34s} {r['pooled_auroc']:6.4f} {ci:>17s} "
              f"{r['pooled_auprc']:6.4f} {r['base_rate']:6.4f} {loss:>13s}")
    print()
    for split, s in by_split.items():
        print(f"{split}: pooled AUROC {s['pooled_auroc_mean']:.4f} "
              f"({s['pooled_auroc_min']:.4f}-{s['pooled_auroc_max']:.4f}) | "
              f"AUPRC {s['pooled_auprc_mean']:.4f} "
              f"({s['pooled_auprc_min']:.4f}-{s['pooled_auprc_max']:.4f}) | "
              f"all CIs include 0.5: {s['all_ci_include_half']}")
    print(f"\nwrote {out_dir/'runs.csv'} and {out_dir/'summary.json'}")


if __name__ == "__main__":
    main()
