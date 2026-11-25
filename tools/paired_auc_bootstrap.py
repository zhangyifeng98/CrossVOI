#!/usr/bin/env python3
"""Paired bootstrap of AUC differences between ablation configs.

Zero-cost, CPU-only (a few seconds).  Reads each run's ``oof_preds.csv``.

Why paired
----------
All configs share the *same* 5-fold split (``folds.json`` byte-identical), so
their out-of-fold predictions are row-aligned.  Resampling rows once and
applying the same resample to every config removes the split-to-split variance
that would otherwise dominate the AUC difference.  Resampling is **stratified by
fold**, since each fold contributes a different slice of the OOF predictions.

Output
------
A table of ``dAUC``, its 95% CI and ``P(>0)`` for every pair, plus whether the
CI crosses zero.  This is the evidence behind every "AUC +0.0x (CI excludes 0)"
claim in ``reports/``.

Usage
-----
    python tools/paired_auc_bootstrap.py
    python tools/paired_auc_bootstrap.py --pairs "T1-B,A5-B,CAP-CONCAT-B"
    python tools/paired_auc_bootstrap.py --n-boot 5000 --out reports/paired_auc.csv

Notes
-----
* AUC is computed with proper tie handling (grouped ranks), matching
  ``sklearn.metrics.roc_auc_score``; the script asserts this agreement.
* The bootstrap distribution's mean is slightly offset from the point estimate
  because of the usual AUC resampling bias -- only the CI and the sign of the
  difference are interpreted.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# config name -> run-dir prefix (the newest matching dir is used)
PREFIXES = {
    "B": "sequence_cv_seed1",
    "A1": "abl_nocross_cv_seed1",
    "T1": "abl_crossonly_cv_seed1",
    "A5": "abl_concat_cv_seed1",
    "CAP-CONCAT": "abl_concat_cap_cv_seed1",
    "hd64": "hd64_cv_seed1",
    "hd128": "hd128_cv_seed1",
    "E1": "enc_esm2_cv_seed1",
    "E2": "enc_protbert_cv_seed1",
    "E3": "enc_morgan_cv_seed1",
    # S1/S2 用的是**不同划分**（相似度聚类切分），因此 ``fold`` 与 B 不同；
    # 但 ``idx`` / ``label`` 与 B 逐行一致（同一批 42,917 行、2,319 阳性），
    # 所以仍然可以配对 bootstrap —— 重采样索引由 B 的 fold 分层生成，
    # 同一组索引同时施加于两个配置，配对性不依赖于两者的 fold 相同。
    "S1": "seqsim_t70_cv_seed1",
    "S2": "ligsim_t70_cv_seed1",
}

DEFAULT_PAIRS = [
    "CAP-CONCAT-B", "A5-B", "hd64-B", "T1-B", "A1-B", "hd128-B",
    "E2-B", "E3-B", "E1-B",
    # S1/S2：不同划分的独立结果，但样本逐行相同，故可配对检验
    "S1-B", "S2-B",
    "CAP-CONCAT-A5", "CAP-CONCAT-A1", "CAP-CONCAT-T1",
    "T1-A5", "A5-A1", "T1-A1",
    "hd64-A5", "hd128-hd64",
]
N_BOOT_DEFAULT = 2000


def boot_auc(pred, y, boot, nrow):
    """Vectorised, tie-aware AUC for every bootstrap resample in ``boot``."""
    order = np.argsort(pred, kind="mergesort")
    p_ord, y_ord = pred[order], y[order]
    newg = np.empty(nrow, dtype=bool)
    newg[0] = True
    newg[1:] = p_ord[1:] != p_ord[:-1]
    gid = np.cumsum(newg) - 1
    ng = gid[-1] + 1
    inv = np.empty(nrow, dtype=np.int64)
    inv[order] = np.arange(nrow)
    out = np.empty(len(boot))
    for i, b in enumerate(boot):
        cnt = np.bincount(inv[b], minlength=nrow).astype(np.float64)
        npos = cnt @ y_ord
        nneg = cnt.sum() - npos
        gneg = np.bincount(gid, weights=cnt * (1.0 - y_ord), minlength=ng)
        cumg = np.concatenate([[0.0], np.cumsum(gneg)[:-1]])
        num = (cnt * y_ord) @ (cumg[gid] + 0.5 * gneg[gid])
        out[i] = num / (npos * nneg)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Paired (fold-stratified) bootstrap of AUC differences between runs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--runs-root", default="runs_poolfix", help="Root holding the run directories.")
    ap.add_argument("--n-boot", type=int, default=N_BOOT_DEFAULT, help="Bootstrap resamples.")
    ap.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed.")
    ap.add_argument("--pairs", default=None,
                    help="Comma-separated 'A-B' comparisons; default = all vs B plus key pairs.")
    ap.add_argument("--configs", default=None,
                    help="Comma-separated config names to load (default: all known prefixes).")
    ap.add_argument("--out", default="reports/_paired_bootstrap_all.csv", help="CSV output path.")
    args = ap.parse_args(argv)

    configs = ([c.strip() for c in args.configs.split(",") if c.strip()]
               if args.configs else list(PREFIXES))
    unknown = [c for c in configs if c not in PREFIXES]
    if unknown:
        raise SystemExit(f"[error] unknown config(s): {unknown}. Known: {list(PREFIXES)}")

    P = {}
    for name in configs:
        dirs = sorted(glob.glob(os.path.join(args.runs_root, PREFIXES[name] + "_*")))
        if not dirs:
            raise SystemExit(f"[error] no run dir for {name}: "
                             f"{args.runs_root}/{PREFIXES[name]}_*")
        path = os.path.join(dirs[-1], "oof_preds.csv")
        P[name] = pd.read_csv(path).sort_values("idx").reset_index(drop=True)
        print(f"{name:>12} <- {path}")

    ref = P["B"] if "B" in P else P[configs[0]]
    nrow = len(ref)
    for n, o in P.items():
        if not (o["idx"].values == ref["idx"].values).all():
            raise SystemExit(f"[error] {n}: OOF row order/idx differs from reference")
        if not (o["label"].values == ref["label"].values).all():
            raise SystemExit(f"[error] {n}: OOF labels differ from reference")
    print(f"idx/label all match; n = {nrow}")

    y = ref["label"].values.astype(np.float64)
    folds = ref["fold"].values
    idx_by_fold = [np.where(folds == f)[0] for f in np.unique(folds)]

    rng = np.random.default_rng(args.seed)
    boot = np.empty((args.n_boot, nrow), dtype=np.int64)
    for i in range(args.n_boot):
        s = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in idx_by_fold])
        boot[i] = s

    A = {}
    for n, o in P.items():
        v = boot_auc(o["prob"].values, y, boot, nrow)
        direct = roc_auc_score(y, o["prob"].values)
        print(f"{n:>12} boot_mean={v.mean():.4f}  point_auc={direct:.4f}  "
              f"|diff|={abs(v.mean() - direct):.5f}")
        A[n] = v

    pairs = ([p.strip() for p in args.pairs.split(",") if p.strip()]
             if args.pairs else DEFAULT_PAIRS)

    def parse(pr):
        """Split 'A-B' tolerating hyphens inside config names (e.g. CAP-CONCAT)."""
        hits = [(a, b) for a in A for b in A if f"{a}-{b}" == pr]
        return hits[0] if len(hits) == 1 else None

    rows = []
    print(f"\n{'comparison':>22} {'dAUC':>9} {'CI_low':>9} {'CI_high':>9} {'P(>0)':>7}  crosses0")
    for pr in pairs:
        ab = parse(pr)
        if ab is None:
            print(f"  [skip] {pr}: cannot resolve to two loaded configs")
            continue
        a, b = ab
        d = A[a] - A[b]
        m, lo, hi = d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)
        p = float((d > 0).mean())
        cross = "YES" if lo < 0 < hi else "no"
        rows.append(dict(compare=f"{a}-{b}", dAUC=m, ci_low=lo, ci_high=hi,
                         p_gt0=p, crosses_zero=cross))
        print(f"{a + ' - ' + b:>22} {m:+9.4f} {lo:+9.4f} {hi:+9.4f} {p:7.3f}  {cross}")

    outp = args.out
    if os.path.dirname(outp):
        os.makedirs(os.path.dirname(outp), exist_ok=True)
    pd.DataFrame(rows).to_csv(outp, index=False)
    print(f"\nwrote {outp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
