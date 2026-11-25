#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Convert AUROC (or a saved OOF prediction file) into information bits and
compare it against the label entropy.

Why
---
A classifier's discriminative power is often reported only as AUROC. AUROC is
an ordinal statistic: it says how well the score *ranks* positives above
negatives, but not how much information about the label the score actually
carries. This tool maps AUROC to a mutual-information estimate in bits, which
makes it comparable to the label entropy H(Y) and to capacity-like quantities
(effective rank, parameter count, channel width).

Two estimators are provided so the result can be cross-checked:

A. **Binormal model.** Assume S | Y=0 ~ N(0, 1) and S | Y=1 ~ N(d, 1); then
   ``AUC = Phi(d / sqrt(2))`` and

       I(S; Y) = H(Y) - E_S[ H_b( P(Y=1 | S) ) ]

   evaluated by numerical integration. The absolute value depends on the
   equal-variance Gaussian assumption, but the mapping is monotone, so any
   *ordering* conclusion is assumption-free.

B. **Empirical binning.** Split the scores into ``k`` equal-frequency bins and
   compute the conditional entropy from the empirical positive rate per bin,
   with a Miller-Madow bias correction. No distributional assumption.

Agreement between the two (typically within a few 1e-3 bit) is a sanity check on
the binormal mapping.

Usage
-----
Evaluate one or more saved OOF prediction files::

    python tools/info_theory_probe.py \
        --preds runs/random_cv_seed1/oof_preds.csv \
        --preds runs/sequence_cv_seed1/oof_preds.csv \
        --label-csv data/Origin_data.csv --protein-col OR --ligand-col SMILES

Each ``--preds`` file must contain a ``label`` column (0/1) and a ``prob``
column. The name used in the output defaults to the parent directory name.

Feed raw AUROCs instead (no per-sample data, so only the binormal estimator is
available)::

    python tools/info_theory_probe.py --aucs random=0.912,sequence=0.884 \
        --pos-rate 0.054

``--label-csv`` is optional. When given, it is used to compute the label entropy,
the positive rate, the number of duplicate (protein, ligand) keys and the number
of replicate groups with mixed labels -- i.e. how much of H(Y) could in principle
be explained versus how much is irreducible.

Outputs (in ``--out``, default ``reports/info_theory``):

* ``bits_per_input.csv`` -- per-input AUROC, binned estimate, binormal estimate,
  bits as a fraction of H(Y);
* ``exchange_rate.csv`` -- dI/dAUC over an AUROC grid, i.e. how many bits one
  AUROC point is worth near a given operating point;
* ``summary.json`` -- label structure, estimators, Fano lower bound on error.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

N_BINS = 20
GRID = 20001


# --------------------------------------------------------------------------- #
# Core quantities (imported by ``_instr_common.py``)
# --------------------------------------------------------------------------- #
def h_bin(p):
    """Binary entropy in bits."""
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def mi_binormal(auc: float, p1: float) -> float:
    """I(S; Y) in bit/sample under the equal-variance binormal model."""
    d = norm.ppf(auc) * np.sqrt(2.0)
    s = np.linspace(d - 9.0, 9.0, GRID)
    f1 = norm.pdf(s - d)
    f0 = norm.pdf(s)
    post = p1 * f1 / (p1 * f1 + (1.0 - p1) * f0)
    hcond = np.trapz(h_bin(post) * (p1 * f1 + (1.0 - p1) * f0), s)
    return float(h_bin(p1) - hcond)


def fano_pe(h_cond: float) -> float:
    """Binary Fano bound: H(Y|S) <= H_b(P_e) => P_e >= H_b^{-1}(H(Y|S))."""
    from scipy.optimize import brentq

    h_cond = float(np.clip(h_cond, 0.0, 1.0 - 1e-12))
    if h_cond <= 0:
        return 0.0
    return float(brentq(lambda x: float(h_bin(x)) - h_cond, 1e-9, 0.5))


def mi_binned(y: np.ndarray, s: np.ndarray, k: int = N_BINS) -> tuple[float, float]:
    """Empirical binned mutual information with Miller-Madow correction."""
    y = np.asarray(y)
    s = np.asarray(s)
    edges = np.unique(np.quantile(s, np.linspace(0, 1, k + 1)))[1:-1]
    b = np.digitize(s, edges)
    hy = float(h_bin(y.mean()))
    hc = 0.0
    for v in np.unique(b):
        m = b == v
        hc += m.mean() * float(h_bin(y[m].mean()))
    nb = max(2, len(edges) + 1)
    mm = (nb - 1) / (2 * len(y) * np.log(2))
    return hy - hc, hy - hc + mm


def auc_rank(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUC with tie handling (no sklearn dependency)."""
    y = np.asarray(y)
    s = np.asarray(s)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sum_ranks = np.bincount(inv, weights=ranks)
    ranks = (sum_ranks / cnt)[inv]
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# --------------------------------------------------------------------------- #
# Label structure
# --------------------------------------------------------------------------- #
def label_structure(path: Path, label_col: str, protein_col: str | None,
                    ligand_col: str | None) -> dict:
    df = pd.read_csv(path)
    if label_col not in df.columns:
        raise SystemExit(f"{path}: no column {label_col!r}")
    y = df[label_col].to_numpy()
    p1 = float(y.mean())
    out = {
        "source": str(path),
        "n_rows": int(len(y)),
        "n_pos": int(y.sum()),
        "pos_rate": p1,
        "H_Y_bit": float(h_bin(p1)),
        "total_label_bits": float(h_bin(p1) * len(y)),
    }
    if protein_col and ligand_col and protein_col in df.columns and \
            ligand_col in df.columns:
        grp = df.groupby([protein_col, ligand_col])[label_col].agg(["size", "mean"])
        rep = grp[grp["size"] > 1]
        mixed = rep[(rep["mean"] > 0) & (rep["mean"] < 1)]
        out.update({
            "n_distinct_pairs": int(len(df[[protein_col, ligand_col]]
                                       .drop_duplicates())),
            "n_replicate_groups": int(len(rep)),
            "n_replicate_rows": int(rep["size"].sum()),
            "n_mixed_label_groups": int(len(mixed)),
            "note": ("Replicates with conflicting labels bound the irreducible "
                     "entropy: with very few such groups H(Y|X) cannot be "
                     "estimated, so I(X;Y) has an upper bound of H(Y)."),
        })
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preds", action="append", default=[],
                    help="OOF CSV with 'label' and 'prob' columns (repeatable)")
    ap.add_argument("--name", action="append", default=[],
                    help="Names for --preds, in order (default: directory name)")
    ap.add_argument("--aucs", default=None,
                    help="Comma-separated name=auc pairs, e.g. a=0.91,b=0.88")
    ap.add_argument("--label-csv", default=None,
                    help="CSV used to compute label entropy and duplication")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--protein-col", default=None)
    ap.add_argument("--ligand-col", default=None)
    ap.add_argument("--pos-rate", type=float, default=None,
                    help="Positive rate for --aucs mode (default: from label CSV)")
    ap.add_argument("--out", default="reports/info_theory")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    label = None
    if args.label_csv:
        label = label_structure(Path(args.label_csv), args.label_col,
                                args.protein_col, args.ligand_col)
        p1 = label["pos_rate"]
    else:
        p1 = args.pos_rate if args.pos_rate is not None else 0.5
    HY = float(h_bin(p1))

    rows = []
    for i, path in enumerate(args.preds):
        d = pd.read_csv(path)
        missing = {"label", "prob"} - set(d.columns)
        if missing:
            raise SystemExit(f"{path}: missing columns {sorted(missing)}")
        y = d["label"].to_numpy()
        s = d["prob"].to_numpy()
        if args.pos_rate is None and args.label_csv is None:
            p1 = float(y.mean())
            HY = float(h_bin(p1))
        name = args.name[i] if i < len(args.name) else Path(path).parent.name
        auc = auc_rank(y, s)
        i_raw, i_mm = mi_binned(y, s)
        i_bin = mi_binormal(auc, p1)
        rows.append({
            "input": name, "source": str(path), "n": int(len(y)),
            "pos_rate": p1, "auc": auc,
            "I_binned_bit": i_raw, "I_binned_mm_bit": i_mm,
            "I_binormal_bit": i_bin, "abs_diff_bit": abs(i_bin - i_mm),
            "frac_of_HY": i_bin / HY if HY > 0 else float("nan"),
            "bits_total": i_bin * len(y),
        })

    if args.aucs:
        for item in args.aucs.split(","):
            if not item.strip():
                continue
            name, val = item.split("=")
            auc = float(val)
            i_bin = mi_binormal(auc, p1)
            rows.append({
                "input": name.strip(), "source": "auc", "n": np.nan,
                "pos_rate": p1, "auc": auc,
                "I_binned_bit": np.nan, "I_binned_mm_bit": np.nan,
                "I_binormal_bit": i_bin, "abs_diff_bit": np.nan,
                "frac_of_HY": i_bin / HY if HY > 0 else float("nan"),
                "bits_total": np.nan,
            })

    if not rows:
        raise SystemExit("nothing to do: pass --preds and/or --aucs")

    bits = pd.DataFrame(rows)
    bits.to_csv(out / "bits_per_input.csv", index=False)

    # Exchange rate dI/dAUC across a grid.
    fx = []
    for a in np.arange(0.55, 0.991, 0.01):
        lo = mi_binormal(float(a) - 0.005, p1)
        hi = mi_binormal(float(a) + 0.005, p1)
        d = (hi - lo) / 0.01
        fx.append({"auc": float(a), "dI_dAUC_bit_per_unit": d,
                   "bit_per_0.01_auc": d * 0.01,
                   "pct_HY_per_0.01_auc": d * 0.01 / HY if HY > 0 else np.nan})
    pd.DataFrame(fx).to_csv(out / "exchange_rate.csv", index=False)

    summary = {
        "label": label,
        "pos_rate_used": p1,
        "H_Y_bit_used": HY,
        "inputs": bits.to_dict(orient="records"),
        "estimators": {
            "binormal": "equal-variance Gaussian; monotone in AUROC",
            "binned": f"{N_BINS} equal-frequency bins, Miller-Madow corrected",
        },
        "fano_check": [
            {"input": r["input"], "H_Y_given_S_bit": HY - r["I_binormal_bit"],
             "P_e_lower_bound": fano_pe(HY - r["I_binormal_bit"]),
             "accuracy_upper_bound": 1 - fano_pe(HY - r["I_binormal_bit"])}
            for r in rows
        ],
        "note": ("The Fano bound is loose; it is a consistency check that the "
                 "reported information is compatible with the observed error."),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"wrote {out}/bits_per_input.csv, exchange_rate.csv, summary.json")


if __name__ == "__main__":
    main()
