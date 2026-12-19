# -*- coding: utf-8 -*-
"""Convert AUROC (or saved OOF predictions) into information bits and compare
against the label entropy.

Two estimators are provided so the result can be cross-checked:

A. **Binormal model** — assume S|Y=0 ~ N(0,1), S|Y=1 ~ N(d,1); then
   ``AUC = Phi(d/sqrt(2))`` and ``I(S;Y) = H(Y) - E_S[H_b(P(Y=1|S))]``.
B. **Empirical binning** — equal-frequency bins with Miller-Madow correction.

Outputs (in ``out``, default ``reports/info_theory``)
-----------------------------------------------------
``bits_per_input.csv``   per-input AUROC and bit estimates
``exchange_rate.csv``    dI/dAUC over an AUROC grid
``summary.json``         label structure, estimators, Fano lower bound
``run_meta.json``        provenance manifest
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from crossvoi.core import schema
from crossvoi.core.artifacts import ensure_dir
from crossvoi.metrics.info import (
    N_BINS,
    auc_rank,
    fano_pe,
    h_bin,
    mi_binned,
    mi_binormal,
)


# ---------------------------------------------------------------------------
# Label structure
# ---------------------------------------------------------------------------
def label_structure(path: Path, label_col: str, protein_col: Optional[str],
                    ligand_col: Optional[str]) -> dict:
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


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run(
    preds: Sequence[str] = (),
    names: Sequence[str] = (),
    aucs: Optional[str] = None,
    label_csv: Optional[str] = None,
    label_col: str = "label",
    protein_col: Optional[str] = None,
    ligand_col: Optional[str] = None,
    pos_rate: Optional[float] = None,
    out: str = "reports/info_theory",
    command: Optional[str] = None,
) -> dict:
    """Write the AUROC→bits conversion output directory."""
    out_path = ensure_dir(out)

    label = None
    if label_csv:
        label = label_structure(Path(label_csv), label_col,
                                protein_col, ligand_col)
        p1 = label["pos_rate"]
    else:
        p1 = pos_rate if pos_rate is not None else 0.5
    HY = float(h_bin(p1))

    rows: List[dict] = []
    for i, path in enumerate(preds):
        d = pd.read_csv(path)
        missing = {"label", "prob"} - set(d.columns)
        if missing:
            raise SystemExit(f"{path}: missing columns {sorted(missing)}")
        y = d["label"].to_numpy()
        s = d["prob"].to_numpy()
        if pos_rate is None and label_csv is None:
            p1 = float(y.mean())
            HY = float(h_bin(p1))
        name = names[i] if i < len(names) else Path(path).parent.name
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

    if aucs:
        for item in aucs.split(","):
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
    bits.to_csv(out_path / "bits_per_input.csv", index=False)

    # Exchange rate dI/dAUC across a grid.
    fx = []
    for a in np.arange(0.55, 0.991, 0.01):
        lo = mi_binormal(float(a) - 0.005, p1)
        hi = mi_binormal(float(a) + 0.005, p1)
        d = (hi - lo) / 0.01
        fx.append({"auc": float(a), "dI_dAUC_bit_per_unit": d,
                   "bit_per_0.01_auc": d * 0.01,
                   "pct_HY_per_0.01_auc": d * 0.01 / HY if HY > 0 else np.nan})
    pd.DataFrame(fx).to_csv(out_path / "exchange_rate.csv", index=False)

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
    (out_path / "summary.json").write_text(
        json.dumps(summary, indent=2, default=float), encoding="utf-8")
    schema.write_manifest(
        out_path,
        schema.build_manifest(
            "info_theory",
            probe="info_theory_probe",
            config={
                "label_col": label_col, "protein_col": protein_col,
                "ligand_col": ligand_col, "pos_rate": pos_rate,
                "aucs": aucs, "n_preds": len(preds),
            },
            command=command,
            inputs={
                "preds": list(preds),
                "label_csv": label_csv,
            },
        ),
    )
    print(f"wrote {out_path}/bits_per_input.csv, exchange_rate.csv, summary.json")
    return summary


__all__ = [
    "auc_rank",
    "fano_pe",
    "h_bin",
    "label_structure",
    "mi_binned",
    "mi_binormal",
    "run",
]
