#!/usr/bin/env python
"""2x2 factorial: protein representation x attention.

The four cells of the design on one split (default: `sequence`: no protein is
shared between train and test, so there is no identity shortcut):

                 attention ON          attention OFF
    ProtT5       full model            CAP-CONCAT
    one-hot      21-d + attention      21-d + CAP-CONCAT

Within each column the two cells differ *only* in ``protein_projection``
input width (1024 vs 21 -> 256), so the comparison is capacity matched by
construction (verified from the checkpoints, -256,768 parameters).

Reported quantities
-------------------
``d_attn(prot)``  = AUC(attn ON) - AUC(attn OFF)   at that protein side
``d_feat(attn)``  = AUC(ProtT5)  - AUC(one-hot)    at that attention setting
``interaction``   = d_feat(ON) - d_feat(OFF)
                  = d_attn(onehot) - d_attn(ProtT5)   (identical by algebra)

Reading: interaction ~ 0 => the two knobs act independently (effects add on
the logit/log-odds-free AUROC scale); interaction > 0 => attention reduces the
representation gap (substitutes); interaction < 0 => attention widens it
(complements).  The point estimate alone is not enough: the CI is what
decides, because each cell is a single seed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from crossvoi.core import schema

ROOT = str(Path(__file__).resolve().parents[2])

# run tag -> (directory, protein representation label, attention label)
CELLS = {
    "prot5_attn": ("sequence_cv_seed1_20261024_185441", "ProtT5", "on"),
    "prot5_noattn": ("abl_concat_cap_cv_seed1_20261029_213012", "ProtT5", "off"),
    "onehot_attn": ("onehot_sequence_cv_seed1_20261111_190905", "one-hot", "on"),
    "onehot_noattn": (
        "onehot_noattn_sequence_cv_seed1_20261112_125002",
        "one-hot",
        "off",
    ),
}

OUT_DIR = os.path.join(ROOT, "reports", "factorial")


def load_oof(run_dir, runs_root=None):
    root = ROOT if runs_root is None else runs_root
    path = os.path.join(root, "runs_poolfix", run_dir, "oof_preds.csv")
    df = pd.read_csv(path)
    df = df.sort_values("idx").reset_index(drop=True)
    return df


def metrics(y, p):
    return roc_auc_score(y, p), average_precision_score(y, p)


def run(
    split="sequence",
    n_boot=2000,
    seed=0,
    out_dir=None,
    runs_root=None,
    command=None,
):
    if out_dir is None:
        out_dir = OUT_DIR

    frames = {k: load_oof(v[0], runs_root=runs_root) for k, v in CELLS.items()}

    # the design only makes sense on identical rows
    ref = frames["prot5_attn"]
    for key, df in frames.items():
        if len(df) != len(ref) or not np.array_equal(df["idx"].values, ref["idx"].values):
            raise SystemExit(
                f"[abort] {key} does not share the row set / order of prot5_attn"
            )
        if not np.array_equal(df["label"].values, ref["label"].values):
            raise SystemExit(f"[abort] {key} has different labels")

    y = ref["label"].values.astype(int)
    prob = {k: v["prob"].values.astype(float) for k, v in frames.items()}

    rows = []
    for key, (run_dir, prot, attn) in CELLS.items():
        auc, pr = metrics(y, prob[key])
        rows.append(
            dict(cell=key, protein=prot, attention=attn, run_dir=run_dir,
                 n=len(y), roc_auc=auc, pr_auc=pr)
        )
    cells = pd.DataFrame(rows)

    a = prob["prot5_attn"]
    b = prob["prot5_noattn"]
    c = prob["onehot_attn"]
    d = prob["onehot_noattn"]

    d_attn_prot = roc_auc_score(y, a) - roc_auc_score(y, b)
    d_attn_onehot = roc_auc_score(y, c) - roc_auc_score(y, d)
    d_feat_on = roc_auc_score(y, a) - roc_auc_score(y, c)
    d_feat_off = roc_auc_score(y, b) - roc_auc_score(y, d)
    interaction = d_feat_on - d_feat_off

    # paired bootstrap over rows
    rng = np.random.default_rng(seed)
    n = len(y)
    draws = {"d_attn_prot": [], "d_attn_onehot": [], "d_feat_on": [],
             "d_feat_off": [], "interaction": [], "pr_interaction": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        pa, pb = a[idx], b[idx]
        pc, pd_ = c[idx], d[idx]
        da = roc_auc_score(yy, pa) - roc_auc_score(yy, pb)
        dc = roc_auc_score(yy, pc) - roc_auc_score(yy, pd_)
        df_on = roc_auc_score(yy, pa) - roc_auc_score(yy, pc)
        df_off = roc_auc_score(yy, pb) - roc_auc_score(yy, pd_)
        draws["d_attn_prot"].append(da)
        draws["d_attn_onehot"].append(dc)
        draws["d_feat_on"].append(df_on)
        draws["d_feat_off"].append(df_off)
        draws["interaction"].append(df_on - df_off)
        pra = average_precision_score(yy, pa) - average_precision_score(yy, pc)
        prb = average_precision_score(yy, pb) - average_precision_score(yy, pd_)
        draws["pr_interaction"].append(pra - prb)

    def ci(x):
        x = np.asarray(x)
        return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)), float(
            (x > 0).mean()
        )

    results = {
        "split": split,
        "n_rows": int(n),
        "n_boot": n_boot,
        "cells": cells.to_dict(orient="records"),
        "d_attn_prot5": dict(point=float(d_attn_prot)),
        "d_attn_onehot": dict(point=float(d_attn_onehot)),
        "d_feat_attn_on": dict(point=float(d_feat_on)),
        "d_feat_attn_off": dict(point=float(d_feat_off)),
        "interaction": dict(point=float(interaction)),
        "pr_interaction": dict(
            point=float(
                average_precision_score(y, a) - average_precision_score(y, c)
                - average_precision_score(y, b) + average_precision_score(y, d)
            )
        ),
    }
    alias = {"d_attn_prot": "d_attn_prot5", "d_feat_on": "d_feat_attn_on",
             "d_feat_off": "d_feat_attn_off"}
    for key in draws:
        lo, hi, frac = ci(draws[key])
        results[alias.get(key, key)].update(lo=lo, hi=hi, frac_above_zero=frac)

    os.makedirs(out_dir, exist_ok=True)
    cells.to_csv(os.path.join(out_dir, "cells.csv"), index=False)
    with open(os.path.join(out_dir, "interaction.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    print(f"[factorial] split = {split}   n = {n:,} rows   "
          f"{n_boot} bootstrap resamples")
    print()
    print(f"{'cell':<16}{'protein':<10}{'attention':<11}{'AUROC':>8}{'AUPRC':>8}")
    for r in results["cells"]:
        print(f"{r['cell']:<16}{r['protein']:<10}{r['attention']:<11}"
              f"{r['roc_auc']:>8.4f}{r['pr_auc']:>8.4f}")
    print()
    for key, label in [
        ("d_attn_prot5", "attention effect, ProtT5 "),
        ("d_attn_onehot", "attention effect, one-hot"),
        ("d_feat_attn_on", "feature effect,  attn ON "),
        ("d_feat_attn_off", "feature effect,  attn OFF"),
        ("interaction", "INTERACTION (difference of differences)"),
        ("pr_interaction", "interaction, AUPRC"),
    ]:
        r = results[key]
        print(f"  {label:<42} {r['point']:+.4f} "
              f"[{r['lo']:+.4f}, {r['hi']:+.4f}]  "
              f"P(>0) = {r['frac_above_zero']:.3f}")
    print()
    print("[write] " + os.path.join(out_dir, "cells.csv"))
    print("[write] " + os.path.join(out_dir, "interaction.json"))

    manifest = schema.build_manifest(
        "factorial_interaction",
        probe="factorial_interaction",
        config={
            "split": split,
            "n_boot": n_boot,
            "seed": seed,
            "cells": {k: list(v) for k, v in CELLS.items()},
        },
        command=command,
        inputs={
            "runs_root": os.path.join(ROOT if runs_root is None else runs_root, "runs_poolfix"),
        },
        extra={"n_rows": int(n)},
    )
    schema.write_manifest(Path(out_dir), manifest)
    return results
