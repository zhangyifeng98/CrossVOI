"""Paired bootstrap: pretrained-LM protein features vs 21-dim one-hot protein features.

Both arms share the identical architecture, split, seed and training schedule;
the only change is the protein input (1,024-d ProtT5 -> 21-dim one-hot).
Writes reports/complexity_tradeoff/onehot_vs_lm_paired.csv.

Usage:
    python tools/paired_bootstrap_onehot.py [--n_boot 2000]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ["random", "sequence", "smiles", "seqsim70", "ligsim70"]

LM_DIRS = {
    "random": "runs_poolfix/random_cv_seed1_20261026_205533",
    "sequence": "runs_poolfix/sequence_cv_seed1_20261024_185441",
    "smiles": "runs_poolfix/smiles_cv_seed1_20261026_205521",
    "seqsim70": "runs_poolfix/seqsim_t70_cv_seed1_20261028_193213",
    "ligsim70": "runs_poolfix/ligsim_t70_cv_seed1_20261028_193215",
}


def find_onehot(split):
    cands = sorted((ROOT / "runs_poolfix").glob(f"onehot_{split}_cv_seed1_*"))
    cands = [c for c in cands if (c / "oof_preds.csv").exists()]
    if not cands:
        raise FileNotFoundError(f"no onehot run for split={split}")
    return cands[-1]


def load_oof(run_dir):
    df = pd.read_csv(Path(run_dir) / "oof_preds.csv")
    return df.set_index("idx")[["label", "prob"]]


def boot(df_lm, df_oh, n_boot, rng):
    idx = df_lm.index.intersection(df_oh.index)
    a = df_lm.loc[idx]
    b = df_oh.loc[idx]
    y = a["label"].to_numpy()
    p_lm = a["prob"].to_numpy()
    p_oh = b["prob"].to_numpy()
    d_auc = roc_auc_score(y, p_lm) - roc_auc_score(y, p_oh)
    d_pr = average_precision_score(y, p_lm) - average_precision_score(y, p_oh)

    n = len(y)
    boot_auc, boot_pr = [], []
    for _ in range(n_boot):
        s = rng.integers(0, n, n)
        ys = y[s]
        if ys.min() == ys.max():
            continue
        boot_auc.append(roc_auc_score(ys, p_lm[s]) - roc_auc_score(ys, p_oh[s]))
        boot_pr.append(
            average_precision_score(ys, p_lm[s]) - average_precision_score(ys, p_oh[s])
        )
    boot_auc = np.asarray(boot_auc)
    boot_pr = np.asarray(boot_pr)
    return dict(
        n=len(idx),
        d_auc=d_auc,
        auc_lo=float(np.percentile(boot_auc, 2.5)),
        auc_hi=float(np.percentile(boot_auc, 97.5)),
        d_pr=d_pr,
        pr_lo=float(np.percentile(boot_pr, 2.5)),
        pr_hi=float(np.percentile(boot_pr, 97.5)),
        auc_win=int((boot_auc < 0).sum()),
        pr_win=int((boot_pr < 0).sum()),
        n_boot=int(len(boot_auc)),
    )


def verdict(r):
    sig_auc = (r["auc_lo"] > 0) or (r["auc_hi"] < 0)
    sig_pr = (r["pr_lo"] > 0) or (r["pr_hi"] < 0)
    if sig_auc and sig_pr:
        return "LM better" if r["d_auc"] > 0 else "one-hot better"
    if sig_auc:
        return "LM better (AUROC only)" if r["d_auc"] > 0 else "one-hot better (AUROC only)"
    if sig_pr:
        return "LM better (AUPRC only)" if r["d_pr"] > 0 else "one-hot better (AUPRC only)"
    return "not significant"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()

    out_dir = ROOT / "reports" / "complexity_tradeoff"
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    rows = []
    for split in SPLITS:
        df_lm = load_oof(ROOT / LM_DIRS[split])
        df_oh = load_oof(find_onehot(split))
        r = boot(df_lm, df_oh, args.n_boot, rng)
        rows.append(dict(split=split, **r, verdict=verdict(r)))
        print(
            f"{split:9s} n={r['n']:5d}  dAUROC={r['d_auc']:+.4f} "
            f"[{r['auc_lo']:+.4f},{r['auc_hi']:+.4f}]  "
            f"dAUPRC={r['d_pr']:+.4f} [{r['pr_lo']:+.4f},{r['pr_hi']:+.4f}]  "
            f"{rows[-1]['verdict']}"
        )

    df = pd.DataFrame(rows)
    out = out_dir / "onehot_vs_lm_paired.csv"
    df.to_csv(out, index=False)
    print(f"\nwrote {out}")

    span = df["d_auc"].abs()
    print(
        f"|dAUROC| range {span.min():.4f} - {span.max():.4f}; "
        f"LM better on {int((df['d_auc'] > 0).sum())}/5 splits, "
        f"significant on {int(df['verdict'].str.contains('better').sum())}/5"
    )
    # keep a machine-readable summary next to the figure artefacts
    (out_dir / "onehot_vs_lm_summary.json").write_text(
        json.dumps(
            dict(
                abs_d_auc_min=float(span.min()),
                abs_d_auc_max=float(span.max()),
                lm_better_splits=int((df["d_auc"] > 0).sum()),
                significant_splits=int(df["verdict"].str.contains("better").sum()),
                rows=rows,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
