#!/usr/bin/env python
"""Cross-seed reproducibility of attention, measured on the OR51E2 reference axis.

Why this script exists
----------------------
``tools/attention_stability_figure.py`` sliced every receptor into 20 equal
*relative* position bins (its own length).  That is one of two ways to define
"the same position" across receptors of length 291-370, and it is not the one
the rest of the report uses: ``reports/reference_frame`` / ``reports/
domain_attention`` compare receptors through a BLOSUM62 global alignment onto
OR51E2 (residues 1-320).  To keep one coordinate system everywhere, the
reproducibility numbers are recomputed here on the aligned axis.

The statistic is unchanged:

    raw r        Pearson r between two seeds' attention mass-share profiles of
                 the same receptor, on the residues both profiles actually cover
    shared r     r between the *group mean* profiles (one per seed) - i.e. the
                 shape every receptor is supposed to share
    residual r   same as raw r, after subtracting each seed's group mean

Per-receptor values are averaged over all seed pairs, exactly as
``regional_statistics.position_prior_control`` does, and the reported number is
the mean over receptors (so a receptor with more seed pairs does not dominate).

Outputs (``--out_dir``, default ``reports/attention_stability_aligned``)
    attention_stability_aligned.csv             split x item x value x ci
    attention_stability_aligned_per_protein.csv split x seq_index x length x r
    attention_stability_aligned.json            provenance + point estimates
    FIG_attention_stability_aligned.svg         two panels

Usage
-----
    python tools/attention_stability_aligned.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import reference_frame_profile as R  # noqa: E402

DEFAULT_FRAME_DIR = R.DEFAULT_FRAME_DIR
DEFAULT_ATTN_ROOT = R.DEFAULT_ATTN_ROOT
DEFAULT_OUT_DIR = os.path.join("reports", "attention_stability_aligned")

SEEDS: Tuple[int, ...] = (1, 2, 3, 4, 5)
FOLDS: Tuple[int, ...] = (1, 2, 3, 4, 5)
DEFAULT_SPLITS: Tuple[str, ...] = ("sequence", "random", "smiles")
N_BOOT = 200
MIN_OVERLAP = 30          # residues two profiles must share before a pearson r is trusted

C_SEQ = "#b5764a"
C_RND = "#5f6f7f"
C_SMI = "#7c9a6d"
C_SHARED = "#3d6d9e"
C_RAW = "#b5764a"
C_RESID = "#8c2620"
SPLIT_COLORS = {"sequence": C_SEQ, "random": C_RND, "smiles": C_SMI}
SPLIT_LABELS = {"sequence": "sequence split", "random": "random split",
                "smiles": "smiles split"}

matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "svg.fonttype": "none",
    "figure.dpi": 150,
})


def pearson(x: np.ndarray, y: np.ndarray, min_overlap: int = MIN_OVERLAP) -> float:
    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() < min_overlap:
        return float("nan")
    a = x[finite]
    b = y[finite]
    a = a - a.mean()
    b = b - b.mean()
    sa = float(np.sqrt((a * a).sum()))
    sb = float(np.sqrt((b * b).sum()))
    if sa <= 1e-15 or sb <= 1e-15:
        return float("nan")
    return float((a * b).sum() / (sa * sb))


def stack_seeds(per_seed: Dict[int, Dict[str, object]], keys: Sequence[str],
                seeds: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """(n_seed, n_protein, 320) values and presence mask, restricted to shared keys."""
    available = [s for s in seeds if s in per_seed]
    common = [k for k in keys if all(k in per_seed[s]["index"] for s in available)]
    n_ref = next(iter(per_seed.values()))["values"].shape[1]
    values = np.zeros((len(available), len(common), n_ref), dtype=np.float64)
    present = np.zeros_like(values, dtype=bool)
    for i, seed in enumerate(available):
        rows = [per_seed[seed]["index"][k] for k in common]
        values[i] = per_seed[seed]["values"][rows]
        present[i] = per_seed[seed]["mask"][rows]
    return values, present, available


def priors_from(values: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Group-mean profile per seed: the shape every receptor shares."""
    with np.errstate(invalid="ignore"):
        prior = np.nanmean(np.where(present, values, np.nan), axis=1)
    return np.nan_to_num(prior)


def shared_r(prior: np.ndarray) -> float:
    rs = [pearson(prior[i], prior[j]) for i, j in combinations(range(prior.shape[0]), 2)]
    rs = [r for r in rs if np.isfinite(r)]
    return float(np.mean(rs)) if rs else float("nan")


def per_protein(values, present, prior) -> Tuple[np.ndarray, np.ndarray]:
    n_seed, n_prot, _ = values.shape
    raw = np.full(n_prot, np.nan)
    residual = np.full(n_prot, np.nan)
    residual_values = np.where(present, values - prior[:, None, :], np.nan)
    for p in range(n_prot):
        r_list, d_list = [], []
        for i, j in combinations(range(n_seed), 2):
            shared = present[i, p] & present[j, p]
            if shared.sum() < MIN_OVERLAP:
                continue
            r_list.append(pearson(values[i, p], values[j, p]))
            d_list.append(pearson(residual_values[i, p], residual_values[j, p]))
        r_list = [v for v in r_list if np.isfinite(v)]
        d_list = [v for v in d_list if np.isfinite(v)]
        if r_list:
            raw[p] = float(np.mean(r_list))
        if d_list:
            residual[p] = float(np.mean(d_list))
    return raw, residual


def bootstrap_ci(raw: np.ndarray, residual: np.ndarray,
                 draws: int = N_BOOT) -> Dict[str, Tuple[float, float]]:
    rng = np.random.default_rng(20261109)
    n = raw.size
    out = {}
    for name, values in (("raw", raw), ("residual", residual)):
        sample = np.array([np.nanmean(values[rng.integers(0, n, n)])
                           for _ in range(draws)])
        out[name] = (float(np.nanpercentile(sample, 2.5)),
                     float(np.nanpercentile(sample, 97.5)))
    return out


def bootstrap_shared(values, present, draws: int = N_BOOT) -> Tuple[float, float]:
    """Resample receptors, rebuild every seed's group mean, recompute r."""
    rng = np.random.default_rng(20261110)
    n_prot = values.shape[1]
    sample = []
    for _ in range(draws):
        idx = rng.integers(0, n_prot, n_prot)
        prior = priors_from(values[:, idx, :], present[:, idx, :])
        r = shared_r(prior)
        if np.isfinite(r):
            sample.append(r)
    if not sample:
        return float("nan"), float("nan")
    return float(np.percentile(sample, 2.5)), float(np.percentile(sample, 97.5))


def terminus_fold(per_seed: Dict[int, Dict[str, object]], keys: Sequence[str],
                  domains, seeds: Sequence[int]) -> List[float]:
    """Per seed, the (H8 + C-term) mass share divided by its share of the axis.

    1.0 means the two segments together get exactly the attention a flat
    profile would hand them, so this is readable without any further decoding.
    """
    selection = [d for d in domains if d[0] in ("H8", "C-term")]
    start = min(d[2] for d in selection)
    end = max(d[3] for d in selection)
    available = [s for s in seeds if s in per_seed]
    common = [k for k in keys if all(k in per_seed[s]["index"] for s in available)]
    n_ref = next(iter(per_seed.values()))["values"].shape[1]
    folds = []
    for seed in available:
        shard = per_seed[seed]
        rows = [shard["index"][k] for k in common]
        vals = np.where(shard["mask"][rows], shard["values"][rows], 0.0)
        mass = float(vals[:, start - 1:end].sum()) / max(len(rows), 1)
        folds.append(mass / ((end - start + 1) / n_ref))
    return folds


def analyse_split(split: str, root: str, frame) -> Dict[str, object]:
    print(f"[split] {split}", flush=True)
    shards = R.load_split(root, split, frame)
    per_seed = R.fold_average(shards, SEEDS, FOLDS)
    keys = R.union_keys(per_seed)
    values, present, available = stack_seeds(per_seed, keys, SEEDS)
    prior = priors_from(values, present)
    raw, residual = per_protein(values, present, prior)
    shared = shared_r(prior)
    shared_ci = bootstrap_shared(values, present)
    ci = bootstrap_ci(raw, residual)
    folds = terminus_fold(per_seed, keys, frame["domains"], SEEDS)
    return {
        "split": split,
        "n_protein": int(values.shape[1]),
        "n_seed": int(values.shape[0]),
        "shared_r": shared,
        "shared_ci": shared_ci,
        "raw_r": float(np.nanmean(raw)),
        "raw_ci": ci["raw"],
        "residual_r": float(np.nanmean(residual)),
        "residual_ci": ci["residual"],
        "terminus_fold": folds,
        "terminus_fold_mean": float(np.mean(folds)) if folds else float("nan"),
        "per_protein_raw": raw,
        "per_protein_residual": residual,
    }


def make_figure(path: str, results: List[Dict[str, object]]) -> None:
    by_split = {r["split"]: r for r in results}
    plotted = [s for s in ("sequence", "random", "smiles") if s in by_split]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 2.95), gridspec_kw={"width_ratios": [1.0, 1.05]}
    )

    # -------------------------------------------------------------- panel A
    bins = np.linspace(-0.25, 0.85, 45)
    for split in plotted:
        raw = by_split[split]["per_protein_raw"]
        raw = raw[np.isfinite(raw)]
        ax1.hist(raw, bins=bins, color=SPLIT_COLORS[split], alpha=0.55,
                 edgecolor="white", linewidth=0.25, density=True)
        ax1.axvline(float(np.median(raw)), color=SPLIT_COLORS[split],
                    lw=1.0, ls=(0, (4, 2)))
    ax1.axvline(0.0, color="#555555", lw=0.9, ls=(0, (3, 2)))
    ax1.text(0.015, 0.96, "r = 0\n(no agreement)", transform=ax1.transAxes,
             fontsize=6.2, color="#555555", ha="left", va="top")
    ax1.set_xlim(-0.25, 0.85)
    ax1.set_xlabel("Pearson r between two checkpoints\n(same receptor, OR51E2 axis)")
    ax1.set_ylabel("density")
    ax1.set_title("A   Same receptor, different seeds", loc="left",
                  fontsize=8.5, pad=6)
    handles = [plt.Line2D([], [], color=SPLIT_COLORS[s], lw=2,
                          label=SPLIT_LABELS[s]) for s in plotted]
    ax1.legend(handles=handles, frameon=False, fontsize=6.5, loc="upper left",
               bbox_to_anchor=(0.30, 1.0), handlelength=1.4, borderaxespad=0.2)

    # -------------------------------------------------------------- panel B
    jitter = np.linspace(-0.13, 0.13, 5)
    for k, split in enumerate(plotted):
        folds = by_split[split]["terminus_fold"]
        ax2.scatter(np.full(len(folds), k) + jitter[:len(folds)], folds, s=13,
                    color=SPLIT_COLORS[split], edgecolor="white", linewidth=0.4,
                    zorder=3, label=SPLIT_LABELS[split])
        mean = float(np.mean(folds))
        ax2.hlines(mean, k - 0.22, k + 0.22, color="#2b2b2b", lw=1.1, zorder=4)
        ax2.text(k + 0.26, mean, f"{mean:.1f}\u00d7", fontsize=6.4,
                 va="center", ha="left", color="#2b2b2b")

    ax2.axhline(1.0, color="#555555", lw=0.9, ls=(0, (4, 2)), zorder=1)
    ax2.text(-0.42, 1.0, "no preference", fontsize=6.2, color="#555555",
             va="bottom", ha="left")
    ax2.set_xticks(range(len(plotted)))
    ax2.set_xticklabels([SPLIT_LABELS[s].replace(" split", "\nsplit") for s in plotted],
                        fontsize=6.6)
    ax2.set_xlim(-0.5, len(plotted) - 0.45)
    ax2.set_ylim(0.85, 3.85)
    ax2.set_ylabel("attention on H8 + C-term\n(\u00d7 what a flat profile gives)")
    ax2.set_title("B   ...yet every seed lands there", loc="left",
                  fontsize=8.5, pad=6)

    fig.subplots_adjust(left=0.085, right=0.985, top=0.855, bottom=0.215,
                        wspace=0.32)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame_dir", default=DEFAULT_FRAME_DIR)
    ap.add_argument("--attn_root", default=DEFAULT_ATTN_ROOT)
    ap.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS))
    ap.add_argument("--fig_format", default="svg")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    frame = R.load_frame(args.frame_dir)

    results = [analyse_split(s, args.attn_root, frame) for s in args.splits]

    # ---- csv ------------------------------------------------------------
    rows = []
    for r in results:
        rows.append((r["split"], "shared_shape", r["shared_r"], *r["shared_ci"], r["n_protein"]))
        rows.append((r["split"], "one_receptor_raw", r["raw_r"], *r["raw_ci"], r["n_protein"]))
        rows.append((r["split"], "one_receptor_residual", r["residual_r"], *r["residual_ci"], r["n_protein"]))
        rows.append((r["split"], "terminus_fold_mean", r["terminus_fold_mean"], "", "", r["n_protein"]))
        for seed, value in zip(range(1, len(r["terminus_fold"]) + 1), r["terminus_fold"]):
            rows.append((r["split"], f"terminus_fold_seed{seed}", value, "", "", r["n_protein"]))
    with open(os.path.join(args.out_dir, "attention_stability_aligned.csv"), "w") as handle:
        handle.write("split,item,value,ci_lo,ci_hi,n_protein\n")
        for row in rows:
            handle.write(",".join(str(v) for v in row) + "\n")

    with open(os.path.join(args.out_dir, "attention_stability_aligned_per_protein.csv"), "w") as handle:
        handle.write("split,seq_index,raw_r,residual_r\n")
        for r in results:
            for p in range(r["per_protein_raw"].size):
                handle.write(f"{r['split']},{p},{r['per_protein_raw'][p]:.6f},"
                             f"{r['per_protein_residual'][p]:.6f}\n")

    payload = {
        "frame_dir": args.frame_dir,
        "attn_root": args.attn_root,
        "coordinate": "OR51E2 reference axis (1-320), BLOSUM62 global alignment",
        "statistic": "Pearson r over attention mass share, mean over seed pairs then over receptors",
        "splits": [
            {k: (v if not isinstance(v, np.ndarray) else None) for k, v in r.items()}
            for r in results
        ],
    }
    with open(os.path.join(args.out_dir, "attention_stability_aligned.json"), "w") as handle:
        json.dump(payload, handle, indent=2)

    make_figure(os.path.join(args.out_dir, f"FIG_attention_stability_aligned.{args.fig_format}"),
                results)

    for r in results:
        print(f"  {r['split']:<9} n={r['n_protein']:<5} "
              f"shared={r['shared_r']:.4f} [{r['shared_ci'][0]:.3f},{r['shared_ci'][1]:.3f}]  "
              f"raw={r['raw_r']:.4f} [{r['raw_ci'][0]:.3f},{r['raw_ci'][1]:.3f}]  "
              f"resid={r['residual_r']:.4f} [{r['residual_ci'][0]:.3f},{r['residual_ci'][1]:.3f}]  "
              f"terminus={r['terminus_fold_mean']:.3f}x "
              f"seeds={[round(v, 2) for v in r['terminus_fold']]}")
    print(f"[write] {os.path.join(args.out_dir, 'FIG_attention_stability_aligned.' + args.fig_format)}")


if __name__ == "__main__":
    main()
