#!/usr/bin/env python
"""Is the C-terminal attention share an artifact of unequal alignment coverage?

The headline number in section 2.2 is

    "H8 + C-term (29 residues, 9.1% of the axis) receives 21.7% of the mass
     = 2.39x uniform"

The 9.1% denominator is ``29 / 320``, i.e. it treats every receptor as if it
had a residue at all 29 positions.  The per-position coverage of this window is
however the lowest on the whole axis (0.556-0.854), which means that for many
receptors several of those 29 slots are empty.  Two things can go wrong:

1.  The *expected* share should be per-protein: a receptor that only has 17 of
    the 29 positions present "deserves" 17/320, not 29/320.  Using 29/320
    inflates the fold change of that receptor.
2.  If the receptors with a *low* window coverage (short / C-terminally
    truncated sequences) are also the ones with a high attention share, then
    the aggregate 2.39x can be produced by a handful of receptors that carry
    almost no residues in the window -- and the "preference" is really a
    padding / length effect rather than a structural one.

This script answers both with the same shards the report already uses:

    naive        sum_p mass_p / (29/320)                     (reproduces 2.39)
    per-protein  mean_p [ mass_p / (n_present_p / n_total_p) ]
    mass-weighted sum_p mass_p / sum_p (n_present_p / n_total_p)

and then stratifies by how many of the 29 positions each receptor actually has,
plus correlates the per-protein fold change with protein length.

Read-only: no training, no attention extraction.

Usage
-----
    python tools/audit_terminal_coverage.py
    python tools/audit_terminal_coverage.py --split sequence --out_dir reports/terminal_coverage
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import reference_frame_profile as R  # noqa: E402

DEFAULT_FRAME_DIR = "data/or51e2_reference_frame"
DEFAULT_ATTN_ROOT = "extracted_attention_poolfix_allvoc"
DEFAULT_OUT_DIR = "reports/terminal_coverage"
WINDOW_DOMAINS = ("H8", "C-term")


def log(message: str) -> None:
    print(f"[coverage] {message}", flush=True)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rho without pulling in scipy (average ranks for ties)."""
    def rank(v):
        order = np.argsort(v, kind="mergesort")
        ranks = np.empty(len(v), dtype=float)
        ranks[order] = np.arange(1, len(v) + 1, dtype=float)
        # average ties
        sorted_v = v[order]
        i = 0
        while i < len(sorted_v):
            j = i
            while j + 1 < len(sorted_v) and sorted_v[j + 1] == sorted_v[i]:
                j += 1
            if j > i:
                ranks[order[i:j + 1]] = (i + j + 2) / 2.0
            i = j + 1
        return ranks
    rx, ry = rank(np.asarray(x, float)), rank(np.asarray(y, float))
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / denom) if denom > 0 else float("nan")


def aggregate_shards(shards, n_ref):
    """Per-protein aligned profiles averaged over the shards that saw them.

    Returns ``keys`` (protein sequence), ``profiles`` (n_protein, n_ref) and
    ``presence`` (n_protein, n_ref) boolean.  A protein appears in several
    folds (and in all five seeds); averaging those gives one profile per
    protein, which is the unit of the population statistic.
    """
    accum = defaultdict(lambda: np.zeros(n_ref))
    seen = defaultdict(int)
    presence = {}
    for _, shard in sorted(shards.items()):
        for key, row in shard["index"].items():
            vals = np.where(shard["mask"][row], shard["values"][row], 0.0)
            accum[key] += vals
            seen[key] += 1
            if key not in presence:
                presence[key] = shard["mask"][row].copy()
    keys_kept = sorted(seen)
    profiles = np.stack([accum[k] / seen[k] for k in keys_kept])
    pres = np.stack([presence[k] for k in keys_kept])
    return keys_kept, profiles, pres


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame_dir", default=DEFAULT_FRAME_DIR)
    parser.add_argument("--attn_root", default=DEFAULT_ATTN_ROOT)
    parser.add_argument("--split", default="random")
    parser.add_argument("--seeds", default="1,2,3,4,5")
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    frame = R.load_frame(args.frame_dir)
    domains = frame["domains"]
    n_ref = len(frame["ref_seq"])
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    window = [(name, start, end) for name, _kind, start, end in domains
              if name in WINDOW_DOMAINS]
    win_idx = np.zeros(n_ref, dtype=bool)
    for _, start, end in window:
        win_idx[start - 1:end] = True
    n_win = int(win_idx.sum())
    log(f"window = {' + '.join(d[0] for d in window)}  ({n_win} ref positions)")

    log(f"loading shards for split '{args.split}' ...")
    shards_by_fold = R.load_split(args.attn_root, args.split, frame)
    log(f"{len(shards_by_fold)} shards (seed x fold) loaded")

    keys_kept, profiles, pres = aggregate_shards(shards_by_fold, n_ref)
    n_prot = len(keys_kept)
    log(f"{n_prot} distinct proteins across {len(shards_by_fold)} shards")
    log(f"aggregated profiles: {n_prot} proteins")

    n_present = pres.sum(axis=1).astype(float)
    n_in_win = pres[:, win_idx].sum(axis=1).astype(float)
    mass_win = np.where(pres[:, win_idx], profiles[:, win_idx], 0.0).sum(axis=1)

    # ---- coverage distribution of the window ------------------------------
    cov_per_pos = pres[:, win_idx].mean(axis=0)
    log(f"window per-position coverage: min {cov_per_pos.min():.3f} "
        f"median {np.median(cov_per_pos):.3f} max {cov_per_pos.max():.3f}")
    log(f"proteins with all {n_win} positions: {(n_in_win == n_win).mean():.1%}")

    # ---- three estimators of the fold change ------------------------------
    naive_denom = n_win / n_ref
    naive = float(mass_win.sum() / n_prot / naive_denom)

    ok = n_in_win > 0
    expected_pp = n_in_win[ok] / n_present[ok]
    fold_pp = mass_win[ok] / expected_pp
    # mass-weighted: sum(mass) / sum(expected)
    corrected_mw = float(mass_win[ok].sum() / expected_pp.sum())

    results = {
        "split": args.split,
        "n_proteins": n_prot,
        "n_window_positions": n_win,
        "window_positions": [
            {"domain": name, "start": int(start), "end": int(end)}
            for name, start, end in window
        ],
        "window_coverage_min": float(cov_per_pos.min()),
        "window_coverage_median": float(np.median(cov_per_pos)),
        "window_coverage_max": float(cov_per_pos.max()),
        "frac_proteins_full_window": float((n_in_win == n_win).mean()),
        "naive_fold_change": naive,
        "per_protein_mean_fold": float(np.nanmean(fold_pp)),
        "per_protein_median_fold": float(np.nanmedian(fold_pp)),
        "per_protein_sd_fold": float(np.nanstd(fold_pp, ddof=1)),
        "mass_weighted_fold": corrected_mw,
        "inflation_factor": float(naive / corrected_mw) if corrected_mw else None,
    }

    # ---- stratification by how complete the window is ---------------------
    bins = [(1, 9), (10, 19), (20, 25), (26, n_win)]
    strata = []
    for lo, hi in bins:
        m = (n_in_win >= lo) & (n_in_win <= hi)
        if m.sum() == 0:
            continue
        sub_fold = mass_win[m] / (n_in_win[m] / n_present[m])
        strata.append({
            "n_window_residues": f"{lo}-{hi}",
            "n_proteins": int(m.sum()),
            "mean_window_residues": float(n_in_win[m].mean()),
            "naive_fold_within": float(mass_win[m].mean() / naive_denom),
            "corrected_fold_within": float(np.nanmean(sub_fold)),
            "median_corrected_fold": float(np.nanmedian(sub_fold)),
        })
    results["strata"] = strata

    # ---- length / coverage correlations -----------------------------------
    fold_all = np.full(n_prot, np.nan)
    fold_all[ok] = fold_pp
    valid = np.isfinite(fold_all)
    results["spearman_fold_vs_n_window_residues"] = spearman(
        fold_all[valid], n_in_win[valid])
    results["spearman_fold_vs_total_present"] = spearman(
        fold_all[valid], n_present[valid])
    results["spearman_fold_vs_window_fraction"] = spearman(
        fold_all[valid], (n_in_win / n_present)[valid])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"terminal_coverage_{args.split}.json", "w") as handle:
        json.dump(results, handle, indent=2)

    # per-protein table for downstream plotting
    import pandas as pd
    pd.DataFrame({
        "protein_index": np.arange(n_prot),
        "n_present_total": n_present.astype(int),
        "n_present_window": n_in_win.astype(int),
        "window_fraction": n_in_win / n_present,
        "mass_window": mass_win,
        "expected_share": n_in_win / n_present,
        "fold_change_corrected": fold_all,
        "fold_change_naive": mass_win / naive_denom,
    }).to_csv(out_dir / f"terminal_coverage_{args.split}_per_protein.csv", index=False)

    # ---- report -----------------------------------------------------------
    print()
    print("=" * 72)
    print(f"  C-terminal share audit  (split = {args.split}, n = {n_prot})")
    print("=" * 72)
    print(f"  window                     : {' + '.join(d[0] for d in window)} "
          f"({n_win} positions, {100*n_win/n_ref:.1f}% of the {n_ref}-residue axis)")
    print(f"  window coverage            : {cov_per_pos.min():.3f} - {cov_per_pos.max():.3f} "
          f"(median {np.median(cov_per_pos):.3f})")
    print(f"  proteins with full window  : {(n_in_win == n_win).mean():.1%}")
    print()
    print(f"  naive  (29/320 denominator)         : {naive:.3f}x")
    print(f"  per-protein mean                    : {np.nanmean(fold_pp):.3f}x "
          f"(sd {np.nanstd(fold_pp, ddof=1):.3f}, median {np.nanmedian(fold_pp):.3f})")
    print(f"  mass-weighted corrected             : {corrected_mw:.3f}x")
    print(f"  inflation (naive / corrected)       : {naive/corrected_mw:.3f}x")
    print()
    print("  stratified by number of window residues present:")
    print(f"    {'window res':>12} {'n prot':>7} {'naive':>8} {'corrected':>10} {'median':>8}")
    for row in strata:
        print(f"    {row['n_window_residues']:>12} {row['n_proteins']:>7} "
              f"{row['naive_fold_within']:>8.3f} {row['corrected_fold_within']:>10.3f} "
              f"{row['median_corrected_fold']:>8.3f}")
    print()
    print("  Spearman(fold change, ...):")
    print(f"    n window residues present : {results['spearman_fold_vs_n_window_residues']:+.3f}")
    print(f"    n total residues present  : {results['spearman_fold_vs_total_present']:+.3f}")
    print(f"    window fraction           : {results['spearman_fold_vs_window_fraction']:+.3f}")
    print()
    print(f"  -> {out_dir}/terminal_coverage_{args.split}.json")


if __name__ == "__main__":
    main()
