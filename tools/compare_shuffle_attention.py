#!/usr/bin/env python
"""Compare C-terminal attention under real vs. shuffled labels.

Two statistics that are both already published for the real-label runs:

1. ``tail20`` — own-coordinate median of ``attention / uniform share`` over the
   last 20 residues, averaged per protein over the folds/seeds that saw it.
2. ``aligned`` — the H8 + C-terminal window (29 reference positions, 9.1% of the
   320-residue axis) fold change on the OR51E2 alignment, naive estimator
   (share / 0.091) as used in the report headline, plus the coverage-corrected
   mass-weighted estimator.

The shuffle-label runs use permutation seeds 17/23/29 where the real-label runs
use model seeds 1..5, so everything is reported per seed and then pooled.

Usage
-----
    python tools/compare_shuffle_attention.py
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference_frame_profile as R  # noqa: E402

WINDOW_DOMAINS = ("H8", "C-term")
TAIL = 20
DEFAULT_FRAME = "data/or51e2_reference_frame"
DEFAULT_OUT = Path("reports/shuffle_label_null")
ROOTS = [
    ("real", "extracted_attention_poolfix_allvoc"),
    ("shuffled", "extracted_attention_shflab"),
]


def own_coordinate_profiles(shard_root: str, split: str, seed: int) -> dict:
    """Per-sequence mean 'attention / uniform share' profile for one seed."""
    acc: dict[str, list[np.ndarray]] = defaultdict(list)
    pattern = str(Path(shard_root) / split / "ligand_cross_all" / f"seed{seed}_fold*.npz")
    for path in sorted(glob.glob(pattern)):
        z = np.load(path, allow_pickle=True)
        seqs = np.asarray(z["sequence"]).astype(str)
        lengths = np.asarray(z["length"])
        attn = np.asarray(z["attn"], dtype=float)
        for i, seq in enumerate(seqs):
            key = "".join(seq.split()).upper()
            span = int(lengths[i])
            acc[key].append(attn[i, 0, :span])
    out = {}
    for key, profs in acc.items():
        prof = np.mean(profs, axis=0)
        out[key] = prof / prof.sum() * len(prof)
    return out


def aligned_stats(shard_root: str, split: str, seed: int, frame: dict) -> tuple[float, float]:
    """Naive and coverage-corrected H8 + C-terminal fold change for one seed."""
    n_ref = len(frame["ref_seq"])
    win_idx = np.zeros(n_ref, dtype=bool)
    for name, _kind, start, end in frame["domains"]:
        if name in WINDOW_DOMAINS:
            win_idx[start - 1:end] = True
    n_win = int(win_idx.sum())

    acc = defaultdict(lambda: np.zeros(n_ref))
    seen = defaultdict(int)
    presence: dict[str, np.ndarray] = {}
    pattern = str(Path(shard_root) / split / "ligand_cross_all" / f"seed{seed}_fold*.npz")
    for path in sorted(glob.glob(pattern)):
        values, mask, _seqs, key_to_row = R.project_shard(path, frame)
        for key, row in key_to_row.items():
            acc[key] += np.where(mask[row], values[row], 0.0)
            seen[key] += 1
            presence.setdefault(key, mask[row].copy())

    keys = sorted(seen)
    profiles = np.stack([acc[k] / seen[k] for k in keys])
    pres = np.stack([presence[k] for k in keys])

    n_present = pres.sum(axis=1).astype(float)
    n_in_win = pres[:, win_idx].sum(axis=1).astype(float)
    mass_win = np.where(pres[:, win_idx], profiles[:, win_idx], 0.0).sum(axis=1)

    naive = float(mass_win.sum() / len(keys) / (n_win / n_ref))
    ok = n_in_win > 0
    expected = n_in_win[ok] / n_present[ok]
    corrected = float(mass_win[ok].sum() / expected.sum())
    return naive, corrected


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frame_dir", default=DEFAULT_FRAME)
    ap.add_argument(
        "--roots",
        default=",".join(f"{label}={path}" for label, path in ROOTS),
        help="Comma-separated label=shard_root pairs.",
    )
    ap.add_argument("--splits", default="random,sequence")
    ap.add_argument("--out_dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    roots = [item.split("=", 1) for item in args.roots.split(",")]
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    frame = R.load_frame(args.frame_dir)

    rows = []
    for label, root in roots:
        for split in splits:
            seeds = sorted(
                {
                    int(Path(p).name.split("_")[0].replace("seed", ""))
                    for p in glob.glob(str(Path(root) / split / "ligand_cross_all" / "*.npz"))
                }
            )
            for seed in seeds:
                profs = own_coordinate_profiles(root, split, seed)
                arrays = [np.asarray(p, dtype=float) for p in profs.values()]
                tails = np.array([p[-TAIL:].mean() for p in arrays], dtype=float)
                last1 = np.array([p[-1] for p in arrays], dtype=float)
                plateau = np.array(
                    [p[-6:-1].mean() for p in arrays if len(p) >= 6], dtype=float
                )
                naive, corrected = aligned_stats(root, split, seed, frame)
                rows.append(
                    dict(
                        label=label,
                        split=split,
                        seed=seed,
                        n_proteins=len(profs),
                        tail20_median=float(np.median(tails)),
                        tail20_q10=float(np.percentile(tails, 10)),
                        tail20_q90=float(np.percentile(tails, 90)),
                        last_residue_median=float(np.median(last1)),
                        plateau_k1to5_median=float(np.median(plateau)),
                        aligned_naive=naive,
                        aligned_corrected=corrected,
                    )
                )
                print(
                    f"{label:9s} {split:9s} seed{seed:<3d} tail20 {np.median(tails):.3f}x  "
                    f"k=0 {np.median(last1):.3f}x  k1-5 {np.median(plateau):.3f}x  "
                    f"H8+Cterm naive {naive:.3f}x  corrected {corrected:.3f}x",
                    flush=True,
                )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "attention_comparison.csv"
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print()
    header = (
        f"{'label':9s} {'split':9s} {'n':>2s} {'tail20 med':>11s} {'k=0':>7s} "
        f"{'k1-5':>7s} {'naive':>7s} {'corrected':>10s}"
    )
    print(header)
    grouped = []
    for label in dict.fromkeys(r["label"] for r in rows):
        for split in splits:
            sub = [r for r in rows if r["label"] == label and r["split"] == split]
            if not sub:
                continue
            entry = dict(
                label=label,
                split=split,
                n=len(sub),
                tail20=float(np.median([r["tail20_median"] for r in sub])),
                last1=float(np.median([r["last_residue_median"] for r in sub])),
                plateau=float(np.median([r["plateau_k1to5_median"] for r in sub])),
                naive=float(np.mean([r["aligned_naive"] for r in sub])),
                corrected=float(np.mean([r["aligned_corrected"] for r in sub])),
                naive_min=float(np.min([r["aligned_naive"] for r in sub])),
                naive_max=float(np.max([r["aligned_naive"] for r in sub])),
            )
            grouped.append(entry)
            print(
                f"{label:9s} {split:9s} {entry['n']:>2d} {entry['tail20']:11.3f} "
                f"{entry['last1']:7.3f} {entry['plateau']:7.3f} "
                f"{entry['naive']:7.3f} {entry['corrected']:10.3f}"
            )
    with (out_dir / "comparison_summary.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(grouped[0]))
        writer.writeheader()
        writer.writerows(grouped)
    print(f"\nwrote {path} and {out_dir / 'comparison_summary.csv'}")


if __name__ == "__main__":
    main()
