#!/usr/bin/env python
"""Does the C-terminal attention preference survive a change of coordinate system?

`audit_terminal_coverage.py` answers the *alignment* question: the 29/320
denominator is wrong because the C-terminal window has the lowest coverage on
the axis; correcting it makes the preference stronger (2.39x -> ~2.96x), so
coverage masks the effect rather than creating it.

That leaves the *position* question, which is what this script tests.  Two
hypotheses predict a C-terminal preference and they can be told apart:

  H1 (structural)   the last ~20-30 residues (H8 + the C-terminal tail) are a
                    real unit and the model attends to them;
  H2 (positional)   the model just likes "the last few tokens" -- sequence
                    padding, positional encodings, or a summary-token slot.

Both are measured in **each protein's own coordinate system** (distance from
its own C-terminus), which is where H2 would have to show up:

  * ``profile_by_distance``  median attention / uniform at distance k from the
    end.  H2 predicts a single-token spike at k=0 that dies within a couple of
    residues; H1 predicts a plateau that spans the whole H8 + tail block.
  * ``argmax_distance``      where the largest attention weight sits.  7% of
    proteins peaking at exactly the last residue is the size of the H2 effect.
  * ``tail_share`` vs length H2 scales with the amount of padding, so shorter
    proteins should show a stronger preference.
  * ``permutation null``     what the last-20 share would be if each protein's
    attention were re-dealt uniformly at random over its own sequence.  This is
    the number the observed share has to beat, not 1.0.

Read-only.

Usage
-----
    python tools/audit_terminal_geometry.py
    python tools/audit_terminal_geometry.py --splits random,sequence,smiles
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "tools"))

import encoder_vs_model_population as E  # noqa: E402

DEFAULT_OUT_DIR = "reports/terminal_coverage"
TAIL = 20
MAX_K = 40


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / denom) if denom > 0 else float("nan")


def analyse_split(split: str, shard_root: str, n_perm: int, rng) -> dict:
    profiles = E.load_model_profiles(shard_root, split)
    keys = list(profiles)
    # each profile is already "attention / uniform share" and sums to its length
    lengths = np.array([len(profiles[k]) for k in keys])

    tail = np.array([profiles[k][-TAIL:].mean() for k in keys])
    head = np.array([profiles[k][:TAIL].mean() for k in keys])

    # distance-from-own-C-terminus profile
    rows = []
    for k in range(MAX_K):
        vals = np.array([profiles[key][len(profiles[key]) - 1 - k]
                         for key in keys if len(profiles[key]) > k])
        rows.append({
            "distance_from_end": k,
            "n_proteins": int(len(vals)),
            "median_fold": float(np.median(vals)),
            "mean_fold": float(vals.mean()),
            "q25": float(np.percentile(vals, 25)),
            "q75": float(np.percentile(vals, 75)),
            "frac_above_1": float((vals > 1).mean()),
        })

    # where does the maximum sit?
    argmax_dist = np.array([len(profiles[k]) - 1 - int(np.argmax(profiles[k]))
                            for k in keys])

    # permutation null: shuffle each protein's *own* weights over its own
    # sequence.  This keeps the (very uneven) weight multiset and only removes
    # the position information, so it asks "how much of the tail share is just
    # the shape of the weight distribution, not where it sits".
    null_tail = np.empty((n_perm, len(keys)))
    for p in range(n_perm):
        for j, key in enumerate(keys):
            prof = rng.permutation(profiles[key])
            null_tail[p, j] = prof[-TAIL:].mean()
    null_median = float(np.median(np.median(null_tail, axis=1)))
    null_p99 = float(np.percentile(np.median(null_tail, axis=1), 99))

    # how concentrated is the mass *inside* the tail block?
    conc = np.empty(len(keys))
    for j, key in enumerate(keys):
        block = profiles[key][-TAIL:]
        conc[j] = block.max() / block.sum()

    return {
        "split": split,
        "n_proteins": len(keys),
        "length_min": int(lengths.min()),
        "length_median": float(np.median(lengths)),
        "length_max": int(lengths.max()),
        "tail_share_median": float(np.median(tail)),
        "tail_share_mean": float(tail.mean()),
        "tail_share_q10": float(np.percentile(tail, 10)),
        "tail_share_q90": float(np.percentile(tail, 90)),
        "tail_share_frac_above_1": float((tail > 1).mean()),
        "head_share_median": float(np.median(head)),
        "argmax_at_last_residue_frac": float((argmax_dist == 0).mean()),
        "argmax_within_tail_frac": float((argmax_dist < TAIL).mean()),
        "permutation_null_tail_median": null_median,
        "permutation_null_tail_p99": null_p99,
        "permutation_enrichment": float(np.median(tail) / null_median) if null_median else None,
        "tail_block_max_fraction_median": float(np.median(conc)),
        "spearman_tail_vs_length": spearman(tail, lengths),
        "distance_profile": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", default="random,sequence,smiles")
    parser.add_argument("--shard_root", default=E.DEFAULT_SHARD_ROOT)
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--n_perm", type=int, default=200)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    payload = {}
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        print(f"[geometry] {split} ...", flush=True)
        res = analyse_split(split, args.shard_root, args.n_perm, rng)
        payload[split] = res
        with open(out_dir / f"terminal_geometry_{split}.json", "w") as handle:
            json.dump(res, handle, indent=2)
        pd.DataFrame(res["distance_profile"]).to_csv(
            out_dir / f"terminal_geometry_{split}_distance.csv", index=False)

        print(f"  tail{TAIL} share (median)      : {res['tail_share_median']:.3f}x"
              f"  (q10 {res['tail_share_q10']:.2f}, q90 {res['tail_share_q90']:.2f})")
        print(f"  permutation null (p99)      : {res['permutation_null_tail_median']:.3f}x"
              f" ({res['permutation_null_tail_p99']:.3f}x)"
              f"   -> enrichment {res['permutation_enrichment']:.2f}x")
        print(f"  argmax at last residue      : {res['argmax_at_last_residue_frac']:.1%}")
        print(f"  argmax inside last {TAIL}      : {res['argmax_within_tail_frac']:.1%}")
        print(f"  share of tail mass at its max: {res['tail_block_max_fraction_median']:.1%}")
        print(f"  Spearman(tail share, length): {res['spearman_tail_vs_length']:+.3f}")
        prof = res["distance_profile"]
        head = ", ".join(f"k={r['distance_from_end']}:{r['median_fold']:.2f}"
                         for r in prof[:8])
        print(f"  distance profile (median)   : {head}")
        print(f"                                k=20:{prof[20]['median_fold']:.2f}"
              f"  k=30:{prof[30]['median_fold']:.2f}")
        print()

    with open(out_dir / "terminal_geometry.json", "w") as handle:
        json.dump(payload, handle, indent=2)
    print(f"[write] {out_dir}/terminal_geometry.json")


if __name__ == "__main__":
    main()
