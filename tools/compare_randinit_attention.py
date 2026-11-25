"""Add the untrained-weight (random init) column to the null-control comparison.

Reads the shards produced by tools/run_randinit_attention.sh and reuses the two
estimators from tools/compare_shuffle_attention.py so the numbers are directly
comparable with the real / shuffled-label columns.

Usage:
    python tools/compare_randinit_attention.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_shuffle_attention as C  # noqa: E402
import reference_frame_profile as R  # noqa: E402

DEFAULT_ROOT = "extracted_attention_randinit"
DEFAULT_OUT = Path("reports/shuffle_label_null")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--randinit_root", default=DEFAULT_ROOT)
    parser.add_argument("--frame_dir", default=C.DEFAULT_FRAME)
    parser.add_argument("--splits", default="random,sequence")
    parser.add_argument("--seeds", default="17,23,29")
    parser.add_argument("--out_dir", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = R.load_frame(args.frame_dir)
    seeds = [int(s) for s in args.seeds.split(",")]

    rows = []
    for split in args.splits.split(","):
        for seed in seeds:
            profiles = C.own_coordinate_profiles(args.randinit_root, split, seed)
            keys = list(profiles)
            tail = np.array([profiles[k][-C.TAIL:].mean() for k in keys])
            head = np.array([profiles[k][:C.TAIL].mean() for k in keys])
            last = np.array([profiles[k][-1] for k in keys])
            k1to5 = np.array([profiles[k][-6:-1].mean() for k in keys])
            naive, corrected = C.aligned_stats(
                args.randinit_root, split, seed, frame
            )
            rows.append({
                "label": "untrained",
                "split": split,
                "seed": seed,
                "n_proteins": len(keys),
                "tail20_median": float(np.median(tail)),
                "tail20_q10": float(np.percentile(tail, 10)),
                "tail20_q90": float(np.percentile(tail, 90)),
                "head20_median": float(np.median(head)),
                "last_residue_median": float(np.median(last)),
                "plateau_k1to5_median": float(np.median(k1to5)),
                "aligned_naive": float(naive),
                "aligned_corrected": float(corrected),
            })
            print(
                f"[randinit] {split} seed{seed}: tail20={rows[-1]['tail20_median']:.3f} "
                f"head20={rows[-1]['head20_median']:.3f} "
                f"aligned naive={naive:.3f} corrected={corrected:.3f}"
            )

    csv_path = out_dir / "attention_comparison_randinit.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for split in sorted({r["split"] for r in rows}):
        sub = [r for r in rows if r["split"] == split]
        summary[split] = {
            key: {
                "mean": float(np.mean([r[key] for r in sub])),
                "min": float(np.min([r[key] for r in sub])),
                "max": float(np.max([r[key] for r in sub])),
            }
            for key in (
                "tail20_median", "head20_median", "last_residue_median",
                "plateau_k1to5_median", "aligned_naive", "aligned_corrected",
            )
        }
    with open(out_dir / "comparison_summary_randinit.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print(f"[write] {csv_path}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
