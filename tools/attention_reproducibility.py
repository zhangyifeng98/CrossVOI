#!/usr/bin/env python
"""Reproducibility diagnostics for extracted cross-attention residue profiles.

Thin CLI wrapper around :mod:`crossvoi.probes.reproducibility`.

The aggregator (``tools/aggregate_attention.py``) answers *what* the profiles look
like.  This script answers the harder question: *how much of a profile is signal?*

It separates three sources of variation:

1. **Ligand sampling noise** -- same checkpoint, the positive ligand set split in
   two halves.  Needs checkpoints (``--split_half``).
2. **Training-split noise** -- same seed, different fold checkpoint.  Needs
   checkpoints (``--split_half`` also computes this).
3. **Checkpoint-independent noise** -- different seed, different fold.  Computed
   from the extracted shards alone, so it always runs.

Outputs ``reproducibility.md`` and ``reproducibility.json`` in ``--out_dir``.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crossvoi.probes.reproducibility import (  # noqa: E402,F401
    DEFAULT_DATASET,
    DEFAULT_FEATURE_CACHE,
    DEFAULT_RUNS_ROOT,
    _cuda_available,
    _json_default,
    across_seed_diagnostics,
    box_smooth,
    build_verdict,
    checkpoint_diagnostics,
    describe,
    fmt_duration,
    fmt_stats,
    load_shards,
    log,
    pearson,
    profile_from_ligands,
    run as _run,
    write_report,
)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Reproducibility diagnostics for extracted attention profiles.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input_dir", required=True,
                        help="directory of extracted .npz shards "
                             "(e.g. extracted_attention/sequence/ligand_cross_positive)")
    parser.add_argument("--out_dir", default=None,
                        help="where to write reproducibility.md/json (default: <input_dir>/reproducibility)")
    parser.add_argument("--windows", default="1,3,5,10,20,30,50",
                        help="comma separated box-averaging widths to test")
    parser.add_argument("--max_proteins", type=int, default=0,
                        help="only use the first N proteins (0 = all), for quick checks")
    parser.add_argument("--null_rng_seed", type=int, default=0,
                        help="RNG seed for the position-shuffling null")

    gpu = parser.add_argument_group("checkpoint diagnostics (needs GPU)")
    gpu.add_argument("--split_half", action="store_true",
                     help="also recompute profiles from checkpoints to measure split-half and "
                          "same-seed/different-fold reliability")
    gpu.add_argument("--runs_root", default=DEFAULT_RUNS_ROOT,
                     help="local runs root, or an hf://<owner>/<repo> Hub spec")
    gpu.add_argument("--split", default="sequence",
                     help="split prefix of the run directories, e.g. sequence / random / "
                          "seqsim_t70 / ligsim_t70")
    gpu.add_argument("--split_half_seed", type=int, default=1,
                     help="which seed's run directory to load checkpoints from")
    gpu.add_argument("--split_half_run_suffix", default="",
                     help="exact suffix of the run directory name (default: auto-detect)")
    gpu.add_argument("--split_half_samples", type=int, default=40,
                     help="proteins with >=4 positive ligands used for the split-half test")
    gpu.add_argument("--fold_samples", type=int, default=40,
                     help="proteins with >=2 positive ligands used for the fold-agreement test")
    gpu.add_argument("--split_half_rng_seed", type=int, default=0)
    gpu.add_argument("--feature_cache", default=DEFAULT_FEATURE_CACHE)
    gpu.add_argument("--dataset_path", default=DEFAULT_DATASET)
    gpu.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    gpu.add_argument("--gpu", type=int, default=0)
    gpu.add_argument("--gpu_fraction", type=float, default=0.3)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return _run(args)


if __name__ == "__main__":
    sys.exit(main())
