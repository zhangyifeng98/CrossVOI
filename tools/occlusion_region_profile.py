#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Region-level consistency of occlusion profiles — thin CLI over ``crossvoi``.

Read-only analysis over ``occlusion_profiles.npz`` (written by
``tools/occlusion_attribution.py``): non-overlapping window averages, cross-seed
Pearson r, circular-shift null, and top-5% Jaccard overlap. The numerical
implementation lives in :mod:`crossvoi.probes.occlusion_region`.

Usage::

    python tools/occlusion_region_profile.py \
        --profiles reports/occlusion_attribution/occlusion_profiles.npz \
        --out_dir  reports/occlusion_attribution/region_level
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crossvoi.probes.occlusion_region import (  # noqa: E402
    DEFAULT_OUT_DIR,
    DEFAULT_PROFILES,
    N_NULL_DRAWS,
    TOP_FRAC,
    WINDOWS,
    circular_shift,
    jaccard,
    log,
    safe_pearson,
    top_frac_mask,
    window_mean,
    run as _run,
)

__all__ = [
    "N_NULL_DRAWS",
    "TOP_FRAC",
    "WINDOWS",
    "build_parser",
    "circular_shift",
    "jaccard",
    "log",
    "main",
    "safe_pearson",
    "top_frac_mask",
    "window_mean",
]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="遮挡谱的区域级跨 seed 一致性")
    ap.add_argument("--profiles", default=DEFAULT_PROFILES)
    ap.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--n_null_draws", type=int, default=N_NULL_DRAWS)
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    _run(
        profiles=args.profiles,
        out_dir=args.out_dir,
        n_null_draws=args.n_null_draws,
        seed=args.seed,
        command=" ".join(sys.argv),
    )


if __name__ == "__main__":
    main()
