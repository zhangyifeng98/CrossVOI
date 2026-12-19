# -*- coding: utf-8 -*-
"""Aggregate the per-shard attention shards written by extract_multi_attention.py.

Thin CLI wrapper around :mod:`crossvoi.probes.attention`. See
``project/docs/REFACTOR_PLAN.md`` and ``crossvoi/probes/attention.py`` for the
behaviour and the caveats that must travel with the numbers.

USAGE
-----
    python tools/aggregate_attention.py \\
        --input_dir extracted_attention/sequence/ligand_cross_positive \\
        --out_dir reports/attn_.../sequence/ligand_cross_positive
"""

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from crossvoi.core.artifacts import command_line  # noqa: E402
from crossvoi.core.model import log  # noqa: E402,F401
from crossvoi.metrics.stats import (  # noqa: E402,F401
    centre_of_mass,
    gini_coefficient,
    normalised_entropy,
    safe_pearson,
    top_indices,
)
from crossvoi.probes.attention import (  # noqa: E402,F401
    collect_cv_profiles,
    collect_ensemble_profiles,
    group_by_seed,
    load_reproducibility,
    load_shards,
    summarise,
    write_report,
)
from crossvoi.probes.attention import run as _run  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate per-shard attention npz files into per-protein summaries.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Directory produced by extract_multi_attention.py.")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--strategy", type=str, default="cv", choices=["cv", "ensemble"],
                        help="cv = one estimate per seed from the fold that excluded the "
                             "protein (unbiased). ensemble = average all checkpoints "
                             "(leaks, for reference only).")
    parser.add_argument("--min_seeds", type=int, default=3,
                        help="Proteins with fewer seed estimates are counted in "
                             "coverage.csv but excluded from the summary.")
    parser.add_argument("--top_k", type=int, nargs="+", default=[5, 10],
                        help="Report the k highest-attention residues per protein.")
    parser.add_argument("--no_long", action="store_true",
                        help="Skip per_seed_profiles.csv (large).")
    parser.add_argument("--top_n_plot", type=int, default=0,
                        help="If > 0 and matplotlib is available, write a PNG with the "
                             "attention profile of the N longest proteins.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    _run(
        input_dir=args.input_dir,
        out_dir=args.out_dir,
        strategy=args.strategy,
        min_seeds=args.min_seeds,
        top_k=args.top_k,
        no_long=args.no_long,
        command=command_line(),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
