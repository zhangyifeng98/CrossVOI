#!/usr/bin/env python3
"""Score an external test set with the five fold checkpoints of one CV run.

兼容 CLI：核心实现位于 :mod:`crossvoi.report.independent_test`。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from crossvoi.core.model import ProteinLigandInteractionModel  # noqa: E402,F401
from crossvoi.metrics.stats import (  # noqa: E402,F401
    classification_metrics as compute_metrics,
)

from crossvoi.report.independent_test import (  # noqa: E402,F401
    DEFAULT_OUT_DIR,
    build_model,
    load_features,
    predict,
    print_block,
    run as _run,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--features", required=True,
                        help="npz cache written by data2feature.py for the test CSV")
    parser.add_argument("--csv", required=True,
                        help="the normalized test CSV (idx / OR / Sequence / SMILES / Responsive)")
    parser.add_argument("--run_dir", required=True,
                        help="a run directory holding fold_*.pt and metrics.json, or an "
                             "hf://<owner>/<repo>[/<run_name>] Hub spec")
    parser.add_argument("--reference_csv", default=None,
                        help="training CSV used to flag pairs the model may already have seen")
    parser.add_argument("--threshold", type=float, default=None,
                        help="decision threshold; default = the run's own config.threshold")
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR,
                        help="where predictions.csv and metrics.json are written")
    parser.add_argument("--gpu", type=int, default=0)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    _run(
        features=args.features,
        csv_path=args.csv,
        run_dir=args.run_dir,
        reference_csv=args.reference_csv,
        threshold=args.threshold,
        out_dir=args.out_dir,
        gpu=args.gpu,
        command=" ".join(sys.argv),
    )
    return 0


if __name__ == "__main__":
    main()
