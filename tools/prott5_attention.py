#!/usr/bin/env python
"""Extract per-residue self-attention profiles from a frozen ProtT5 encoder.

兼容 CLI：核心实现位于 :mod:`crossvoi.probes.encoder_attention`。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from crossvoi.probes.encoder_attention import (  # noqa: E402,F401
    DEFAULT_DATASET,
    DEFAULT_OUT_DIR,
    MAX_TOKENS,
    load_encoder,
    load_sequences,
    residue_profiles,
    run as _run,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--out_name", default="prott5_attention.npz")
    parser.add_argument("--max_proteins", type=int, default=0, help="0 = all proteins")
    parser.add_argument("--layer_start", type=int, default=0)
    parser.add_argument("--layer_end", type=int, default=10**6)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    _run(
        dataset=args.dataset,
        out_dir=args.out_dir,
        out_name=args.out_name,
        max_proteins=args.max_proteins,
        layer_start=args.layer_start,
        layer_end=args.layer_end,
        command=" ".join(sys.argv),
    )
    return 0


if __name__ == "__main__":
    main()
