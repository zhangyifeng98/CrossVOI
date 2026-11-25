# -*- coding: utf-8 -*-
"""Extract cross-attention scores from a trained checkpoint.

For every unique protein sequence (default) or ligand SMILES in the dataset,
this script runs the model once and writes a 1-D attention vector whose length
equals the number of residues (protein) or tokens (ligand).

* ``--target protein`` (default) reports how each protein residue attends to the
  ligand (``protein_cross``).
* ``--target ligand`` reports how each ligand token attends to the protein
  (``ligand_cross``).

Examples
--------
Default: protein cross-attention for all unique sequences, using the first fold
of the random CV run::

    python extract_cross_attention.py \
        --model runs/random_cv_seed1_20261016_203920

Quick test on a single protein::

    python extract_cross_attention.py \
        --model runs/random_cv_seed1_20261016_203920 \
        --limit 1 --output tmp/protein_cross_attn_test.csv

Ligand cross-attention::

    python extract_cross_attention.py --target ligand --model runs/<run_name>
"""

import argparse

from attention_extraction import add_common_arguments, run_extraction


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract cross-attention scores (protein or ligand) from a trained checkpoint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_arguments(parser, default_attention_type="cross")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    # This script is dedicated to cross-attention; ignore any conflicting value.
    args.attention_type = "cross"
    run_extraction(args, default_attention_type="cross")


if __name__ == "__main__":
    main()
