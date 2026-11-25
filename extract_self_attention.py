# -*- coding: utf-8 -*-
"""Extract self-attention scores from a trained checkpoint.

For every unique protein sequence (default) or ligand SMILES in the dataset,
this script runs the model once and writes a 1-D attention vector whose length
equals the number of residues (protein) or tokens (ligand).

Examples
--------
Default: protein self-attention for all unique sequences, using the first fold
of the random CV run::

    python extract_self_attention.py \
        --model runs/random_cv_seed1_20261016_203920

Quick test on a single protein::

    python extract_self_attention.py \
        --model runs/random_cv_seed1_20261016_203920 \
        --limit 1 --output tmp/protein_self_attn_test.csv

Ligand self-attention::

    python extract_self_attention.py --target ligand --model runs/<run_name>
"""

import argparse

from attention_extraction import add_common_arguments, run_extraction


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract self-attention scores (protein or ligand) from a trained checkpoint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_arguments(parser, default_attention_type="self")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    # This script is dedicated to self-attention; ignore any conflicting value.
    args.attention_type = "self"
    run_extraction(args, default_attention_type="self")


if __name__ == "__main__":
    main()
