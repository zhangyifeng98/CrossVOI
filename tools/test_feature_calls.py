#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Smoke test for every feature-extraction function in ``utils.py``.

WHY THIS EXISTS
---------------
Protein and ligand features come from four different pretrained models. A
mismatch in a model checkpoint, the Transformers version, or the local
``feature_models/`` layout typically shows up as a shape error or a failed
download deep inside ``data2feature.py`` or ``train.py``, where it is hard to
attribute. This script exercises each function once on the first row of the
dataset and reports the resulting shapes, so problems surface early and in
isolation.

WHEN TO RUN IT
--------------
After ``tools/download_models.py`` and after any change to ``utils.py``,
``requirements``, or the local model directory. Also useful as a first step when
debugging "feature dimension mismatch" errors.

WHAT IT CHECKS
--------------
Protein (residue-level and pooled):
    ``protein_to_prott5``, ``protein_to_esm2``, ``protein_to_protbert``
Ligand:
    ``smiles_to_chemberta2`` (residue-level and pooled),
    ``smiles_to_morgan_fingerprint``

It reads the first sample from ``data/Origin_data.csv`` and prints the shape of
each output. Expected shapes for the default (non-pooled) configuration are
``(400, 1024)`` for proteins and ``(200, 384)`` for ChemBERTa-2.

OUTPUT
------
Printed shapes only; nothing is written to disk. The process exits non-zero if
any extraction call raises.

USAGE
-----
    python3 tools/test_feature_calls.py

Note: this downloads/loads the full pretrained models, so the first run needs
network access and a GPU is recommended.
"""

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

import pandas as pd

from utils import (
    protein_to_prott5,
    protein_to_esm2,
    protein_to_protbert,
    smiles_to_chemberta2,
    smiles_to_morgan_fingerprint,
)


def main():
    csv_path = os.path.join(PROJECT_ROOT, "data", "Origin_data.csv")
    df = pd.read_csv(csv_path)
    first_row = df.iloc[0]
    protein_seq = str(first_row["Sequence"]).strip()
    smiles_seq = str(first_row["SMILES"]).strip()
    label = first_row["Responsive"]

    print("Data source:", csv_path)
    print("Protein sequence:", protein_seq)
    print("SMILES:", smiles_seq)
    print("Responsive label:", label)

    print("\nTesting protein feature extraction...")
    p1 = protein_to_prott5(protein_seq)
    p2 = protein_to_esm2(protein_seq)
    p3 = protein_to_protbert(protein_seq)
    p4 = protein_to_prott5(protein_seq, pooled=False)
    p5 = protein_to_esm2(protein_seq, pooled=False)
    p6 = protein_to_protbert(protein_seq, pooled=False)

    print("ProtT5 pooled shape:", p1.shape)
    print("ESM-2 pooled shape:", p2.shape)
    print("ProtBERT pooled shape:", p3.shape)
    print("ProtT5 residue-level shape:", p4.shape)
    print("ESM-2 residue-level shape:", p5.shape)
    print("ProtBERT residue-level shape:", p6.shape)

    print("\nTesting SMILES feature extraction...")
    s1 = smiles_to_chemberta2(smiles_seq)
    s2 = smiles_to_chemberta2(smiles_seq, pooled=False)
    s3 = smiles_to_morgan_fingerprint(smiles_seq)
    print("ChemBERTa-2 pooled shape:", s1.shape)
    print("ChemBERTa-2 residue-level shape:", s2.shape)
    print("Morgan fingerprint shape:", s3.shape)
    print("MolFormer is intentionally excluded in this environment due to a checkpoint compatibility issue.")

    print("\nCore feature extraction modules executed successfully.")


if __name__ == "__main__":
    main()
