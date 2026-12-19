# -*- coding: utf-8 -*-
"""Smoke test for every feature-extraction function in ``utils.py``.

Core logic extracted from ``tools/test_feature_calls.py``.  Reads the first row
of the dataset and prints the shape returned by each extractor.  The callables
can be injected via ``extractors`` so the smoke test itself is testable without
loading the pretrained models.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "Origin_data.csv"


def configure_env() -> None:
    """Set the Hugging Face mirror / transfer defaults without overriding user env."""
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")


def _load_default_extractors():
    from utils import (
        protein_to_esm2,
        protein_to_protbert,
        protein_to_prott5,
        smiles_to_chemberta2,
        smiles_to_morgan_fingerprint,
    )

    return {
        "protein_to_prott5": protein_to_prott5,
        "protein_to_esm2": protein_to_esm2,
        "protein_to_protbert": protein_to_protbert,
        "smiles_to_chemberta2": smiles_to_chemberta2,
        "smiles_to_morgan_fingerprint": smiles_to_morgan_fingerprint,
    }


def run(
    csv_path: Optional[str] = None,
    extractors: Optional[dict] = None,
    command: Optional[str] = None,
) -> None:
    """Exercise every feature extractor once and print the output shapes."""
    configure_env()
    import pandas as pd

    path = str(DEFAULT_DATASET if csv_path is None else csv_path)
    if extractors is None:
        extractors = _load_default_extractors()
    protein_to_prott5 = extractors["protein_to_prott5"]
    protein_to_esm2 = extractors["protein_to_esm2"]
    protein_to_protbert = extractors["protein_to_protbert"]
    smiles_to_chemberta2 = extractors["smiles_to_chemberta2"]
    smiles_to_morgan_fingerprint = extractors["smiles_to_morgan_fingerprint"]

    df = pd.read_csv(path)
    first_row = df.iloc[0]
    protein_seq = str(first_row["Sequence"]).strip()
    smiles_seq = str(first_row["SMILES"]).strip()
    label = first_row["Responsive"]

    print("Data source:", path)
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
