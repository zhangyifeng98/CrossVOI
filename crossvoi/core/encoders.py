# -*- coding: utf-8 -*-
"""Lazy bridge to the feature extractors in the root-level ``utils.py``.

``utils.py`` imports transformers / rdkit when loaded, so every helper here
imports it on first use instead of at module import time.  Keeping these
imports in one place means the rest of ``crossvoi`` never touches legacy
top-level modules directly.
"""

from __future__ import annotations

from typing import Callable, Dict


def _utils():
    import utils

    return utils


def load_feature_extractors() -> Dict[str, Callable]:
    """Return the five feature extractors keyed by their function names."""
    utils = _utils()
    return {
        "protein_to_prott5": utils.protein_to_prott5,
        "protein_to_esm2": utils.protein_to_esm2,
        "protein_to_protbert": utils.protein_to_protbert,
        "smiles_to_chemberta2": utils.smiles_to_chemberta2,
        "smiles_to_morgan_fingerprint": utils.smiles_to_morgan_fingerprint,
    }


def resolve_local_model_dir(model_key: str) -> str:
    """Local directory holding the pretrained encoder for ``model_key``."""
    return str(_utils()._resolve_local_model_dir(model_key))


def prepare_protein_sequence(seq: str) -> str:
    """Preprocess a protein sequence the same way as feature extraction."""
    return _utils()._prepare_protein_sequence(seq)
