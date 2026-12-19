# -*- coding: utf-8 -*-
"""Feature-cache loading and dataset helpers.

The feature cache written by ``data2feature.py`` / ``train.py`` stores one
feature tensor per *unique* protein / ligand plus per-sample index maps. All
probes read the same cache so that row indices stay consistent with training,
fold splits and checkpoints.
"""

from __future__ import annotations

import hashlib
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

REQUIRED_CACHE_KEYS = (
    "protein_features",
    "ligand_features",
    "protein_mask",
    "ligand_mask",
    "protein_indices",
    "ligand_indices",
)


def load_feature_cache(feature_cache_path: str) -> Dict[str, object]:
    """Load the unique-feature cache written by ``data2feature.py`` / ``train.py``.

    Returns a dict with ``protein``, ``ligand``, ``protein_mask``,
    ``ligand_mask``, ``protein_indices``, ``ligand_indices`` and, when present,
    the raw strings ``OR`` / ``Sequence`` / ``SMILES`` / ``Responsive``.
    """
    if not os.path.exists(feature_cache_path):
        raise FileNotFoundError(f"Feature cache not found: {feature_cache_path}")
    payload = np.load(feature_cache_path, allow_pickle=True)
    missing = [k for k in REQUIRED_CACHE_KEYS if k not in payload]
    if missing:
        raise ValueError(f"Feature cache {feature_cache_path} is missing keys: {missing}")
    return {
        "protein": np.asarray(payload["protein_features"], dtype=np.float32),
        "ligand": np.asarray(payload["ligand_features"], dtype=np.float32),
        "protein_mask": np.asarray(payload["protein_mask"], dtype=bool),
        "ligand_mask": np.asarray(payload["ligand_mask"], dtype=bool),
        "protein_indices": np.asarray(payload["protein_indices"], dtype=np.int64),
        "ligand_indices": np.asarray(payload["ligand_indices"], dtype=np.int64),
        "OR": np.asarray(payload["OR"]) if "OR" in payload else None,
        "Sequence": np.asarray(payload["Sequence"]) if "Sequence" in payload else None,
        "SMILES": np.asarray(payload["SMILES"]) if "SMILES" in payload else None,
        "Responsive": np.asarray(payload["Responsive"]) if "Responsive" in payload else None,
    }


def ensure_key(cache: Dict[str, object], key: str) -> np.ndarray:
    """Return ``cache[key]`` or raise a helpful error."""
    if key not in cache:
        raise SystemExit(f"Feature cache is missing required key '{key}'.")
    return cache[key]  # type: ignore[return-value]


def usable_ligands(
    protein: int,
    rows_by_protein: List[np.ndarray],
    ligand_of_row: np.ndarray,
    responsive: np.ndarray,
    selection: str,
) -> np.ndarray:
    """Unique ligand indices for one protein under the requested selection."""
    rows = rows_by_protein[protein]
    if rows.size == 0:
        return np.empty(0, dtype=np.int64)
    ligands = ligand_of_row[rows]
    if selection == "positive":
        ligands = ligands[responsive[rows] == 1]
    elif selection == "negative":
        ligands = ligands[responsive[rows] == 0]
    # For 'all' the rows already cover every pair.
    if ligands.size == 0:
        return np.empty(0, dtype=np.int64)
    return np.unique(ligands)


def load_labels(cache: Dict[str, object],
                dataset_path: Optional[str] = None) -> np.ndarray:
    """Per-row binary labels (``Responsive``), from the cache or the dataset CSV."""
    resp = cache.get("Responsive")
    if resp is None:
        if not dataset_path or not os.path.exists(dataset_path):
            raise ValueError(
                "The feature cache does not contain `Responsive` and no valid "
                f"dataset_path was provided ({dataset_path})."
            )
        resp = pd.read_csv(dataset_path, usecols=["Responsive"])["Responsive"].to_numpy()
    return np.asarray(resp, dtype=np.int64)


def _unique_in_order(values) -> List[str]:
    seen = set()
    ordered = []
    for value in values:
        if value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def collect_unique_sequences(cache: Dict[str, object],
                             dataset_path: Optional[str] = None) -> Dict[str, List[str]]:
    """Collect the unique protein sequences, names and ligand SMILES.

    The feature cache already stores the per-sample index maps, so the unique
    entries can be recovered without re-reading the CSV. The CSV is only used as
    a fallback when the cache does not embed the raw strings.

    Returns a dict with ``protein`` (sequences), ``protein_names`` (OR names),
    ``ligand`` (SMILES) and ``ligand_names`` (SMILES, used as the ligand label).
    """
    sequences = cache.get("Sequence")
    smiles = cache.get("SMILES")
    or_names = cache.get("OR")

    if sequences is None or smiles is None or or_names is None:
        if not dataset_path or not os.path.exists(dataset_path):
            raise ValueError(
                "The feature cache does not contain raw Sequence/SMILES/OR strings and no valid "
                f"--dataset_path was provided ({dataset_path})."
            )
        df = pd.read_csv(dataset_path)
        lower_map = {c.lower(): c for c in df.columns}
        seq_col = lower_map.get("sequence") or lower_map.get("seq")
        smiles_col = lower_map.get("smiles")
        or_col = lower_map.get("or")
        if seq_col is None or smiles_col is None or or_col is None:
            raise ValueError(f"Dataset {dataset_path} must contain OR, Sequence and SMILES columns.")
        sequences = df[seq_col].astype(str).to_numpy()
        smiles = df[smiles_col].astype(str).to_numpy()
        or_names = df[or_col].astype(str).to_numpy()

    protein_indices = cache["protein_indices"]
    ligand_indices = cache["ligand_indices"]

    protein_seq_by_index: Dict[int, str] = {}
    protein_name_by_index: Dict[int, str] = {}
    for row, feat_idx in enumerate(protein_indices):
        feat_idx = int(feat_idx)
        if feat_idx not in protein_seq_by_index:
            protein_seq_by_index[feat_idx] = str(sequences[row])
            protein_name_by_index[feat_idx] = str(or_names[row])

    ligand_smiles_by_index: Dict[int, str] = {}
    for row, feat_idx in enumerate(ligand_indices):
        feat_idx = int(feat_idx)
        if feat_idx not in ligand_smiles_by_index:
            ligand_smiles_by_index[feat_idx] = str(smiles[row])

    num_protein = cache["protein"].shape[0]
    num_ligand = cache["ligand"].shape[0]

    protein_sequences = [protein_seq_by_index.get(i, "") for i in range(num_protein)]
    protein_names = [protein_name_by_index.get(i, "") for i in range(num_protein)]
    ligand_smiles = [ligand_smiles_by_index.get(i, "") for i in range(num_ligand)]

    return {
        "protein": protein_sequences,
        "protein_names": protein_names,
        "ligand": ligand_smiles,
        "ligand_names": ligand_smiles,
    }


def build_display_labels(names: List[str], sequences: List[str],
                         max_name_len: int = 40) -> List[str]:
    """Build short, unique labels for output tables.

    The OR name is used as the label. A few OR names map to more than one
    distinct sequence, so a short sequence hash is appended for those to keep
    every row distinguishable. Very long mutation annotations are truncated to
    ``max_name_len`` characters and always get a hash suffix.
    """
    counts: Dict[str, int] = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1

    labels = []
    for name, sequence in zip(names, sequences):
        truncated = len(name) > max_name_len
        display = name[:max_name_len] if truncated else name
        if counts.get(name, 0) > 1 or truncated:
            digest = hashlib.md5(sequence.encode("utf-8")).hexdigest()[:6]
            labels.append(f"{display}#{digest}")
        else:
            labels.append(display)
    return labels
