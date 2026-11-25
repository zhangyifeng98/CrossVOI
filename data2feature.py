#!/usr/bin/env python3
"""Precompute protein and ligand features once and save them to disk.

This script is meant to replace the expensive per-row feature extraction in the
training pipeline. The raw CSV may contain repeated protein sequences and repeated
SMILES strings across many samples. To avoid recomputing the same model outputs
for every row, we cache by unique sequence and unique SMILES and write the final
feature matrix for each original sample into a single .npz archive.

The resulting file is designed to be read directly by train.py, which can then
skip the expensive on-the-fly feature extraction entirely.
"""

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

DEFAULT_CONFIG = {
    "input_csv": "data/Origin_data.csv",
    "output_path": "data/Origin_data_features.npz",
    "protein_model": "prot_t5",
    "ligand_model": "chemberta2",
    "protein_pooled": False,
    "ligand_pooled": False,
    "max_protein_len": 400,
    "max_ligand_len": 200,
    "max_rows": None,
    "gpu": 0,
}

from utils import (
    protein_to_esm2,
    protein_to_protbert,
    protein_to_prott5,
    smiles_to_chemberta2,
    smiles_to_morgan_fingerprint,
)

PROTEIN_FEATURES = {
    "prot_t5": lambda seq, pooled=True: protein_to_prott5(seq, pooled=pooled),
    "esm2": lambda seq, pooled=True: protein_to_esm2(seq, pooled=pooled),
    "prot_bert": lambda seq, pooled=True: protein_to_protbert(seq, pooled=pooled),
}

LIGAND_FEATURES = {
    "chemberta2": lambda smi, pooled=True: smiles_to_chemberta2(smi, pooled=pooled),
    "morgan": lambda smi, pooled=True: smiles_to_morgan_fingerprint(smi),
}


def _ensure_matrix(arr: np.ndarray, max_len: int) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.size == 0:
        arr = np.zeros((1, 1), dtype=np.float32)
    if arr.shape[0] > max_len:
        arr = arr[:max_len]
    elif arr.shape[0] < max_len:
        pad = np.zeros((max_len - arr.shape[0], arr.shape[1]), dtype=np.float32)
        arr = np.concatenate([arr, pad], axis=0)
    mask = np.any(arr != 0, axis=1)
    return arr.astype(np.float32), mask.astype(bool)


def load_raw_dataframe(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    lower_map = {col.lower(): col for col in df.columns}
    if "or" not in lower_map:
        raise ValueError(f"CSV does not contain an OR column: {df.columns.tolist()}")
    if "sequence" not in lower_map and "seq" not in lower_map:
        raise ValueError(f"CSV does not contain a Sequence column: {df.columns.tolist()}")
    if "smiles" not in lower_map:
        raise ValueError(f"CSV does not contain a SMILES column: {df.columns.tolist()}")
    if "responsive" not in lower_map:
        raise ValueError(f"CSV does not contain a Responsive column: {df.columns.tolist()}")

    normalized = df.copy()
    normalized = normalized.rename(columns={
        lower_map["or"]: "OR",
        lower_map["sequence"] if "sequence" in lower_map else lower_map["seq"]: "Sequence",
        lower_map["smiles"]: "SMILES",
        lower_map["responsive"]: "Responsive",
    })
    if "idx" in lower_map:
        normalized = normalized.rename(columns={lower_map["idx"]: "idx"})
    else:
        normalized["idx"] = np.arange(len(normalized), dtype=np.int64)
    return normalized[["idx", "OR", "Sequence", "SMILES", "Responsive"]].dropna().reset_index(drop=True)


def _extract_protein_feature(feature_type: str, seq: str, pooled: bool, max_len: int):
    if feature_type not in PROTEIN_FEATURES:
        raise ValueError(f"Unsupported protein feature type: {feature_type}")
    vector = PROTEIN_FEATURES[feature_type](seq, pooled=pooled)
    matrix, mask = _ensure_matrix(vector, max_len)
    return matrix.astype(np.float32), mask.astype(bool)


def _extract_ligand_feature(feature_type: str, smiles: str, pooled: bool, max_len: int):
    if feature_type not in LIGAND_FEATURES:
        raise ValueError(f"Unsupported ligand feature type: {feature_type}")
    vector = LIGAND_FEATURES[feature_type](smiles, pooled=pooled)
    matrix, mask = _ensure_matrix(vector, max_len)
    return matrix.astype(np.float32), mask.astype(bool)


def build_precomputed_cache(
    df: pd.DataFrame,
    protein_model: str,
    ligand_model: str,
    protein_pooled: bool,
    ligand_pooled: bool,
    max_protein_len: int,
    max_ligand_len: int,
    gpu: int = 0,
):
    """Return unique features and a sample-to-feature mapping.

    Instead of storing a full feature tensor for every row, we keep one feature
    vector per unique protein sequence and per unique ligand SMILES, and record the
    index mapping for each sample. This substantially reduces disk usage when the
    same protein or SMILES appears repeatedly across the dataset.
    """
    protein_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    ligand_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    unique_protein_features, unique_ligand_features = [], []
    unique_protein_masks, unique_ligand_masks = [], []
    sample_protein_idx, sample_ligand_idx = [], []
    ors, sequences, smiles_list, labels, sample_idx = [], [], [], [], []

    total_rows = len(df)
    unique_protein_count = 0
    unique_ligand_count = 0

    print(f"Starting feature precomputation: {total_rows} rows, GPU={gpu}")

    for idx, row in enumerate(df.itertuples(index=False), start=1):
        or_id = str(getattr(row, "OR", "")).strip()
        seq = str(getattr(row, "Sequence", "")).strip()
        smi = str(getattr(row, "SMILES", "")).strip()
        label = int(getattr(row, "Responsive", 0))
        current_idx = getattr(row, "idx", idx - 1)
        if not or_id or not seq or not smi:
            continue

        if seq not in protein_cache:
            protein_matrix, protein_mask = _extract_protein_feature(
                protein_model,
                seq,
                pooled=protein_pooled,
                max_len=max_protein_len,
            )
            protein_cache[seq] = (protein_matrix, protein_mask)
            unique_protein_features.append(protein_matrix)
            unique_protein_masks.append(protein_mask)
            protein_index = len(unique_protein_features) - 1
            protein_cache[seq] = (protein_index, protein_matrix, protein_mask)
            unique_protein_count += 1
            if unique_protein_count % 50 == 0 or idx == total_rows:
                print(f"Protein features extracted: {unique_protein_count} unique sequences | row {idx}/{total_rows}")
        else:
            protein_index = protein_cache[seq][0]

        if smi not in ligand_cache:
            ligand_matrix, ligand_mask = _extract_ligand_feature(
                ligand_model,
                smi,
                pooled=ligand_pooled,
                max_len=max_ligand_len,
            )
            ligand_cache[smi] = (ligand_matrix, ligand_mask)
            unique_ligand_features.append(ligand_matrix)
            unique_ligand_masks.append(ligand_mask)
            ligand_index = len(unique_ligand_features) - 1
            ligand_cache[smi] = (ligand_index, ligand_matrix, ligand_mask)
            unique_ligand_count += 1
            if unique_ligand_count % 50 == 0 or idx == total_rows:
                print(f"Ligand features extracted: {unique_ligand_count} unique SMILES | row {idx}/{total_rows}")
        else:
            ligand_index = ligand_cache[smi][0]

        sample_protein_idx.append(protein_index)
        sample_ligand_idx.append(ligand_index)
        ors.append(or_id)
        sequences.append(seq)
        smiles_list.append(smi)
        labels.append(label)
        sample_idx.append(current_idx)

        if idx % 100 == 0 or idx == total_rows:
            print(f"Progress: {idx}/{total_rows} rows processed; unique proteins={unique_protein_count}, unique ligands={unique_ligand_count}")

    if not sample_protein_idx:
        raise ValueError("No valid rows were found in the input CSV after filtering empty values.")

    print(f"Precomputation complete: {len(sample_protein_idx)} rows, {unique_protein_count} unique proteins, {unique_ligand_count} unique ligands.")

    return {
        "idx": np.asarray(sample_idx, dtype=np.int64),
        "OR": np.asarray(ors, dtype=object),
        "Sequence": np.asarray(sequences, dtype=object),
        "SMILES": np.asarray(smiles_list, dtype=object),
        "Responsive": np.asarray(labels, dtype=np.int32),
        "protein_features": np.stack(unique_protein_features, axis=0).astype(np.float32),
        "ligand_features": np.stack(unique_ligand_features, axis=0).astype(np.float32),
        "protein_mask": np.stack(unique_protein_masks, axis=0).astype(bool),
        "ligand_mask": np.stack(unique_ligand_masks, axis=0).astype(bool),
        "protein_indices": np.asarray(sample_protein_idx, dtype=np.int32),
        "ligand_indices": np.asarray(sample_ligand_idx, dtype=np.int32),
    }


def save_precomputed_features(output_path: str, payload: Dict[str, np.ndarray], metadata: Dict[str, object]):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), **payload)
    metadata_path = path.with_suffix(path.suffix + ".json")
    metadata_path.write_text(str(metadata), encoding="utf-8")


def _parse_bool_flag(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def parse_args():
    parser = argparse.ArgumentParser(description="Precompute and save protein-ligand features for fast training.")
    parser.add_argument("--input_csv", type=str, default=DEFAULT_CONFIG["input_csv"])
    parser.add_argument("--output_path", type=str, default=DEFAULT_CONFIG["output_path"])
    parser.add_argument("--protein_model", type=str, default=DEFAULT_CONFIG["protein_model"], choices=["prot_t5", "esm2", "prot_bert"])
    parser.add_argument("--ligand_model", type=str, default=DEFAULT_CONFIG["ligand_model"], choices=["chemberta2", "morgan"])
    parser.add_argument("--protein_pooled", type=str, default=str(DEFAULT_CONFIG["protein_pooled"]).lower(), choices=["true", "false"])
    parser.add_argument("--ligand_pooled", type=str, default=str(DEFAULT_CONFIG["ligand_pooled"]).lower(), choices=["true", "false"])
    parser.add_argument("--max_protein_len", type=int, default=DEFAULT_CONFIG["max_protein_len"])
    parser.add_argument("--max_ligand_len", type=int, default=DEFAULT_CONFIG["max_ligand_len"])
    parser.add_argument("--max_rows", type=int, default=DEFAULT_CONFIG["max_rows"], help="Optional debug cap for a fast smoke run.")
    parser.add_argument("--gpu", type=int, default=DEFAULT_CONFIG["gpu"], help="GPU ID to use for model execution.")
    return parser.parse_args()


def main():
    args = parse_args()
    df = load_raw_dataframe(args.input_csv)
    if args.max_rows is not None:
        df = df.head(args.max_rows).copy()

    payload = build_precomputed_cache(
        df=df,
        protein_model=args.protein_model,
        ligand_model=args.ligand_model,
        protein_pooled=_parse_bool_flag(args.protein_pooled),
        ligand_pooled=_parse_bool_flag(args.ligand_pooled),
        max_protein_len=args.max_protein_len,
        max_ligand_len=args.max_ligand_len,
        gpu=args.gpu,
    )
    metadata = {
        "input_csv": args.input_csv,
        "protein_model": args.protein_model,
        "ligand_model": args.ligand_model,
        "protein_pooled": _parse_bool_flag(args.protein_pooled),
        "ligand_pooled": _parse_bool_flag(args.ligand_pooled),
        "max_protein_len": args.max_protein_len,
        "max_ligand_len": args.max_ligand_len,
        "gpu": args.gpu,
        "rows": int(payload["Responsive"].shape[0]),
        "unique_proteins": int(payload["protein_features"].shape[0]),
        "unique_ligands": int(payload["ligand_features"].shape[0]),
    }
    save_precomputed_features(args.output_path, payload, metadata)
    print(f"Saved {payload['Responsive'].shape[0]} feature rows to {args.output_path}")


if __name__ == "__main__":
    main()
