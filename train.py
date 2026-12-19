"""Training entry point for protein-ligand interaction models.

This script trains the ProteinLigandInteractionModel using features generated on the
fly from the raw data file in data/Origin_data.csv or data/Orgin_data.csv. The
feature extractor is parameterized via the same utility functions implemented in
utils.py, which keeps all feature-generation logic in one place and allows each run
to choose a different protein model, ligand model, splitting strategy, and training
setup.

The script is designed to be used in two modes:
1. Standalone training: run a single task from the command line.
2. Batch multi-GPU training: use run_batch_tasks.py to launch multiple configured
   jobs, each with its own output directory and TensorBoard log path.
"""

import argparse
import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from models import ProteinLigandInteractionModel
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

# Centralized default configuration for training and experiment control.
# All variable hyperparameters are kept in one place so they can be adjusted
# quickly and consistently across standalone and batch runs.
DEFAULT_CONFIG = {
    "dataset_path": "data/Origin_data.csv",
    "feature_cache_path": "data/Origin_data_features.npz",
    "force_recompute_features": False,
    "idx_split_file": None,
    "idx_split_dir": None,
    "idx_split_prefix": "split",
    "run_name": "default_run",
    "output_dir": "runs",
    "tensorboard_dir": "tensorboard_logs",
    "protein_model": "prot_t5",
    "ligand_model": "chemberta2",
    "protein_pooled": False,
    "ligand_pooled": False,
    "split_strategy": "random",
    "cross_validation": False,
    "n_splits": 5,
    "test_size": 0.2,
    "epochs": 20,
    "patience": 0,
    "batch_size": 128,
    "lr": 1e-4,
    "loss_type": "bce",
    "loss_gamma": 2.0,
    "loss_alpha": 0.25,
    "pos_weight": None,
    "threshold": 0.57,
    "hidden_dim": 256,
    "protein_self_attn_layers": 2,
    "ligand_self_attn_layers": 2,
    "cross_attn_layers": 2,
    "num_heads": 4,
    "fc_hidden_dims": [512, 256],
    "dropout_rate": 0.1,
    "max_protein_len": 400,
    "max_ligand_len": 200,
    "seed": 42,
    "shuffle_labels": -1,
    "gpu": 0,
    "nested_selection": False,
    "inner_split_dir": None,
}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _log(message: str):
    """Print with an explicit flush.

    Python buffers stdout when it is redirected to a file (for example under
    ``nohup``). If the process is later killed by a signal, the buffer is lost and
    the log file ends up empty. Flushing on every line guarantees the progress is
    visible even for interrupted runs.
    """
    print(message, flush=True)


def resolve_dataset_path(path: str = None) -> str:
    candidates = []
    if path:
        candidates.append(path)
    candidates.extend([
        "data/Origin_data.csv",
        "data/Orgin_data.csv",
        os.path.join("data", "Origin_data.csv"),
        os.path.join("data", "Orgin_data.csv"),
    ])
    for c in candidates:
        c_path = str(c)
        if os.path.exists(c_path):
            return c_path
    raise FileNotFoundError(
        "Could not find the dataset. Expected one of: " + ", ".join(candidates)
    )


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    lower_map = {c.lower(): c for c in df.columns}
    if "or" not in lower_map:
        raise ValueError(f"OR column not found in dataframe columns: {df.columns.tolist()}")
    if "sequence" not in lower_map and "seq" not in lower_map:
        raise ValueError(f"Sequence column not found in dataframe columns: {df.columns.tolist()}")
    if "smiles" not in lower_map:
        raise ValueError(f"SMILES column not found in dataframe columns: {df.columns.tolist()}")
    if "responsive" not in lower_map:
        raise ValueError(f"Responsive label column not found in dataframe columns: {df.columns.tolist()}")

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
    selected = ["idx", "OR", "Sequence", "SMILES", "Responsive"]
    normalized = normalized[selected].dropna().reset_index(drop=True)
    normalized["Responsive"] = normalized["Responsive"].astype(int)
    return normalized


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


def compute_positive_class_weight(labels: torch.Tensor, fallback: float = 1.0) -> float:
    """Return a weight for the positive class based on the class ratio.

    If the dataset is imbalanced, the positive label should contribute more to the
    loss. The weight is defined as negative_count / positive_count, which keeps the
    average contribution of positives and negatives comparable in a binary setting.
    """
    if labels is None:
        return fallback
    flat = labels.detach().reshape(-1).float()
    total = flat.numel()
    if total == 0:
        return fallback
    pos_count = flat.sum().item()
    if pos_count <= 0:
        return fallback
    neg_count = total - pos_count
    if neg_count <= 0:
        return fallback
    return float(neg_count / pos_count)


def _read_external_split_file(file_path: str):
    if not file_path or not os.path.exists(file_path):
        raise FileNotFoundError(f"External split file not found: {file_path}")
    split_df = pd.read_csv(file_path)
    lower_map = {col.lower(): col for col in split_df.columns}
    if "idx" not in lower_map:
        raise ValueError(f"External split file must contain an 'idx' column: {split_df.columns.tolist()}")
    if "dataset" not in lower_map and "split" not in lower_map:
        raise ValueError(f"External split file must contain a 'dataset' column: {split_df.columns.tolist()}")
    dataset_col = lower_map["dataset"] if "dataset" in lower_map else lower_map["split"]
    split_df = split_df.rename(columns={lower_map["idx"]: "idx", dataset_col: "dataset"})
    split_df = split_df[["idx", "dataset"]].dropna().copy()
    split_df["idx"] = split_df["idx"].astype(int)
    split_df["dataset"] = split_df["dataset"].astype(str).str.lower()
    return split_df


def _resolve_split_indices_from_file(df: pd.DataFrame, split_file: str):
    split_df = _read_external_split_file(split_file)
    train_ids = split_df.loc[split_df["dataset"].isin({"train", "training"}), "idx"].astype(int).tolist()
    test_ids = split_df.loc[split_df["dataset"].isin({"test", "testing", "val", "valid", "validation"}), "idx"].astype(int).tolist()
    if not train_ids or not test_ids:
        raise ValueError(f"External split file '{split_file}' does not define both train and test/val rows.")
    row_index_lookup = set(df["idx"].astype(int).tolist())
    train_idx = np.array([int(i) for i in train_ids if i in row_index_lookup], dtype=int)
    test_idx = np.array([int(i) for i in test_ids if i in row_index_lookup], dtype=int)
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError(f"No training/test rows matched the dataset indices in '{split_file}'.")
    return train_idx, test_idx


def _extract_model_feature(feature_type: str, raw_seq: str, pooled: bool = True, is_protein: bool = True):
    if is_protein:
        if feature_type not in PROTEIN_FEATURES:
            raise ValueError(f"Unsupported protein feature type: {feature_type}")
        return PROTEIN_FEATURES[feature_type](raw_seq, pooled=pooled)
    if feature_type not in LIGAND_FEATURES:
        raise ValueError(f"Unsupported ligand feature type: {feature_type}")
    return LIGAND_FEATURES[feature_type](raw_seq, pooled=pooled)


def load_precomputed_dataset(feature_path: str, expected_rows: int = None, df: pd.DataFrame = None):
    """Load a feature cache created by data2feature.py.

    The cache stores one feature vector for each unique protein/ligand and a set of
    index arrays indicating which unique features each sample uses. On the training
    side we reconstruct the per-sample matrices using those index arrays so that the
    training loop still sees a row-aligned dataset.
    """
    if not feature_path or not os.path.exists(feature_path):
        raise FileNotFoundError(f"Precomputed feature cache not found: {feature_path}")

    payload = np.load(feature_path, allow_pickle=True)
    row_count = int(np.asarray(payload["Responsive"]).shape[0])
    if expected_rows is not None and row_count != expected_rows:
        raise ValueError(
            f"Precomputed feature cache row count ({row_count}) does not match the dataset row count ({expected_rows}). "
            "Regenerate the feature file with the same CSV or remove the cache to recompute features."
        )

    protein_unique = torch.tensor(np.asarray(payload["protein_features"], dtype=np.float32), dtype=torch.float32)
    ligand_unique = torch.tensor(np.asarray(payload["ligand_features"], dtype=np.float32), dtype=torch.float32)
    protein_unique_mask = torch.tensor(np.asarray(payload["protein_mask"], dtype=bool), dtype=torch.bool)
    ligand_unique_mask = torch.tensor(np.asarray(payload["ligand_mask"], dtype=bool), dtype=torch.bool)
    protein_indices = np.asarray(payload["protein_indices"], dtype=np.int64)
    ligand_indices = np.asarray(payload["ligand_indices"], dtype=np.int64)
    labels = torch.tensor(np.asarray(payload["Responsive"], dtype=np.float32).reshape(-1, 1), dtype=torch.float32)

    # IMPORTANT: keep the unique feature tensors and the per-sample index maps
    # instead of expanding them into a per-sample copy. The expanded form is
    # (n_samples, max_len, dim), which for this dataset is ~83 GB; doing that per
    # fold exhausts RAM and gets the process killed. The dataset resolves each
    # row lazily through these index arrays.
    sample_count = labels.shape[0]
    if protein_indices.shape[0] != sample_count or ligand_indices.shape[0] != sample_count:
        raise ValueError(
            "Precomputed feature cache index arrays do not match the number of samples: "
            f"protein_indices={protein_indices.shape[0]}, ligand_indices={ligand_indices.shape[0]}, samples={sample_count}."
        )

    return {
        "protein": protein_unique,
        "ligand": ligand_unique,
        "protein_mask": protein_unique_mask,
        "ligand_mask": ligand_unique_mask,
        "protein_indices": protein_indices,
        "ligand_indices": ligand_indices,
        "labels": labels,
        "indices": np.arange(sample_count, dtype=int),
        "indexed": True,
        "raw": payload,
    }


def prepare_dataset(df: pd.DataFrame, config) -> Dict[str, np.ndarray]:
    feature_cache_path = getattr(config, "feature_cache_path", None)
    if feature_cache_path and os.path.exists(feature_cache_path) and not getattr(config, "force_recompute_features", False):
        _log(f"Loading precomputed features from {feature_cache_path}")
        return load_precomputed_dataset(feature_cache_path, expected_rows=len(df))

    protein_feats, ligand_feats = [], []
    protein_masks, ligand_masks = [], []
    labels = []
    valid_rows = []

    for idx, row in df.iterrows():
        protein_seq = str(row["Sequence"]).strip()
        smiles = str(row["SMILES"]).strip()
        label = int(row["Responsive"])
        if not protein_seq or not smiles:
            continue

        protein_vector = _extract_model_feature(
            config.protein_model,
            protein_seq,
            pooled=config.protein_pooled,
            is_protein=True,
        )
        ligand_vector = _extract_model_feature(
            config.ligand_model,
            smiles,
            pooled=config.ligand_pooled,
            is_protein=False,
        )

        protein_matrix, protein_mask = _ensure_matrix(protein_vector, config.max_protein_len)
        ligand_matrix, ligand_mask = _ensure_matrix(ligand_vector, config.max_ligand_len)

        protein_feats.append(protein_matrix)
        ligand_feats.append(ligand_matrix)
        protein_masks.append(protein_mask)
        ligand_masks.append(ligand_mask)
        labels.append(label)
        valid_rows.append(idx)

    if len(protein_feats) == 0:
        raise ValueError("No valid rows were encoded. Please check the dataset and feature model config.")

    protein_tensor = torch.tensor(np.stack(protein_feats), dtype=torch.float32)
    ligand_tensor = torch.tensor(np.stack(ligand_feats), dtype=torch.float32)
    protein_mask_tensor = torch.tensor(np.stack(protein_masks), dtype=torch.bool)
    ligand_mask_tensor = torch.tensor(np.stack(ligand_masks), dtype=torch.bool)
    label_tensor = torch.tensor(labels, dtype=torch.float32).reshape(-1, 1)
    return {
        "protein": protein_tensor,
        "ligand": ligand_tensor,
        "protein_mask": protein_mask_tensor,
        "ligand_mask": ligand_mask_tensor,
        "labels": label_tensor,
        "indices": np.array(valid_rows, dtype=int),
    }


class ProteinLigandDataset(Dataset):
    """Row-indexed dataset over a prepared feature dict.

    The dataset stores the shared feature tensors and resolves each requested row
    through ``row_indices`` (and, when the features are stored in unique form, the
    per-sample index maps). Subsets such as train/val splits therefore only keep an
    index array instead of materializing a second copy of the (very large) feature
    tensors, which previously exhausted RAM during cross-validation.
    """

    def __init__(self, protein, ligand, protein_mask, ligand_mask, labels, row_indices=None, protein_indices=None, ligand_indices=None):
        self.protein = protein
        self.ligand = ligand
        self.protein_mask = protein_mask
        self.ligand_mask = ligand_mask
        self.labels = labels
        if row_indices is None:
            row_indices = np.arange(labels.shape[0], dtype=np.int64)
        self.row_indices = np.asarray(row_indices, dtype=np.int64)
        self.protein_indices = None if protein_indices is None else np.asarray(protein_indices, dtype=np.int64)
        self.ligand_indices = None if ligand_indices is None else np.asarray(ligand_indices, dtype=np.int64)

    def __len__(self):
        return int(self.row_indices.shape[0])

    def __getitem__(self, idx):
        row = int(self.row_indices[idx])
        p = int(self.protein_indices[row]) if self.protein_indices is not None else row
        l = int(self.ligand_indices[row]) if self.ligand_indices is not None else row
        return (
            self.protein[p],
            self.ligand[l],
            self.protein_mask[p],
            self.ligand_mask[l],
            self.labels[row],
        )


def build_dataset(dataset: Dict[str, object], row_indices) -> "ProteinLigandDataset":
    """Build a protein-ligand dataset for the given row indices.

    This keeps the shared (possibly unique) feature tensors by reference and only
    records the selected rows, avoiding a full per-sample copy per split.
    """
    indices = np.asarray(row_indices, dtype=np.int64)
    return ProteinLigandDataset(
        dataset["protein"],
        dataset["ligand"],
        dataset["protein_mask"],
        dataset["ligand_mask"],
        dataset["labels"],
        row_indices=indices,
        protein_indices=dataset.get("protein_indices"),
        ligand_indices=dataset.get("ligand_indices"),
    )


def _grouped_split_indices(df: pd.DataFrame, key: str, test_size: float, random_state: int):
    group_values = df[key].astype(str).tolist()
    unique_groups = list(dict.fromkeys(group_values))
    majority_labels = []
    for g in unique_groups:
        values = df.loc[df[key].astype(str) == g, "Responsive"].to_numpy()
        majority_labels.append(1 if values.mean() >= 0.5 else 0)
    train_groups, test_groups = train_test_split(
        unique_groups,
        test_size=test_size,
        stratify=majority_labels,
        random_state=random_state,
    )
    train_idx = df.index[df[key].astype(str).isin(train_groups)].to_numpy()
    test_idx = df.index[df[key].astype(str).isin(test_groups)].to_numpy()
    return train_idx, test_idx


def split_dataset(df: pd.DataFrame, strategy: str, test_size: float = 0.2, random_state: int = 42, config=None):
    if strategy == "random":
        train_idx, test_idx = train_test_split(
            df.index.to_numpy(),
            test_size=test_size,
            stratify=df["Responsive"].to_numpy(),
            random_state=random_state,
        )
        return train_idx, test_idx
    if strategy == "sequence":
        return _grouped_split_indices(df, "Sequence", test_size, random_state)
    if strategy == "smiles":
        return _grouped_split_indices(df, "SMILES", test_size, random_state)
    if strategy == "idx":
        split_file = getattr(config, "idx_split_file", None) if config is not None else None
        if split_file is None:
            raise ValueError("External index split strategy requires config.idx_split_file to be set.")
        return _resolve_split_indices_from_file(df, split_file)
    raise ValueError(f"Unsupported split strategy: {strategy}")


def _load_idx_split_dir(split_dir: str, prefix: str):
    if not split_dir or not os.path.exists(split_dir):
        raise FileNotFoundError(f"Index split directory not found: {split_dir}")
    files = sorted(Path(split_dir).glob(f"{prefix}*.csv"))
    if not files:
        files = sorted(Path(split_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV split files were found under {split_dir} for prefix '{prefix}'.")
    return files


def make_cv_folds(df: pd.DataFrame, strategy: str, n_splits: int, random_state: int, config=None):
    if strategy == "random":
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        for train_idx, val_idx in skf.split(df["Sequence"], df["Responsive"]):
            yield train_idx, val_idx
        return

    if strategy in {"sequence", "smiles"}:
        group_col = "Sequence" if strategy == "sequence" else "SMILES"
        unique_groups = df[group_col].astype(str).unique().tolist()
        group_majority = []
        for g in unique_groups:
            cls = df.loc[df[group_col].astype(str) == g, "Responsive"].to_numpy()
            group_majority.append(1 if cls.mean() >= 0.5 else 0)
        skf = StratifiedKFold(n_splits=min(n_splits, len(unique_groups)), shuffle=True, random_state=random_state)
        for group_train, group_val in skf.split(unique_groups, group_majority):
            train_groups = [unique_groups[i] for i in group_train]
            val_groups = [unique_groups[i] for i in group_val]
            train_idx = df.index[df[group_col].astype(str).isin(train_groups)].to_numpy()
            val_idx = df.index[df[group_col].astype(str).isin(val_groups)].to_numpy()
            yield train_idx, val_idx
        return

    if strategy == "idx":
        split_dir = getattr(config, "idx_split_dir", None) if config is not None else None
        if split_dir is None:
            raise ValueError("Cross-validation with idx splitting requires config.idx_split_dir to be set.")
        prefix = getattr(config, "idx_split_prefix", "split")
        split_files = _load_idx_split_dir(split_dir, prefix)
        for split_file in split_files:
            train_idx, val_idx = _resolve_split_indices_from_file(df, str(split_file))
            yield train_idx, val_idx
        return

    raise ValueError(f"Unsupported CV split strategy: {strategy}")


def _run_inference(model, loader, device):
    """Run inference once and return the raw probabilities and labels as arrays.

    Returning the raw per-sample probabilities (instead of only aggregated metrics)
    is essential for downstream analysis: threshold search, bootstrap confidence
    intervals, and multi-seed comparison all need the individual predictions.
    """
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for protein, ligand, protein_mask, ligand_mask, y in loader:
            protein = protein.to(device)
            ligand = ligand.to(device)
            protein_mask = protein_mask.to(device)
            ligand_mask = ligand_mask.to(device)
            out = model(protein, ligand, protein_mask, ligand_mask)
            preds.extend(out.detach().cpu().flatten().tolist())
            labels.extend(y.detach().cpu().flatten().tolist())
    return np.asarray(preds, dtype=np.float64), np.asarray(labels, dtype=np.int64)


def compute_metrics(labels, preds, threshold: float = 0.5):
    labels = np.asarray(labels)
    preds = np.asarray(preds)
    threshold = float(threshold)
    pred_bin = (preds >= threshold).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(labels, pred_bin)),
        "precision": float(precision_score(labels, pred_bin, zero_division=0)),
        "recall": float(recall_score(labels, pred_bin, zero_division=0)),
        "f1": float(f1_score(labels, pred_bin, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, preds)) if len(np.unique(labels)) > 1 else 0.0,
        "pr_auc": float(average_precision_score(labels, preds)) if len(np.unique(labels)) > 1 else 0.0,
    }
    return metrics


def evaluate_model(model, loader, device, threshold: float = 0.5):
    preds, labels = _run_inference(model, loader, device)
    return compute_metrics(labels, preds, threshold=threshold)


def focal_loss_binary(pred: torch.Tensor, target: torch.Tensor, gamma: float = 2.0, alpha: float = 0.25, pos_weight: float = 1.0):
    pred = pred.clamp(min=1e-6, max=1.0 - 1e-6)
    target = target.float()
    ce_loss = -(target * torch.log(pred) + (1.0 - target) * torch.log(1.0 - pred))
    p_t = pred * target + (1.0 - pred) * (1.0 - target)
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
    if pos_weight is not None and pos_weight > 0:
        positive_mask = (target > 0.5).float()
        alpha_t = alpha_t * (positive_mask * float(pos_weight) + (1.0 - positive_mask))
    return (alpha_t * (1.0 - p_t).pow(gamma) * ce_loss).mean()


def compute_loss(pred: torch.Tensor, target: torch.Tensor, pos_weight: float, loss_type: str = "bce", gamma: float = 2.0, alpha: float = 0.25):
    criterion = nn.BCELoss(reduction="none")
    if loss_type == "focal":
        return focal_loss_binary(pred, target, gamma=gamma, alpha=alpha, pos_weight=pos_weight)
    weights = torch.where(target > 0.5, torch.full_like(target, pos_weight), torch.ones_like(target))
    return (criterion(pred, target) * weights).mean()


def train_one_fold(model, train_loader, val_loader, device, epochs: int, lr: float, writer: SummaryWriter = None, fold_id: int = 0, pos_weight: float = 1.0, loss_type: str = "bce", loss_gamma: float = 2.0, loss_alpha: float = 0.25, patience: int = 0, min_delta: float = 0.0, progress_prefix: str = ""):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    best_f1 = -1.0
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    pos_weight = float(pos_weight) if pos_weight is not None else 1.0
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        num_batch = 0
        for protein, ligand, protein_mask, ligand_mask, y in train_loader:
            protein = protein.to(device)
            ligand = ligand.to(device)
            protein_mask = protein_mask.to(device)
            ligand_mask = ligand_mask.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            output = model(protein, ligand, protein_mask, ligand_mask)
            loss = compute_loss(output, y, pos_weight=pos_weight, loss_type=loss_type, gamma=loss_gamma, alpha=loss_alpha)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * y.shape[0]
            num_batch += y.shape[0]
        avg_loss = epoch_loss / max(num_batch, 1)
        val_metrics = evaluate_model(model, val_loader, device)
        if writer is not None:
            writer.add_scalar(f"fold_{fold_id}/train_loss", avg_loss, epoch)
            writer.add_scalar(f"fold_{fold_id}/val_accuracy", val_metrics["accuracy"], epoch)
            writer.add_scalar(f"fold_{fold_id}/val_precision", val_metrics["precision"], epoch)
            writer.add_scalar(f"fold_{fold_id}/val_recall", val_metrics["recall"], epoch)
            writer.add_scalar(f"fold_{fold_id}/val_f1", val_metrics["f1"], epoch)
            writer.add_scalar(f"fold_{fold_id}/val_roc_auc", val_metrics["roc_auc"], epoch)
            writer.add_scalar(f"fold_{fold_id}/val_pr_auc", val_metrics["pr_auc"], epoch)
        improved = val_metrics["f1"] > (best_f1 + float(min_delta))
        if improved:
            best_f1 = val_metrics["f1"]
            best_epoch = epoch
            best_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        # Flush so that progress is visible even when stdout is redirected and the
        # process is later interrupted.
        _log(f"{progress_prefix}Fold {fold_id} | epoch {epoch}/{epochs} | loss={avg_loss:.4f} | val_f1={val_metrics['f1']:.4f}")
        if patience and epochs_without_improvement >= patience:
            _log(f"{progress_prefix}Early stopping at epoch {epoch} (best epoch {best_epoch}, best f1={best_f1:.4f}).")
            break
    if best_state is None:
        best_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
    return best_state, best_f1


def _make_model(protein_dim: int, ligand_dim: int, config):
    return ProteinLigandInteractionModel(
        protein_embed_dim=protein_dim,
        ligand_embed_dim=ligand_dim,
        hidden_dim=config.hidden_dim,
        protein_self_attn_layers=config.protein_self_attn_layers,
        ligand_self_attn_layers=config.ligand_self_attn_layers,
        cross_attn_layers=config.cross_attn_layers,
        num_heads=config.num_heads,
        fc_hidden_dims=config.fc_hidden_dims,
        dropout_rate=config.dropout_rate,
        max_protein_len=config.max_protein_len,
        max_ligand_len=config.max_ligand_len,
    )


def _load_inner_indices(inner_split_dir: str, fold_id: int, train_idx: np.ndarray, val_idx: np.ndarray, orig_idx: np.ndarray):
    """读取由 make_inner_splits.py 生成的 fold_{k}_inner.json，并校验与外层折一致。"""
    path = Path(inner_split_dir) / f"fold_{fold_id}_inner.json"
    if not path.exists():
        raise FileNotFoundError(f"Inner split file not found: {path}")
    payload = json.loads(path.read_text())
    lookup = {int(v): i for i, v in enumerate(orig_idx.tolist())}

    def _to_pos(ids):
        try:
            return np.array([lookup[int(i)] for i in ids], dtype=int)
        except KeyError as exc:
            raise ValueError(f"Inner split {path} references idx {exc} not present in dataset")

    inner_train = _to_pos(payload["inner_train"])
    inner_val = _to_pos(payload["inner_val"])
    tr_set, va_set = set(train_idx.tolist()), set(val_idx.tolist())
    it_set, iv_set = set(inner_train.tolist()), set(inner_val.tolist())
    if not it_set.isdisjoint(iv_set):
        raise ValueError(f"{path}: inner train and inner val overlap")
    if not it_set.isdisjoint(va_set) or not iv_set.isdisjoint(va_set):
        raise ValueError(f"{path}: outer validation rows leaked into inner split")
    if (it_set | iv_set) != tr_set:
        raise ValueError(f"{path}: inner split does not partition the outer training rows")
    return inner_train, inner_val


def _train_and_select_inner(model, train_loader, inner_val_loader, device, epochs: int, lr: float, pos_weight: float = 1.0, loss_type: str = "bce", loss_gamma: float = 2.0, loss_alpha: float = 0.25, writer: SummaryWriter = None, fold_id: int = 0, progress_prefix: str = ""):
    """内层训练：固定训练 epochs 轮，每轮在 inner val 上评估 F1@0.5，取最高轮（平局取最早）。"""
    optimizer = optim.Adam(model.parameters(), lr=lr)
    pos_weight = float(pos_weight) if pos_weight is not None else 1.0
    best_epoch = 1
    best_f1 = -1.0
    curve = []
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        num_batch = 0
        for protein, ligand, protein_mask, ligand_mask, y in train_loader:
            protein = protein.to(device)
            ligand = ligand.to(device)
            protein_mask = protein_mask.to(device)
            ligand_mask = ligand_mask.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            output = model(protein, ligand, protein_mask, ligand_mask)
            loss = compute_loss(output, y, pos_weight=pos_weight, loss_type=loss_type, gamma=loss_gamma, alpha=loss_alpha)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * y.shape[0]
            num_batch += y.shape[0]
        avg_loss = epoch_loss / max(num_batch, 1)
        metrics = evaluate_model(model, inner_val_loader, device)
        curve.append({
            "epoch": epoch,
            "train_loss": float(avg_loss),
            "inner_f1": float(metrics["f1"]),
            "inner_precision": float(metrics["precision"]),
            "inner_recall": float(metrics["recall"]),
            "inner_roc_auc": float(metrics["roc_auc"]),
            "inner_pr_auc": float(metrics["pr_auc"]),
        })
        if writer is not None:
            writer.add_scalar(f"fold_{fold_id}/inner_train_loss", avg_loss, epoch)
            for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
                writer.add_scalar(f"fold_{fold_id}/inner_val_{key}", metrics[key], epoch)
        if metrics["f1"] > best_f1:
            best_f1 = float(metrics["f1"])
            best_epoch = epoch
        _log(f"{progress_prefix}Fold {fold_id} | inner epoch {epoch}/{epochs} | loss={avg_loss:.4f} | inner_val_f1={metrics['f1']:.4f}")
    return best_epoch, best_f1, curve


def _train_fixed_epochs(model, train_loader, device, epochs: int, lr: float, pos_weight: float = 1.0, loss_type: str = "bce", loss_gamma: float = 2.0, loss_alpha: float = 0.25, writer: SummaryWriter = None, fold_id: int = 0, phase: str = "refit", progress_prefix: str = ""):
    """固定轮数训练（不评估验证集），用于按内层选出的 epoch 在完整外层训练折上 refit。"""
    optimizer = optim.Adam(model.parameters(), lr=lr)
    pos_weight = float(pos_weight) if pos_weight is not None else 1.0
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        num_batch = 0
        for protein, ligand, protein_mask, ligand_mask, y in train_loader:
            protein = protein.to(device)
            ligand = ligand.to(device)
            protein_mask = protein_mask.to(device)
            ligand_mask = ligand_mask.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            output = model(protein, ligand, protein_mask, ligand_mask)
            loss = compute_loss(output, y, pos_weight=pos_weight, loss_type=loss_type, gamma=loss_gamma, alpha=loss_alpha)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * y.shape[0]
            num_batch += y.shape[0]
        avg_loss = epoch_loss / max(num_batch, 1)
        if writer is not None:
            writer.add_scalar(f"fold_{fold_id}/{phase}_train_loss", avg_loss, epoch)
        _log(f"{progress_prefix}Fold {fold_id} | {phase} epoch {epoch}/{epochs} | loss={avg_loss:.4f}")


def _save_fold_predictions(output_dir: Path, fold_id: int, sample_idx: np.ndarray, labels: np.ndarray, preds: np.ndarray, threshold: float):
    """Persist per-sample predictions for one fold.

    The table contains the original dataset index, the true label, and the raw
    predicted probability. Bootstrap confidence intervals and multi-seed/paired
    comparisons all operate on this per-sample table, so it must be stored rather
    than the aggregated metrics alone.
    """
    pred_df = pd.DataFrame({
        "idx": np.asarray(sample_idx, dtype=int),
        "label": np.asarray(labels, dtype=int),
        "prob": np.asarray(preds, dtype=float),
    })
    pred_df["pred"] = (pred_df["prob"] >= float(threshold)).astype(int)
    pred_path = output_dir / f"fold_{fold_id}_preds.csv"
    pred_df.to_csv(pred_path, index=False)
    return pred_path


def _make_run_name(base_name: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{base_name}_{timestamp}" if base_name else f"run_{timestamp}"


def _config_to_dict(config) -> Dict[str, object]:
    config_dict = {}
    for key, value in vars(config).items():
        if isinstance(value, np.ndarray):
            config_dict[key] = value.tolist()
        elif isinstance(value, (np.integer, np.floating, np.bool_)):
            config_dict[key] = value.item()
        else:
            config_dict[key] = value
    return config_dict


def run_single_task(config):
    set_seed(config.seed)
    config.run_name = _make_run_name(config.run_name)
    device = torch.device(f"cuda:{config.gpu}" if torch.cuda.is_available() and config.gpu is not None else "cpu")

    dataset_path = resolve_dataset_path(config.dataset_path)
    df = normalize_dataframe(pd.read_csv(dataset_path))
    dataset = prepare_dataset(df, config)
    # The prepared feature dict keeps the (possibly unique) feature tensors and the
    # per-sample index maps. Subsets are created by build_dataset() below, which
    # only stores row indices instead of copying the large tensors.
    protein = dataset["protein"]
    ligand = dataset["ligand"]
    labels = dataset["labels"]

    # ------------------------------------------------------------------
    # Label-shuffle null control (--shuffle_labels >= 0).
    # The permutation is applied to the row<->label association only: the
    # multiset of labels (and therefore the positive rate) is preserved
    # exactly. Both the tensor used by the model and the dataframe column used
    # for stratified folding are permuted with the same permutation, so a plain
    # `--split_strategy random/sequence/smiles` run stays internally consistent.
    # When folds are supplied through `--split_strategy idx` (folds.json), the
    # fold membership is untouched and only the labels move -- that is the
    # intended design, it keeps the fold structure identical to the reference
    # run so the two are directly comparable.
    # ------------------------------------------------------------------
    shuffle_seed = int(getattr(config, "shuffle_labels", -1))
    if shuffle_seed >= 0:
        shuffle_rng = np.random.default_rng(shuffle_seed)
        perm = shuffle_rng.permutation(len(df))
        before = float(labels.detach().reshape(-1).mean().item())
        dataset["labels"] = labels[torch.as_tensor(perm, dtype=torch.long)]
        labels = dataset["labels"]
        df = df.copy()
        df["Responsive"] = df["Responsive"].to_numpy()[perm]
        after = float(labels.detach().reshape(-1).mean().item())
        _log(
            f"[shuffle-labels] seed={shuffle_seed}  permuted {len(perm):,} rows  "
            f"positive rate {before:.4f} -> {after:.4f} (must be identical)"
        )
        if abs(before - after) > 1e-9:
            raise RuntimeError("Label shuffle changed the class balance; refusing to train.")

    # Original dataset index for every row (positional arrays are indexed by order,
    # so map positional indices back to the true `idx` when persisting artifacts).
    orig_idx = df["idx"].to_numpy(dtype=np.int64)

    protein_dim = protein.shape[-1]
    ligand_dim = ligand.shape[-1]
    _log(f"Protein feature dim: {protein_dim}, ligand feature dim: {ligand_dim}")
    _log(f"Dataset size: {len(df)}")

    if config.cross_validation:
        output_dir = Path(config.output_dir) / config.run_name
        output_dir.mkdir(parents=True, exist_ok=True)
        log_dir = Path(config.tensorboard_dir) / config.run_name
        log_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=str(log_dir))
        threshold = float(getattr(config, "threshold", 0.5))
        patience = int(getattr(config, "patience", 0) or 0)
        nested_selection = bool(getattr(config, "nested_selection", False))
        inner_split_dir = getattr(config, "inner_split_dir", None)
        if nested_selection and not inner_split_dir:
            raise ValueError("--nested_selection requires --inner_split_dir")
        nested_records = []
        fold_metrics = []
        # Records for downstream analysis (bootstrap CI, multi-seed comparison):
        # fold_splits stores the exact sample indices per fold; oof_records
        # collects the pooled out-of-fold per-sample predictions.
        fold_splits = {}
        oof_records = []
        for fold_id, (train_idx, val_idx) in enumerate(make_cv_folds(df, config.split_strategy, config.n_splits, config.seed, config=config), start=1):
            train_idx = np.asarray(train_idx, dtype=int)
            val_idx = np.asarray(val_idx, dtype=int)
            fold_splits[f"fold_{fold_id}"] = {
                "train": orig_idx[train_idx].tolist(),
                "val": orig_idx[val_idx].tolist(),
            }
            train_dataset = build_dataset(dataset, train_idx)
            val_dataset = build_dataset(dataset, val_idx)
            # pin_memory=True: 每步要把 ~250 MB 的 padded 特征拷到 GPU，pinned
            # 内存能让 H2D 拷贝走 DMA 并异步进行；实测单步 260ms -> 221ms。
            # 它只影响内存页属性，不改变数值或随机性。
            val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, pin_memory=True)
            train_labels = labels[train_idx].reshape(-1)
            fold_pos_weight = compute_positive_class_weight(train_labels, fallback=getattr(config, "pos_weight", None) or 1.0)
            if nested_selection:
                # 嵌套选模：outer train 内再切 inner train/val，只用 inner val 选 epoch，
                # 再在完整 outer train 上 refit 恰好 best_epoch 轮；outer val 不参与任何选模。
                inner_train_idx, inner_val_idx = _load_inner_indices(inner_split_dir, fold_id, train_idx, val_idx, orig_idx)
                nested_seed = int(config.seed) * 1000 + int(fold_id)
                set_seed(nested_seed)
                inner_train_dataset = build_dataset(dataset, inner_train_idx)
                inner_val_dataset = build_dataset(dataset, inner_val_idx)
                inner_train_loader = DataLoader(inner_train_dataset, batch_size=config.batch_size, shuffle=True, pin_memory=True)
                inner_val_loader = DataLoader(inner_val_dataset, batch_size=config.batch_size, shuffle=False, pin_memory=True)
                inner_labels = labels[inner_train_idx].reshape(-1)
                inner_pos_weight = compute_positive_class_weight(inner_labels, fallback=getattr(config, "pos_weight", None) or 1.0)
                model_inner = _make_model(protein_dim, ligand_dim, config).to(device)
                model_hparams = dict(model_inner.hparams)
                best_epoch, best_inner_f1, inner_curve = _train_and_select_inner(
                    model_inner,
                    inner_train_loader,
                    inner_val_loader,
                    device,
                    config.epochs,
                    config.lr,
                    pos_weight=inner_pos_weight,
                    loss_type=getattr(config, "loss_type", "bce"),
                    loss_gamma=getattr(config, "loss_gamma", 2.0),
                    loss_alpha=getattr(config, "loss_alpha", 0.25),
                    writer=writer,
                    fold_id=fold_id,
                    progress_prefix=f"[CV nested {config.run_name}] ",
                )
                nested_records.append({
                    "fold": fold_id,
                    "nested_seed": nested_seed,
                    "best_epoch": int(best_epoch),
                    "best_inner_f1": float(best_inner_f1),
                    "n_inner_train": int(len(inner_train_idx)),
                    "n_inner_val": int(len(inner_val_idx)),
                    "n_inner_val_pos": int(labels[inner_val_idx].sum()),
                    "inner_curve": inner_curve,
                })
                _log(f"[CV nested {config.run_name}] fold {fold_id} selected best_epoch={best_epoch} (inner_val_f1={best_inner_f1:.4f})")
                del model_inner, inner_train_loader, inner_val_loader, inner_train_dataset, inner_val_dataset
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                # Refit：相同初始化种子，在完整 outer train 上训练恰好 best_epoch 轮。
                set_seed(nested_seed)
                train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, pin_memory=True)
                model = _make_model(protein_dim, ligand_dim, config).to(device)
                _train_fixed_epochs(
                    model,
                    train_loader,
                    device,
                    int(best_epoch),
                    config.lr,
                    pos_weight=fold_pos_weight,
                    loss_type=getattr(config, "loss_type", "bce"),
                    loss_gamma=getattr(config, "loss_gamma", 2.0),
                    loss_alpha=getattr(config, "loss_alpha", 0.25),
                    writer=writer,
                    fold_id=fold_id,
                    phase="refit",
                    progress_prefix=f"[CV nested refit {config.run_name}] ",
                )
                best_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
                model.load_state_dict(best_state)
                with open(output_dir / "nested_selection.json", "w", encoding="utf-8") as f:
                    json.dump({
                        "protocol": "select best epoch by inner-validation F1@0.5, then refit on full outer train for exactly best_epoch epochs",
                        "seed_convention": "nested_seed = seed * 1000 + fold_id (same seed for inner search and refit init)",
                        "folds": nested_records,
                    }, f, indent=2)
            else:
                train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, pin_memory=True)
                model = _make_model(protein_dim, ligand_dim, config).to(device)
                # 快照 hparams：fold 结束时 model 会被 del，之后写 metrics.json 时
                # 不能再访问 model.hparams。
                model_hparams = dict(model.hparams)
                best_state, best_f1 = train_one_fold(
                    model,
                    train_loader,
                    val_loader,
                    device,
                    config.epochs,
                    config.lr,
                    writer=writer,
                    fold_id=fold_id,
                    pos_weight=fold_pos_weight,
                    loss_type=getattr(config, "loss_type", "bce"),
                    loss_gamma=getattr(config, "loss_gamma", 2.0),
                    loss_alpha=getattr(config, "loss_alpha", 0.25),
                    patience=patience,
                    progress_prefix=f"[CV {config.run_name}] ",
                )
                model.load_state_dict(best_state)

            # Single inference pass: reuse the probabilities for both the metrics
            # and the persisted per-sample table.
            val_preds, val_labels = _run_inference(model, val_loader, device)
            metrics = compute_metrics(val_labels, val_preds, threshold=threshold)
            fold_metrics.append(metrics)
            _save_fold_predictions(output_dir, fold_id, orig_idx[val_idx], val_labels, val_preds, threshold)
            for sample_idx, label, prob in zip(orig_idx[val_idx].tolist(), val_labels.tolist(), val_preds.tolist()):
                record = {"fold": fold_id, "idx": int(sample_idx), "label": int(label), "prob": float(prob)}
                oof_records.append(record)
            torch.save(best_state, output_dir / f"fold_{fold_id}.pt")

            # Persist fold-level artifacts incrementally. If the run is interrupted
            # (e.g. killed by the OS), the folds completed so far are still usable
            # instead of being lost with the process.
            with open(output_dir / "folds.json", "w", encoding="utf-8") as f:
                json.dump(fold_splits, f)
            fold_metrics_df = pd.DataFrame(fold_metrics)
            fold_metrics_df.insert(0, "fold", np.arange(1, len(fold_metrics_df) + 1, dtype=int))
            fold_metrics_df.to_csv(output_dir / "fold_metrics.csv", index=False)
            pd.DataFrame(oof_records).to_csv(output_dir / "oof_preds.csv", index=False)
            _log(f"[CV {config.run_name}] fold {fold_id} finished | metrics={metrics}")

            # Release per-fold resources before the next fold starts.
            del model, train_loader, val_loader, train_dataset, val_dataset, best_state
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        writer.flush()
        writer.close()

        # Persist the exact fold splits so multi-seed comparison and bootstrap
        # resampling can be reproduced without re-running training.
        with open(output_dir / "folds.json", "w", encoding="utf-8") as f:
            json.dump(fold_splits, f)

        # Per-fold metrics table (one row per fold) instead of only the mean.
        fold_metrics_df = pd.DataFrame(fold_metrics)
        fold_metrics_df.insert(0, "fold", np.arange(1, len(fold_metrics_df) + 1, dtype=int))
        fold_metrics_df.to_csv(output_dir / "fold_metrics.csv", index=False)

        # Pooled out-of-fold predictions over all validation samples. Each sample
        # appears exactly once across folds, which is the standard input for ROC/PR
        # curves and bootstrap confidence intervals on cross-validation.
        oof_df = pd.DataFrame(oof_records)
        oof_df.to_csv(output_dir / "oof_preds.csv", index=False)

        avg_metrics = {k: float(np.mean([m[k] for m in fold_metrics])) for k in fold_metrics[0].keys()}
        std_metrics = {k: float(np.std([m[k] for m in fold_metrics])) for k in fold_metrics[0].keys()}
        pooled_metrics = compute_metrics(oof_df["label"].to_numpy(), oof_df["prob"].to_numpy(), threshold=threshold)
        _log(f"Cross-validation summary (mean): {avg_metrics}")
        _log(f"Cross-validation summary (std): {std_metrics}")
        _log(f"Cross-validation pooled OOF metrics: {pooled_metrics}")
        payload = {
            "run_name": config.run_name,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "config": _config_to_dict(config),
            # 记录模型自身的 hparams（尤其是 pooling 口径），否则无法从 metrics.json
            # 区分“padding 参与池化”的旧 run 与修复后的新 run。
            "model_hparams": model_hparams,
            "final_metrics": avg_metrics,
            "std_metrics": std_metrics,
            "pooled_oof_metrics": pooled_metrics,
        }
        if nested_selection:
            payload["nested_selection"] = nested_records
        with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return avg_metrics

    train_idx, val_idx = split_dataset(df, config.split_strategy, test_size=config.test_size, random_state=config.seed, config=config)
    train_dataset = build_dataset(dataset, train_idx)
    val_dataset = build_dataset(dataset, val_idx)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, pin_memory=True)

    model = ProteinLigandInteractionModel(
        protein_embed_dim=protein_dim,
        ligand_embed_dim=ligand_dim,
        hidden_dim=config.hidden_dim,
        protein_self_attn_layers=config.protein_self_attn_layers,
        ligand_self_attn_layers=config.ligand_self_attn_layers,
        cross_attn_layers=config.cross_attn_layers,
        num_heads=config.num_heads,
        fc_hidden_dims=config.fc_hidden_dims,
        dropout_rate=config.dropout_rate,
        max_protein_len=config.max_protein_len,
        max_ligand_len=config.max_ligand_len,
    ).to(device)

    output_dir = Path(config.output_dir) / config.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_dir = Path(config.tensorboard_dir) / config.run_name
    tensorboard_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(tensorboard_dir))
    optimizer = optim.Adam(model.parameters(), lr=config.lr)
    best_f1 = -1.0
    best_state = None
    patience = int(getattr(config, "patience", 0) or 0)
    epochs_without_improvement = 0
    pos_weight = compute_positive_class_weight(labels[train_idx].reshape(-1), fallback=getattr(config, "pos_weight", None) or 1.0)

    for epoch in range(1, config.epochs + 1):
        model.train()
        epoch_loss = 0.0
        num_examples = 0
        for batch_protein, batch_ligand, batch_protein_mask, batch_ligand_mask, batch_y in train_loader:
            batch_protein = batch_protein.to(device)
            batch_ligand = batch_ligand.to(device)
            batch_protein_mask = batch_protein_mask.to(device)
            batch_ligand_mask = batch_ligand_mask.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            pred = model(batch_protein, batch_ligand, batch_protein_mask, batch_ligand_mask)
            loss = compute_loss(
                pred,
                batch_y,
                pos_weight=pos_weight,
                loss_type=getattr(config, "loss_type", "bce"),
                gamma=getattr(config, "loss_gamma", 2.0),
                alpha=getattr(config, "loss_alpha", 0.25),
            )
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch_y.shape[0]
            num_examples += batch_y.shape[0]

        avg_loss = epoch_loss / max(num_examples, 1)
        metrics = evaluate_model(model, val_loader, device, threshold=getattr(config, "threshold", 0.5))
        writer.add_scalar("train_loss", avg_loss, epoch)
        for key, value in metrics.items():
            writer.add_scalar(f"val_{key}", value, epoch)

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
            torch.save(best_state, output_dir / "best_model.pt")
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        _log(f"Epoch {epoch}/{config.epochs} | loss={avg_loss:.4f} | val_f1={metrics['f1']:.4f}")
        if patience and epochs_without_improvement >= patience:
            _log(f"Early stopping at epoch {epoch} (best f1={best_f1:.4f}).")
            break

    if best_state is None:
        best_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
    torch.save(best_state, output_dir / "best_model.pt")

    # Restore the best checkpoint and evaluate once, keeping per-sample predictions
    # so threshold search and bootstrap CIs can reuse the same artifacts as CV runs.
    model.load_state_dict(best_state)
    threshold = float(getattr(config, "threshold", 0.5))
    val_preds, val_labels = _run_inference(model, val_loader, device)
    _save_fold_predictions(output_dir, 1, orig_idx[val_idx], val_labels, val_preds, threshold)
    final_metrics = compute_metrics(val_labels, val_preds, threshold=threshold)

    # Persist the exact train/val split for reproducibility.
    with open(output_dir / "folds.json", "w", encoding="utf-8") as f:
        json.dump({
            "fold_1": {
                "train": orig_idx[np.asarray(train_idx, dtype=int)].tolist(),
                "val": orig_idx[np.asarray(val_idx, dtype=int)].tolist(),
            }
        }, f)

    writer.flush(); writer.close()
    payload = {
        "run_name": config.run_name,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config": _config_to_dict(config),
        "model_hparams": model.hparams,
        "final_metrics": final_metrics,
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    _log(f"Final validation metrics: {final_metrics}")
    return final_metrics


def _parse_bool_flag(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def build_parser():
    parser = argparse.ArgumentParser(description="Train a protein-ligand interaction model using feature extraction from utils.py")
    parser.add_argument("--dataset_path", type=str, default=DEFAULT_CONFIG["dataset_path"])
    parser.add_argument("--feature_cache_path", type=str, default=DEFAULT_CONFIG["feature_cache_path"])
    parser.add_argument("--force_recompute_features", action="store_true", default=DEFAULT_CONFIG["force_recompute_features"])
    parser.add_argument("--idx_split_file", type=str, default=DEFAULT_CONFIG["idx_split_file"])
    parser.add_argument("--idx_split_dir", type=str, default=DEFAULT_CONFIG["idx_split_dir"])
    parser.add_argument("--idx_split_prefix", type=str, default=DEFAULT_CONFIG["idx_split_prefix"])
    parser.add_argument("--run_name", type=str, default=DEFAULT_CONFIG["run_name"])
    parser.add_argument("--output_dir", type=str, default=DEFAULT_CONFIG["output_dir"])
    parser.add_argument("--tensorboard_dir", type=str, default=DEFAULT_CONFIG["tensorboard_dir"])
    parser.add_argument("--protein_model", type=str, default=DEFAULT_CONFIG["protein_model"], choices=["prot_t5", "esm2", "prot_bert"])
    parser.add_argument("--ligand_model", type=str, default=DEFAULT_CONFIG["ligand_model"], choices=["chemberta2", "morgan"])
    parser.add_argument("--protein_pooled", type=str, default=str(DEFAULT_CONFIG["protein_pooled"]).lower(), choices=["true", "false"], help="Whether to use pooled protein embedding. Set to 'true' or 'false'.")
    parser.add_argument("--ligand_pooled", type=str, default=str(DEFAULT_CONFIG["ligand_pooled"]).lower(), choices=["true", "false"], help="Whether to use pooled ligand embedding. Set to 'true' or 'false'.")
    parser.add_argument("--split_strategy", type=str, default=DEFAULT_CONFIG["split_strategy"], choices=["random", "sequence", "smiles", "idx"])
    parser.add_argument("--cross_validation", action="store_true", default=DEFAULT_CONFIG["cross_validation"])
    parser.add_argument("--n_splits", type=int, default=DEFAULT_CONFIG["n_splits"])
    parser.add_argument("--test_size", type=float, default=DEFAULT_CONFIG["test_size"])
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"])
    parser.add_argument("--patience", type=int, default=DEFAULT_CONFIG["patience"], help="Early-stopping patience in epochs based on validation F1. 0 disables early stopping.")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_CONFIG["batch_size"])
    parser.add_argument("--lr", type=float, default=DEFAULT_CONFIG["lr"])
    parser.add_argument("--loss_type", type=str, default=DEFAULT_CONFIG["loss_type"], choices=["bce", "focal"], help="Loss function for training. 'bce' keeps the weighted binary cross-entropy; 'focal' uses focal loss for hard-example emphasis.")
    parser.add_argument("--loss_gamma", type=float, default=DEFAULT_CONFIG["loss_gamma"], help="Focal loss gamma parameter used when --loss_type focal is selected.")
    parser.add_argument("--loss_alpha", type=float, default=DEFAULT_CONFIG["loss_alpha"], help="Focal loss alpha parameter used when --loss_type focal is selected.")
    parser.add_argument("--pos_weight", type=float, default=DEFAULT_CONFIG["pos_weight"], help="Positive-class weight used for BCE loss. If omitted, it is computed automatically from the training labels.")
    parser.add_argument("--threshold", type=float, default=DEFAULT_CONFIG["threshold"], help="Decision threshold used for binary predictions.")
    parser.add_argument("--hidden_dim", type=int, default=DEFAULT_CONFIG["hidden_dim"])
    parser.add_argument("--protein_self_attn_layers", type=int, default=DEFAULT_CONFIG["protein_self_attn_layers"])
    parser.add_argument("--ligand_self_attn_layers", type=int, default=DEFAULT_CONFIG["ligand_self_attn_layers"])
    parser.add_argument("--cross_attn_layers", type=int, default=DEFAULT_CONFIG["cross_attn_layers"])
    parser.add_argument("--num_heads", type=int, default=DEFAULT_CONFIG["num_heads"])
    parser.add_argument("--fc_hidden_dims", type=str, default=",".join(map(str, DEFAULT_CONFIG["fc_hidden_dims"])))
    parser.add_argument("--dropout_rate", type=float, default=DEFAULT_CONFIG["dropout_rate"])
    parser.add_argument("--max_protein_len", type=int, default=DEFAULT_CONFIG["max_protein_len"])
    parser.add_argument("--max_ligand_len", type=int, default=DEFAULT_CONFIG["max_ligand_len"])
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"])
    parser.add_argument(
        "--shuffle_labels",
        type=int,
        default=DEFAULT_CONFIG["shuffle_labels"],
        help=(
            "Negative = off (default). A non-negative value is the RNG seed used to "
            "permute the label vector across all rows before training starts. The "
            "permutation preserves the exact class balance, so the only thing removed "
            "is the row<->label association. Used as a null control for whether a learned "
            "pattern depends on the labels at all; test AUROC should land near 0.5."
        ),
    )
    parser.add_argument("--gpu", type=int, default=DEFAULT_CONFIG["gpu"])
    parser.add_argument(
        "--nested_selection",
        action="store_true",
        default=DEFAULT_CONFIG["nested_selection"],
        help=(
            "Enable nested epoch selection: within each outer training fold, split out "
            "an inner validation split (from --inner_split_dir), pick best epoch by inner "
            "validation F1@0.5, then refit on the full outer training fold for exactly "
            "best_epoch epochs. Outer validation folds never participate in selection."
        ),
    )
    parser.add_argument(
        "--inner_split_dir",
        type=str,
        default=DEFAULT_CONFIG["inner_split_dir"],
        help="Directory containing fold_{k}_inner.json files produced by nested/make_inner_splits.py.",
    )
    return parser


def parse_config(args):
    fc_hidden_dims = [int(x.strip()) for x in args.fc_hidden_dims.split(",") if x.strip()]
    config = argparse.Namespace(
        dataset_path=args.dataset_path,
        feature_cache_path=args.feature_cache_path,
        force_recompute_features=args.force_recompute_features,
        run_name=args.run_name,
        output_dir=args.output_dir,
        tensorboard_dir=args.tensorboard_dir,
        protein_model=args.protein_model,
        ligand_model=args.ligand_model,
        protein_pooled=_parse_bool_flag(args.protein_pooled),
        ligand_pooled=_parse_bool_flag(args.ligand_pooled),
        idx_split_file=args.idx_split_file,
        idx_split_dir=args.idx_split_dir,
        idx_split_prefix=args.idx_split_prefix,
        split_strategy=args.split_strategy,
        cross_validation=args.cross_validation,
        n_splits=args.n_splits,
        test_size=args.test_size,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr=args.lr,
        loss_type=args.loss_type,
        loss_gamma=args.loss_gamma,
        loss_alpha=args.loss_alpha,
        pos_weight=args.pos_weight,
        threshold=args.threshold,
        hidden_dim=args.hidden_dim,
        protein_self_attn_layers=args.protein_self_attn_layers,
        ligand_self_attn_layers=args.ligand_self_attn_layers,
        cross_attn_layers=args.cross_attn_layers,
        num_heads=args.num_heads,
        fc_hidden_dims=fc_hidden_dims,
        dropout_rate=args.dropout_rate,
        max_protein_len=args.max_protein_len,
        max_ligand_len=args.max_ligand_len,
        seed=args.seed,
        shuffle_labels=args.shuffle_labels,
        gpu=args.gpu,
        nested_selection=args.nested_selection,
        inner_split_dir=args.inner_split_dir,
    )
    return config


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    config = parse_config(args)
    run_single_task(config)
