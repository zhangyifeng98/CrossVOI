"""Threshold search for a trained protein-ligand interaction model.

The decision threshold is NOT a training parameter: training only learns the
probability output, while the threshold is applied afterwards to turn that
probability into a binary prediction. Because the dataset is highly imbalanced,
the default 0.5 cut-off is usually far from optimal.

This script loads a trained checkpoint (best_model.pt or fold_*.pt), rebuilds the
exact same validation split that was used during training, runs inference once,
and then sweeps a range of thresholds to report the metrics at each cut-off. It
finally reports the threshold that maximizes a chosen objective (F1 by default).

Usage examples:
    # Search on the validation split of a single-run checkpoint
    python3 search_threshold.py --checkpoint runs/my_run/best_model.pt

    # Search on a specific cross-validation fold
    python3 search_threshold.py --checkpoint runs/my_run/fold_3.pt --fold 3

    # Optimize for a different metric and use a finer grid
    python3 search_threshold.py --checkpoint runs/my_run/best_model.pt \
        --objective f1 --threshold_min 0.05 --threshold_max 0.95 --threshold_step 0.01

    # Save the per-threshold table to CSV
    python3 search_threshold.py --checkpoint runs/my_run/best_model.pt \
        --output_csv runs/my_run/threshold_search.csv
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

# Reuse the exact same data pipeline and model definition as training so that the
# validation split and feature handling are guaranteed to match the trained model.
from models import ProteinLigandInteractionModel
from train import (
    build_dataset,
    make_cv_folds,
    normalize_dataframe,
    prepare_dataset,
    resolve_dataset_path,
    set_seed,
    split_dataset,
)


DEFAULT_CONFIG = {
    "checkpoint": None,
    "dataset_path": "data/Origin_data.csv",
    "feature_cache_path": "data/Origin_data_features.npz",
    "force_recompute_features": False,
    "idx_split_file": None,
    "idx_split_dir": None,
    "idx_split_prefix": "split",
    "protein_model": "prot_t5",
    "ligand_model": "chemberta2",
    "protein_pooled": False,
    "ligand_pooled": False,
    "split_strategy": "random",
    "cross_validation": False,
    "n_splits": 5,
    "fold": None,
    "test_size": 0.2,
    "hidden_dim": 256,
    "protein_self_attn_layers": 2,
    "ligand_self_attn_layers": 2,
    "cross_attn_layers": 2,
    "num_heads": 4,
    "fc_hidden_dims": [512, 256],
    "dropout_rate": 0.1,
    "max_protein_len": 400,
    "max_ligand_len": 200,
    "batch_size": 128,
    "threshold_min": 0.05,
    "threshold_max": 0.95,
    "threshold_step": 0.01,
    "objective": "f1",
    "seed": 42,
    "gpu": 0,
    "output_csv": None,
}


def _parse_bool_flag(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _resolve_val_indices(df: pd.DataFrame, config):
    """Rebuild the validation indices exactly as training did.

    For cross-validation we iterate the folds and pick the requested one. For a
    single run we reproduce the same train/test split with the same seed.
    """
    if config.cross_validation:
        folds = list(
            make_cv_folds(
                df,
                config.split_strategy,
                config.n_splits,
                config.seed,
                config=config,
            )
        )
        if not folds:
            raise ValueError("No cross-validation folds were produced.")
        fold = config.fold if config.fold is not None else 1
        if fold < 1 or fold > len(folds):
            raise ValueError(f"Requested fold {fold} is out of range (1..{len(folds)}).")
        _, val_idx = folds[fold - 1]
        return np.asarray(val_idx, dtype=int)

    _, val_idx = split_dataset(
        df,
        config.split_strategy,
        test_size=config.test_size,
        random_state=config.seed,
        config=config,
    )
    return np.asarray(val_idx, dtype=int)


def _collect_probabilities(model, loader, device):
    """Run inference once and return raw probabilities plus labels."""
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
    return np.asarray(preds), np.asarray(labels)


def _metrics_at_threshold(labels, preds, threshold: float):
    pred_bin = (preds >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(labels, pred_bin),
        "precision": precision_score(labels, pred_bin, zero_division=0),
        "recall": recall_score(labels, pred_bin, zero_division=0),
        "f1": f1_score(labels, pred_bin, zero_division=0),
    }


def search_threshold(config):
    set_seed(config.seed)
    device = torch.device(
        f"cuda:{config.gpu}" if torch.cuda.is_available() and config.gpu is not None else "cpu"
    )

    if not config.checkpoint or not os.path.exists(config.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {config.checkpoint}")

    dataset_path = resolve_dataset_path(config.dataset_path)
    df = normalize_dataframe(pd.read_csv(dataset_path))
    dataset = prepare_dataset(df, config)
    protein = dataset["protein"]
    ligand = dataset["ligand"]
    labels = dataset["labels"]

    protein_dim = protein.shape[-1]
    ligand_dim = ligand.shape[-1]

    val_idx = _resolve_val_indices(df, config)
    print(f"Validation samples: {len(val_idx)}")

    val_dataset = build_dataset(dataset, val_idx)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)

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

    state_dict = torch.load(config.checkpoint, map_location=device)
    model.load_state_dict(state_dict)
    print(f"Loaded checkpoint: {config.checkpoint}")

    preds, val_labels = _collect_probabilities(model, val_loader, device)

    # Threshold-independent ranking metrics, reported once for reference.
    roc_auc = roc_auc_score(val_labels, preds) if len(np.unique(val_labels)) > 1 else 0.0
    pr_auc = average_precision_score(val_labels, preds) if len(np.unique(val_labels)) > 1 else 0.0
    print(f"ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f}")

    thresholds = np.arange(
        config.threshold_min,
        config.threshold_max + 1e-9,
        config.threshold_step,
    )
    rows = [_metrics_at_threshold(val_labels, preds, float(t)) for t in thresholds]
    table = pd.DataFrame(rows)

    objective = config.objective
    if objective not in table.columns:
        raise ValueError(f"Objective '{objective}' is not a valid metric column: {table.columns.tolist()}")
    best_row = table.loc[table[objective].idxmax()]

    print("\nPer-threshold metrics:")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\nBest threshold by objective '{}':".format(objective))
    print(
        f"  threshold={best_row['threshold']:.4f} | "
        f"f1={best_row['f1']:.4f} | precision={best_row['precision']:.4f} | "
        f"recall={best_row['recall']:.4f} | accuracy={best_row['accuracy']:.4f}"
    )

    if config.output_csv:
        out_path = Path(config.output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out_path, index=False)
        print(f"Saved per-threshold table to {out_path}")

    summary = {
        "checkpoint": config.checkpoint,
        "objective": objective,
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "best_threshold": float(best_row["threshold"]),
        "best_metrics": {
            "accuracy": float(best_row["accuracy"]),
            "precision": float(best_row["precision"]),
            "recall": float(best_row["recall"]),
            "f1": float(best_row["f1"]),
        },
    }
    print("\nSummary:")
    print(json.dumps(summary, indent=2))
    return summary


def build_parser():
    parser = argparse.ArgumentParser(
        description="Search the optimal decision threshold on the validation split of a trained checkpoint."
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to a trained checkpoint (best_model.pt or fold_*.pt).")
    parser.add_argument("--dataset_path", type=str, default=DEFAULT_CONFIG["dataset_path"])
    parser.add_argument("--feature_cache_path", type=str, default=DEFAULT_CONFIG["feature_cache_path"])
    parser.add_argument("--force_recompute_features", action="store_true", default=DEFAULT_CONFIG["force_recompute_features"])
    parser.add_argument("--idx_split_file", type=str, default=DEFAULT_CONFIG["idx_split_file"])
    parser.add_argument("--idx_split_dir", type=str, default=DEFAULT_CONFIG["idx_split_dir"])
    parser.add_argument("--idx_split_prefix", type=str, default=DEFAULT_CONFIG["idx_split_prefix"])
    parser.add_argument("--protein_model", type=str, default=DEFAULT_CONFIG["protein_model"], choices=["prot_t5", "esm2", "prot_bert"])
    parser.add_argument("--ligand_model", type=str, default=DEFAULT_CONFIG["ligand_model"], choices=["chemberta2", "morgan"])
    parser.add_argument("--protein_pooled", type=str, default=str(DEFAULT_CONFIG["protein_pooled"]).lower(), choices=["true", "false"])
    parser.add_argument("--ligand_pooled", type=str, default=str(DEFAULT_CONFIG["ligand_pooled"]).lower(), choices=["true", "false"])
    parser.add_argument("--split_strategy", type=str, default=DEFAULT_CONFIG["split_strategy"], choices=["random", "sequence", "smiles", "idx"])
    parser.add_argument("--cross_validation", action="store_true", default=DEFAULT_CONFIG["cross_validation"])
    parser.add_argument("--n_splits", type=int, default=DEFAULT_CONFIG["n_splits"])
    parser.add_argument("--fold", type=int, default=DEFAULT_CONFIG["fold"], help="Which CV fold to evaluate when --cross_validation is set (1-based).")
    parser.add_argument("--test_size", type=float, default=DEFAULT_CONFIG["test_size"])
    parser.add_argument("--hidden_dim", type=int, default=DEFAULT_CONFIG["hidden_dim"])
    parser.add_argument("--protein_self_attn_layers", type=int, default=DEFAULT_CONFIG["protein_self_attn_layers"])
    parser.add_argument("--ligand_self_attn_layers", type=int, default=DEFAULT_CONFIG["ligand_self_attn_layers"])
    parser.add_argument("--cross_attn_layers", type=int, default=DEFAULT_CONFIG["cross_attn_layers"])
    parser.add_argument("--num_heads", type=int, default=DEFAULT_CONFIG["num_heads"])
    parser.add_argument("--fc_hidden_dims", type=str, default=",".join(map(str, DEFAULT_CONFIG["fc_hidden_dims"])))
    parser.add_argument("--dropout_rate", type=float, default=DEFAULT_CONFIG["dropout_rate"])
    parser.add_argument("--max_protein_len", type=int, default=DEFAULT_CONFIG["max_protein_len"])
    parser.add_argument("--max_ligand_len", type=int, default=DEFAULT_CONFIG["max_ligand_len"])
    parser.add_argument("--batch_size", type=int, default=DEFAULT_CONFIG["batch_size"])
    parser.add_argument("--threshold_min", type=float, default=DEFAULT_CONFIG["threshold_min"])
    parser.add_argument("--threshold_max", type=float, default=DEFAULT_CONFIG["threshold_max"])
    parser.add_argument("--threshold_step", type=float, default=DEFAULT_CONFIG["threshold_step"])
    parser.add_argument("--objective", type=str, default=DEFAULT_CONFIG["objective"], choices=["f1", "precision", "recall", "accuracy"], help="Metric to maximize when selecting the best threshold.")
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"])
    parser.add_argument("--gpu", type=int, default=DEFAULT_CONFIG["gpu"])
    parser.add_argument("--output_csv", type=str, default=DEFAULT_CONFIG["output_csv"], help="Optional path to save the per-threshold metrics table as CSV.")
    return parser


def parse_config(args):
    fc_hidden_dims = [int(x.strip()) for x in args.fc_hidden_dims.split(",") if x.strip()]
    return argparse.Namespace(
        checkpoint=args.checkpoint,
        dataset_path=args.dataset_path,
        feature_cache_path=args.feature_cache_path,
        force_recompute_features=args.force_recompute_features,
        idx_split_file=args.idx_split_file,
        idx_split_dir=args.idx_split_dir,
        idx_split_prefix=args.idx_split_prefix,
        protein_model=args.protein_model,
        ligand_model=args.ligand_model,
        protein_pooled=_parse_bool_flag(args.protein_pooled),
        ligand_pooled=_parse_bool_flag(args.ligand_pooled),
        split_strategy=args.split_strategy,
        cross_validation=args.cross_validation,
        n_splits=args.n_splits,
        fold=args.fold,
        test_size=args.test_size,
        hidden_dim=args.hidden_dim,
        protein_self_attn_layers=args.protein_self_attn_layers,
        ligand_self_attn_layers=args.ligand_self_attn_layers,
        cross_attn_layers=args.cross_attn_layers,
        num_heads=args.num_heads,
        fc_hidden_dims=fc_hidden_dims,
        dropout_rate=args.dropout_rate,
        max_protein_len=args.max_protein_len,
        max_ligand_len=args.max_ligand_len,
        batch_size=args.batch_size,
        threshold_min=args.threshold_min,
        threshold_max=args.threshold_max,
        threshold_step=args.threshold_step,
        objective=args.objective,
        seed=args.seed,
        gpu=args.gpu,
        output_csv=args.output_csv,
    )


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    config = parse_config(args)
    search_threshold(config)
