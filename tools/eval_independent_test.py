#!/usr/bin/env python3
"""Score an external test set with the five fold checkpoints of one CV run.

WHY THIS EXISTS
    ``train.py`` only evaluates the fold it is currently training on.  An
    external table of new receptor-ligand pairs therefore has no scorer: you
    would have to re-implement the feature tensors, the fold-to-fold ensemble
    and the metric definitions by hand, and any tiny difference from the
    training pipeline (column order, masking, decision threshold) would silently
    change the numbers.  This script does that one job, using the same feature
    cache format, the same model class and the same ``compute_metrics`` call as
    the training run.

WHEN TO RUN IT
    - A new CSV with OR / Sequence / SMILES / Response columns has to be scored
      against a finished five-fold run under ``paper_revision/runs_poolfix/``.
    - You want both the five-fold probability average and each fold on its own,
      to see whether the ensemble is being pulled down by one fold.

WHAT IT COMPUTES
    probs   One probability per fold, plus their mean (the ensemble readout).
            Every fold model is a full model; averaging them is a plain average
            of probabilities, not a weighted or logit-space average.
    metrics accuracy / precision / recall / f1 at the run's own decision
            threshold, and threshold-free roc_auc / pr_auc.
    subset  When ``--reference_csv`` is given, each row is flagged with whether
            the exact (Sequence, SMILES) pair already occurred in that reference
            table.  Rows that did are *not* independent test points -- the model
            may have been trained on them -- so their metrics are reported
            separately instead of being mixed into the headline number.

WHAT IT DOES NOT DO
    It does not re-tune the threshold, re-fit anything, or touch the checkpoints.
    A low score here is a property of the frozen model, not of this script.
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from models import ProteinLigandInteractionModel  # noqa: E402
from train import compute_metrics  # noqa: E402


def load_features(feature_path):
    """Expand the unique-feature cache back to one row per sample."""
    payload = np.load(feature_path, allow_pickle=True)
    protein = torch.tensor(np.asarray(payload["protein_features"]), dtype=torch.float32)
    ligand = torch.tensor(np.asarray(payload["ligand_features"]), dtype=torch.float32)
    protein_mask = torch.tensor(np.asarray(payload["protein_mask"]), dtype=torch.bool)
    ligand_mask = torch.tensor(np.asarray(payload["ligand_mask"]), dtype=torch.bool)
    p_idx = np.asarray(payload["protein_indices"], dtype=np.int64)
    l_idx = np.asarray(payload["ligand_indices"], dtype=np.int64)
    labels = np.asarray(payload["Responsive"], dtype=np.int64).reshape(-1)
    return protein, ligand, protein_mask, ligand_mask, p_idx, l_idx, labels


def build_model(hparams):
    return ProteinLigandInteractionModel(
        protein_embed_dim=int(hparams["protein_embed_dim"]),
        ligand_embed_dim=int(hparams["ligand_embed_dim"]),
        hidden_dim=int(hparams["hidden_dim"]),
        protein_self_attn_layers=int(hparams["protein_self_attn_layers"]),
        ligand_self_attn_layers=int(hparams["ligand_self_attn_layers"]),
        cross_attn_layers=int(hparams["cross_attn_layers"]),
        num_heads=int(hparams["num_heads"]),
        fc_hidden_dims=list(hparams["fc_hidden_dims"]),
        dropout_rate=float(hparams["dropout_rate"]),
        max_protein_len=int(hparams["max_protein_len"]),
        max_ligand_len=int(hparams["max_ligand_len"]),
    )


def predict(model, protein, ligand, protein_mask, ligand_mask, p_idx, l_idx,
            device, batch_size=32):
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(p_idx), batch_size):
            sl = slice(start, start + batch_size)
            out = model(
                protein[p_idx[sl]].to(device),
                ligand[l_idx[sl]].to(device),
                protein_mask[p_idx[sl]].to(device),
                ligand_mask[l_idx[sl]].to(device),
            )
            probs.append(out.detach().cpu().flatten().numpy())
    return np.concatenate(probs).astype(np.float64)


def print_block(name, metrics, n_pos, n_total):
    print(
        f"  {name:<22s} n={n_total:>3d} pos={n_pos:>3d}  "
        f"AUROC={metrics['roc_auc']:.4f}  AUPRC={metrics['pr_auc']:.4f}  "
        f"ACC={metrics['accuracy']:.4f}  P={metrics['precision']:.4f}  "
        f"R={metrics['recall']:.4f}  F1={metrics['f1']:.4f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", required=True,
                        help="npz cache written by data2feature.py for the test CSV")
    parser.add_argument("--csv", required=True,
                        help="the normalized test CSV (idx / OR / Sequence / SMILES / Responsive)")
    parser.add_argument("--run_dir", required=True,
                        help="a runs_poolfix/<run> directory holding fold_*.pt and metrics.json")
    parser.add_argument("--reference_csv", default=None,
                        help="training CSV used to flag pairs the model may already have seen")
    parser.add_argument("--threshold", type=float, default=None,
                        help="decision threshold; default = the run's own config.threshold")
    parser.add_argument("--out_dir", default="reports/independent_test",
                        help="where predictions.csv and metrics.json are written")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    run_metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    hparams = run_metrics["model_hparams"]
    threshold = float(args.threshold if args.threshold is not None
                      else run_metrics["config"].get("threshold", 0.5))

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    protein, ligand, protein_mask, ligand_mask, p_idx, l_idx, labels = load_features(args.features)
    table = pd.read_csv(args.csv)

    fold_files = sorted(glob.glob(str(run_dir / "fold_*.pt")))
    if not fold_files:
        raise FileNotFoundError(f"No fold_*.pt under {run_dir}")
    print(f"[eval] {len(fold_files)} folds, threshold={threshold:.2f}, device={device}")

    fold_probs = {}
    for fold_file in fold_files:
        model = build_model(hparams).to(device)
        model.load_state_dict(torch.load(fold_file, map_location=device))
        name = Path(fold_file).stem
        fold_probs[name] = predict(model, protein, ligand, protein_mask, ligand_mask,
                                   p_idx, l_idx, device)
    prob_matrix = np.vstack([fold_probs[k] for k in sorted(fold_probs)])
    ensemble = prob_matrix.mean(axis=0)

    # --- optional leakage flag ------------------------------------------------
    if args.reference_csv:
        ref = pd.read_csv(args.reference_csv)
        seen = set(zip(ref["Sequence"].astype(str), ref["SMILES"].astype(str)))
        is_seen = np.array([(str(s), str(m)) in seen
                            for s, m in zip(table["Sequence"], table["SMILES"])])
    else:
        is_seen = np.zeros(len(table), dtype=bool)

    results = {"run_dir": str(run_dir), "threshold": threshold,
               "n_total": int(len(table)), "n_positive": int(labels.sum()),
               "positive_rate": float(labels.mean())}

    print("\n=== per fold (all rows) ===")
    results["folds"] = {}
    for name in sorted(fold_probs):
        m = compute_metrics(labels, fold_probs[name], threshold=threshold)
        results["folds"][name] = m
        print_block(name, m, int(labels.sum()), len(labels))

    print("\n=== five-fold probability average ===")
    ens_all = compute_metrics(labels, ensemble, threshold=threshold)
    results["ensemble_all"] = ens_all
    print_block("ensemble / all", ens_all, int(labels.sum()), len(labels))
    for fold_name, m in results["folds"].items():
        results.setdefault("ensemble_minus_fold", {})[fold_name] = {
            k: ens_all[k] - m[k] for k in ens_all}

    results["n_pair_seen"] = int(is_seen.sum())
    results["n_pair_unseen"] = int((~is_seen).sum())
    if is_seen.any() and (~is_seen).any():
        print("\n=== ensemble split by whether the exact pair was in the reference table ===")
        for label_name, mask in (("seen pair", is_seen), ("unseen pair", ~is_seen)):
            if mask.sum() == 0:
                continue
            m = compute_metrics(labels[mask], ensemble[mask], threshold=threshold)
            key = label_name.replace(' ', '_')
            results[f"ensemble_{key}"] = m
            results[f"n_{key}"] = int(mask.sum())
            print_block(label_name, m, int(labels[mask].sum()), int(mask.sum()))

        print("\n=== per fold, unseen pairs only ===")
        results["folds_unseen_pair"] = {}
        for name in sorted(fold_probs):
            m = compute_metrics(labels[~is_seen], fold_probs[name][~is_seen],
                                threshold=threshold)
            results["folds_unseen_pair"][name] = m
            print_block(name, m, int(labels[~is_seen].sum()), int((~is_seen).sum()))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred = table.copy()
    for name in sorted(fold_probs):
        pred[f"prob_{name}"] = fold_probs[name]
    pred["prob_mean"] = ensemble
    pred["pred"] = (ensemble >= threshold).astype(int)
    # Two spellings of the same fact: a numeric flag for arithmetic and a
    # yes/no string so the table can be read without a legend. "novel" means the
    # exact (Sequence, SMILES) pair never occurred in the reference table; the
    # two components may still each have occurred, so this is not a claim about
    # unseen receptors or unseen molecules.
    pred["pair_seen_in_reference"] = np.where(is_seen, 1, 0)
    pred["novel_pair"] = np.where(is_seen, "no", "yes")
    pred["correct"] = (pred["pred"] == pred["Responsive"]).astype(int)
    ordered = ["idx"] + (["Name"] if "Name" in pred.columns else []) + [
        "OR", "SMILES", "Sequence", "Responsive", "novel_pair",
        "pair_seen_in_reference"] + [f"prob_{n}" for n in sorted(fold_probs)] + [
        "prob_mean", "pred", "correct"]
    pred = pred[[c for c in ordered if c in pred.columns]]
    pred.to_csv(out_dir / "predictions.csv", index=False)
    # Novel pairs first: they are the rows that carry the test claim, the
    # already-seen rows are a reference block underneath.
    sort_cols = ["OR"] + (["Name"] if "Name" in pred.columns else [])
    pred.loc[pred["novel_pair"] == "no"].sort_values(sort_cols).pipe(
        lambda seen: pd.concat([
            pred.loc[pred["novel_pair"] == "yes"].sort_values(sort_cols),
            seen,
        ])).to_csv(out_dir / "predictions_by_novelty.csv", index=False)
    (out_dir / "metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Flat metrics table so the numbers can be pasted into a report directly.
    rows = []
    for scope, values in (("all_rows", results.get("ensemble_all")),
                          ("novel_pairs_only", results.get("ensemble_unseen_pair")),
                          ("seen_pairs_only", results.get("ensemble_seen_pair"))):
        if not values:
            continue
        n_key = {"all_rows": "n_total", "novel_pairs_only": "n_unseen_pair",
                 "seen_pairs_only": "n_seen_pair"}[scope]
        rows.append({"scope": scope, "threshold": threshold,
                     "n": results.get(n_key, results["n_total"]),
                     **{k: round(v, 6) for k, v in values.items()}})
    for name, values in results["folds"].items():
        rows.append({"scope": name, "threshold": threshold, "n": results["n_total"],
                     **{k: round(v, 6) for k, v in values.items()}})
    pd.DataFrame(rows).to_csv(out_dir / "metrics_summary.csv", index=False)
    print(f"\n[eval] wrote predictions.csv / predictions_by_novelty.csv / "
          f"metrics_summary.csv / metrics.json under {out_dir}")


if __name__ == "__main__":
    main()
