#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Publish trained CrossVOI checkpoints to a HuggingFace Hub repository.

WHY THIS EXISTS
---------------
Trained checkpoints are deliberately kept out of the code repository (see the
"Data and artefact policy" section of the top-level README). To share them they
are uploaded to a HuggingFace Hub *model* repository, which is what
``tools/hf_checkpoint.py`` reads from.

This tool takes one or more local run directories produced by ``train.py``,
validates every checkpoint against its architecture, writes a small
``config.json`` next to the weights, generates a model card and uploads the
whole package.

WHAT IT UPLOADS
---------------
For each run directory::

    runs/<run_name>/
        fold_<k>.pt      # state_dict checkpoints written by train.py (one per CV fold)
        best_model.pt    # (if present)
        metrics.json     # original training metrics, or a minimal synthesised one
        config.json      # normalised metadata: arch, hparams, encoders, threshold
        folds.json       # CV train/val row indices (when present; disable with
                         # --no-folds-json)

With ``--include-predictions`` the run's ``oof_preds.csv``, ``fold_metrics.csv``
and ``fold_<k>_preds.csv`` are uploaded too, so the CV report and paired-AUC
tools can run directly against the Hub package. Passing ``--include-predictions``
is recommended when publishing a complete five-fold CV split, because the
multi-fold probes need ``folds.json`` and the report tools need
``oof_preds.csv``.

Plus a repository-level ``README.md`` model card (unless ``--no-model-card`` or a
custom ``--model-card`` is supplied). Raw data, feature caches, pretrained
encoder weights and split CSV files are intentionally not uploaded.

USAGE
-----
Dry run first (writes the staging tree and validates weights, no network)::

    python tools/publish_checkpoints.py \\
        --repo-id <owner>/<repo> \\
        --run-dir runs/random_cv_seed1_20261026_205533 \\
        --run-dir runs/seqsim_t70_cv_seed1_20261028_193213 \\
        --run-dir runs/ligsim_t70_cv_seed1_20261028_193215 \\
        --include-predictions \\
        --dry-run --staging-dir tmp/hf_staging

Then upload (requires ``hf auth login`` or ``HF_TOKEN``)::

    python tools/publish_checkpoints.py \\
        --repo-id <owner>/<repo> \\
        --run-dir runs/random_cv_seed1_20261026_205533 \\
        --run-dir runs/seqsim_t70_cv_seed1_20261028_193213 \\
        --run-dir runs/ligsim_t70_cv_seed1_20261028_193215 \\
        --include-predictions \\
        --commit-message "Add seed-1 random / seqsim70 / ligsim70 five-fold checkpoints"

Pass ``--run-dir`` several times to publish multiple runs in one commit. Note
that a second invocation replaces the auto-generated model card with one that
only lists the runs given in that invocation; use ``--no-model-card`` or a
custom ``--model-card`` to keep the existing card.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

_FOLD_RE = re.compile(r"^fold_(\d+)\.pt$")
_CONFIG_WEIGHT_RE = re.compile(r"^classifier\.(\d+)\.weight$")

ARCH_KEYS = (
    "hidden_dim",
    "protein_self_attn_layers",
    "ligand_self_attn_layers",
    "cross_attn_layers",
    "num_heads",
    "fc_hidden_dims",
    "dropout_rate",
    "max_protein_len",
    "max_ligand_len",
)

ARCH_DEFAULTS: Dict[str, object] = {
    "hidden_dim": 256,
    "protein_self_attn_layers": 2,
    "ligand_self_attn_layers": 2,
    "cross_attn_layers": 2,
    "num_heads": 4,
    "fc_hidden_dims": [512, 256],
    "dropout_rate": 0.1,
    "max_protein_len": 400,
    "max_ligand_len": 200,
}

TRAINING_KEYS = (
    "epochs",
    "batch_size",
    "lr",
    "loss_type",
    "loss_gamma",
    "loss_alpha",
    "pos_weight",
    "patience",
    "n_splits",
    "test_size",
    "cross_validation",
)


def _log(message: str) -> None:
    print(message, flush=True)


# ---------------------------------------------------------------------------
# Checkpoint inspection
# ---------------------------------------------------------------------------
def discover_checkpoints(run_dir: Path) -> List[Path]:
    """Return fold_*.pt sorted numerically, then best_model.pt if present."""
    fold_files = sorted(
        run_dir.glob("fold_*.pt"),
        key=lambda p: int(_FOLD_RE.match(p.name).group(1)) if _FOLD_RE.match(p.name) else 10**9,
    )
    checkpoints = list(fold_files)
    best_model = run_dir / "best_model.pt"
    if best_model.exists():
        checkpoints.append(best_model)
    return checkpoints


def read_state_dict(checkpoint_path: Path) -> Dict[str, object]:
    """Load a checkpoint, accepting raw or wrapped state dicts."""
    import torch

    obj = torch.load(str(checkpoint_path), map_location="cpu")
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict"):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
        return obj
    raise ValueError(f"Unsupported checkpoint object in {checkpoint_path}: {type(obj)!r}")


def _count_layers(state: Dict[str, object], prefix: str) -> int:
    indices = set()
    for key in state:
        if not key.startswith(prefix + "."):
            continue
        parts = key.split(".")
        if len(parts) > 1 and parts[1].isdigit():
            indices.add(int(parts[1]))
    return (max(indices) + 1) if indices else 0


def _classifier_dims(state: Dict[str, object]) -> List[int]:
    linear_layers: List[Tuple[int, Tuple[int, ...]]] = []
    for key, value in state.items():
        match = _CONFIG_WEIGHT_RE.match(key)
        if not match:
            continue
        # BatchNorm weights share the `classifier.<i>.weight` pattern but are
        # 1-D; Linear weights are 2-D.
        if getattr(value, "ndim", 0) != 2:
            continue
        linear_layers.append((int(match.group(1)), tuple(value.shape)))
    linear_layers.sort()
    dims: List[int] = []
    for _, shape in linear_layers:
        if shape and shape[0] != 1:  # the final Linear(..., 1) is the logit layer
            dims.append(int(shape[0]))
    return dims


def infer_model_hparams(run_dir: Path, metrics: Dict[str, object]) -> Dict[str, object]:
    """Build the full model hyperparameter dict from metrics + checkpoint weights.

    The checkpoint state dict is the ground truth for tensor shapes; the run's
    ``metrics.json`` supplies the non-tensor hyperparameters (num_heads,
    dropout_rate, max lengths) and is used to cross-check.
    """
    config = metrics.get("config", {}) or {}
    stored = dict(metrics.get("model_hparams", {}) or {})

    checkpoints = discover_checkpoints(run_dir)
    if not checkpoints:
        raise FileNotFoundError(f"No fold_*.pt or best_model.pt found in {run_dir}")
    state = read_state_dict(checkpoints[0])

    if "protein_projection.weight" not in state or "ligand_projection.weight" not in state:
        raise ValueError(
            f"Checkpoint {checkpoints[0]} does not look like a CrossVOI "
            "ProteinLigandInteractionModel state dict."
        )

    hidden_dim = int(state["protein_projection.weight"].shape[0])
    protein_dim = int(state["protein_projection.weight"].shape[1])
    ligand_dim = int(state["ligand_projection.weight"].shape[1])

    hparams: Dict[str, object] = dict(ARCH_DEFAULTS)
    for key in ARCH_KEYS:
        if stored.get(key) is not None:
            hparams[key] = stored[key]
        elif config.get(key) is not None:
            hparams[key] = config[key]

    # Ground truth from the weights.
    hparams["hidden_dim"] = hidden_dim
    hparams["protein_self_attn_layers"] = _count_layers(state, "protein_self_attn")
    hparams["ligand_self_attn_layers"] = _count_layers(state, "ligand_self_attn")
    hparams["cross_attn_layers"] = _count_layers(state, "protein_cross_attn")
    classifier_dims = _classifier_dims(state)
    if classifier_dims:
        hparams["fc_hidden_dims"] = classifier_dims

    for key in ARCH_KEYS:
        if stored.get(key) is not None and stored[key] != hparams.get(key):
            if key in {"hidden_dim", "protein_self_attn_layers", "ligand_self_attn_layers",
                       "cross_attn_layers", "fc_hidden_dims"}:
                _log(f"[warn] metrics.json {key}={stored[key]!r} disagrees with checkpoint; "
                     f"using {hparams[key]!r}.")
    if not metrics:
        _log("[warn] No metrics.json found; num_heads/dropout/max lengths fall back to defaults "
             "unless supplied in config.json.")

    hparams["protein_embed_dim"] = protein_dim
    hparams["ligand_embed_dim"] = ligand_dim
    hparams["pooling"] = str(stored.get("pooling", "masked_mean"))
    hparams["fc_hidden_dims"] = [int(x) for x in hparams["fc_hidden_dims"]]
    return hparams


def validate_checkpoint(checkpoint_path: Path, hparams: Dict[str, object]) -> None:
    """Instantiate the model and verify the checkpoint loads exactly."""
    from crossvoi.core.model import ProteinLigandInteractionModel

    model = ProteinLigandInteractionModel(
        protein_embed_dim=int(hparams["protein_embed_dim"]),
        ligand_embed_dim=int(hparams["ligand_embed_dim"]),
        hidden_dim=int(hparams["hidden_dim"]),
        protein_self_attn_layers=int(hparams["protein_self_attn_layers"]),
        ligand_self_attn_layers=int(hparams["ligand_self_attn_layers"]),
        cross_attn_layers=int(hparams["cross_attn_layers"]),
        num_heads=int(hparams["num_heads"]),
        fc_hidden_dims=[int(x) for x in hparams["fc_hidden_dims"]],
        dropout_rate=float(hparams["dropout_rate"]),
        max_protein_len=int(hparams["max_protein_len"]),
        max_ligand_len=int(hparams["max_ligand_len"]),
        pooling=str(hparams["pooling"]),
    )
    state = read_state_dict(checkpoint_path)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(
            f"{checkpoint_path} is missing {len(missing)} parameters, e.g. {missing[:5]}. "
            "Architecture inference failed; check the checkpoint and metrics.json."
        )
    if unexpected:
        _log(f"[warn] {checkpoint_path.name}: ignoring {len(unexpected)} unexpected keys, "
             f"e.g. {unexpected[:5]}")


# ---------------------------------------------------------------------------
# Metadata + model card
# ---------------------------------------------------------------------------
def build_config_json(
    run_name: str,
    metrics: Dict[str, object],
    hparams: Dict[str, object],
    checkpoint_names: List[str],
) -> Dict[str, object]:
    config = metrics.get("config", {}) or {}
    return {
        "format": "crossvoi-checkpoint-v1",
        "run_name": run_name,
        "checkpoints": checkpoint_names,
        "arch": {key: hparams[key] for key in ARCH_KEYS},
        "model_hparams": hparams,
        "feature_encoders": {
            "protein_model": config.get("protein_model"),
            "ligand_model": config.get("ligand_model"),
            "protein_pooled": config.get("protein_pooled"),
            "ligand_pooled": config.get("ligand_pooled"),
        },
        "decision_threshold": config.get("threshold"),
        "split": {
            "strategy": config.get("split_strategy"),
            "split_dir": config.get("idx_split_dir"),
            "split_file": config.get("idx_split_file"),
            "seed": config.get("seed"),
            "n_splits": config.get("n_splits"),
            "cross_validation": config.get("cross_validation"),
        },
        "training": {key: config[key] for key in TRAINING_KEYS if key in config},
    }


def build_minimal_metrics(run_name: str, config_json: Dict[str, object]) -> Dict[str, object]:
    """Minimal metrics.json so downstream tools can still read config keys."""
    hparams = config_json["model_hparams"]
    run_config: Dict[str, object] = {"run_name": run_name}
    for key in ARCH_KEYS:
        run_config[key] = hparams[key]
    for key in ("protein_model", "ligand_model", "protein_pooled", "ligand_pooled"):
        value = (config_json.get("feature_encoders") or {}).get(key)
        if value is not None:
            run_config[key] = value
    threshold = config_json.get("decision_threshold")
    if threshold is not None:
        run_config["threshold"] = threshold
    run_config.update(config_json.get("training") or {})
    return {
        "run_name": run_name,
        "config": run_config,
        "model_hparams": hparams,
    }


def _fmt_bool(value: object) -> str:
    if value is None:
        return "-"
    return "yes" if bool(value) else "no"


def build_model_card(
    repo_id: str,
    entries: List[Dict[str, object]],
    include_metrics: bool = False,
) -> str:
    lines: List[str] = [
        "---",
        "license: mit",
        "library_name: pytorch",
        "tags:",
        "  - protein-ligand-interaction",
        "  - cross-attention",
        "  - interpretability",
        "---",
        "",
        "# CrossVOI checkpoints",
        "",
        "Trained weights for the CrossVOI OR–VOC response prediction model: a",
        "protein–ligand cross-attention classifier built on pretrained protein and",
        "ligand encoders.",
        "",
        "This repository contains **weights and run metadata only**. The code,",
        "feature-extraction pipeline and interpretability toolkit live in the CrossVOI",
        "code repository. Raw data, feature caches, split CSV files and pretrained",
        "encoder weights are not redistributed here.",
        "",
        "## Repository layout",
        "",
        "```",
        "runs/<run_name>/",
        "  config.json     # normalized metadata: architecture, encoders, threshold, split",
        "  metrics.json    # training metrics and run config (written by train.py)",
        "  fold_1.pt ...   # state_dict checkpoints (one per CV fold)",
        "  folds.json      # CV train/val row indices (included when available)",
        "  oof_preds.csv   # OOF predictions (when published with --include-predictions)",
        "```",
        "",
        "## Available runs",
        "",
        "| Run | Split | Checkpoints | Protein encoder | Ligand encoder | Hidden dim | Threshold |",
        "|---|---|---|---|---|---|---|",
    ]

    for entry in entries:
        config_json = entry["config_json"]
        encoders = config_json.get("feature_encoders") or {}
        protein_enc = encoders.get("protein_model") or "-"
        ligand_enc = encoders.get("ligand_model") or "-"
        threshold = config_json.get("decision_threshold")
        threshold_text = f"{threshold:.3g}" if isinstance(threshold, (int, float)) else "-"
        checkpoints = ", ".join(config_json.get("checkpoints", []))
        split = config_json.get("split") or {}
        split_parts = [str(split.get("strategy") or "-")]
        if split.get("split_dir"):
            split_parts.append(str(split["split_dir"]).rstrip("/").split("/")[-1])
        if split.get("seed") is not None:
            split_parts.append(f"seed={split['seed']}")
        split_text = " / ".join(split_parts)
        lines.append(
            f"| `{entry['run_name']}` | {split_text} | {checkpoints} | {protein_enc} | "
            f"{ligand_enc} | {config_json['arch']['hidden_dim']} | {threshold_text} |"
        )

    metric_rows = [
        entry for entry in entries
        if include_metrics and (entry.get("metrics") or {}).get("final_metrics")
    ]
    if metric_rows:
        lines += [
            "",
            "## Training metrics",
            "",
            "Taken from the run's `metrics.json` (`final_metrics` / `std_metrics`).",
            "",
            "| Run | ROC AUC | PR AUC | Accuracy | Precision | Recall | F1 |",
            "|---|---|---|---|---|---|---|",
        ]
        for entry in metric_rows:
            final = entry["metrics"].get("final_metrics", {})
            std = entry["metrics"].get("std_metrics", {})

            def cell(key: str) -> str:
                if key not in final:
                    return "-"
                if key in std:
                    return f"{final[key]:.4f} ± {std[key]:.4f}"
                return f"{final[key]:.4f}"

            lines.append(
                f"| `{entry['run_name']}` | {cell('roc_auc')} | {cell('pr_auc')} | "
                f"{cell('accuracy')} | {cell('precision')} | {cell('recall')} | {cell('f1')} |"
            )

    if metric_rows:
        lines += [
            "",
            "Metrics are validation/OOF values at the run's own decision threshold;",
            "re-tune the threshold on your own validation split before using the model as a",
            "classifier.",
        ]

    lines += [
        "",
        "## Loading",
        "",
        "Each run directory holds all five CV fold checkpoints. Any tool that",
        "accepts a run directory can read them; single-checkpoint tools default to",
        "`fold_1.pt` and accept `--fold <k>`, while the five-fold tools average or",
        "shard all `fold_*.pt` files.",
        "",
        "### With the CrossVOI tooling",
        "",
        "```bash",
        "# List the published runs",
        f"python tools/hf_checkpoint.py --repo-id {repo_id} --list",
        "",
        "# Download (and cache) one run directory; prints its local path and one fold",
        f"python tools/hf_checkpoint.py --repo-id {repo_id} --run-name <run_name> --fold 1",
        "",
        "# Single-checkpoint extraction accepts hf:// specs directly (fold 1 by default)",
        "python extract_cross_attention.py \\",
        f"  --model hf://{repo_id}/<run_name> --fold 2 \\",
        "  --feature_cache_path <features.npz> \\",
        "  --output <cross_attention.csv>",
        "",
        "# Five-fold ensemble evaluation on an external test set",
        "python tools/eval_independent_test.py \\",
        f"  --run_dir hf://{repo_id}/<run_name> \\",
        "  --features <test_features.npz> --csv <test.csv> --out_dir reports/independent_test",
        "",
        "# Multi-fold / multi-run probes accept a Hub repository as --runs_root",
        "python tools/extract_multi_attention.py \\",
        f"  --runs_root hf://{repo_id} --split random \\",
        "  --feature_cache <features.npz> --out_dir extracted_attention/random",
        "```",
        "",
        "### Directly with PyTorch",
        "",
        "```python",
        "# tools/hf_checkpoint.py must be importable (e.g. PYTHONPATH=project:project/tools)",
        "from hf_checkpoint import fetch_run, fold_checkpoints, select_checkpoint",
        "",
        "run_dir = fetch_run(",
        f'    "{repo_id}",',
        '    run_name="<run_name>",',
        ")",
        "folds = fold_checkpoints(run_dir)   # [fold_1.pt, ..., fold_5.pt]",
        "checkpoint, run_dir = select_checkpoint(run_dir, fold=1)",
        "",
        "# attention_extraction.load_run_config / build_arch_config / load_model",
        "# rebuild the architecture from metrics.json and load the weights.",
        "```",
        "",
        "### CV metadata",
        "",
        "`folds.json` records the train/validation row indices for each fold and is",
        "required by the multi-fold probes. `oof_preds.csv` and `fold_metrics.csv`",
        "are included when the uploader was run with `--include-predictions`, which",
        "enables `tools/cv_report.py` and the paired-AUC tools to run against the",
        "Hub package.",
        "",
        "## Feature requirements",
        "",
        "The checkpoints consume features produced by the CrossVOI feature pipeline, not",
        "raw sequences or SMILES. To run inference you need the matching pretrained",
        "encoders (listed per run above) and the feature cache built with",
        "`data2feature.py`. Encoder weights are downloaded from their upstream Hub",
        "repositories and are not bundled here.",
        "",
        "## Licence",
        "",
        "These weights are released under the MIT licence, matching the CrossVOI code.",
        "The upstream pretrained encoders used to build the input features remain",
        "subject to their own licences.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Staging
# ---------------------------------------------------------------------------
def stage_run(
    run_dir: Path,
    staging_root: Path,
    include_folds_json: bool = True,
    include_predictions: bool = False,
) -> Dict[str, object]:
    """Copy and validate one run directory into the staging tree."""
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    run_name = run_dir.name
    checkpoints = discover_checkpoints(run_dir)
    if not checkpoints:
        raise FileNotFoundError(
            f"No fold_*.pt or best_model.pt in {run_dir}; nothing to publish."
        )

    metrics: Dict[str, object] = {}
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as handle:
            metrics = json.load(handle)
    else:
        _log(f"[warn] {run_dir} has no metrics.json; synthesising metadata from the checkpoint.")

    hparams = infer_model_hparams(run_dir, metrics)

    for checkpoint in checkpoints:
        validate_checkpoint(checkpoint, hparams)

    target_dir = staging_root / "runs" / run_name
    target_dir.mkdir(parents=True, exist_ok=True)
    for checkpoint in checkpoints:
        shutil.copy2(checkpoint, target_dir / checkpoint.name)
    _log(
        f"[stage] {run_name}: {len(checkpoints)} checkpoint(s), "
        f"hidden_dim={hparams['hidden_dim']}, "
        f"protein_dim={hparams['protein_embed_dim']}, ligand_dim={hparams['ligand_embed_dim']}"
    )

    config_json = build_config_json(
        run_name, metrics, hparams, [checkpoint.name for checkpoint in checkpoints]
    )
    (target_dir / "config.json").write_text(
        json.dumps(config_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if metrics_path.exists():
        shutil.copy2(metrics_path, target_dir / "metrics.json")
    else:
        minimal = build_minimal_metrics(run_name, config_json)
        (target_dir / "metrics.json").write_text(
            json.dumps(minimal, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    extra_files: List[str] = []
    folds_path = run_dir / "folds.json"
    if include_folds_json and folds_path.is_file():
        shutil.copy2(folds_path, target_dir / "folds.json")
        extra_files.append("folds.json")
    elif include_folds_json:
        _log(f"[warn] {run_dir} has no folds.json; multi-fold probes will not find split indices.")
    if include_predictions:
        candidates = []
        for fixed in ("oof_preds.csv", "fold_metrics.csv"):
            path = run_dir / fixed
            if path.is_file():
                candidates.append(path)
        candidates.extend(
            path
            for path in sorted(run_dir.glob("fold_*_preds.csv"))
            if path.is_file()
        )
        for path in candidates:
            shutil.copy2(path, target_dir / path.name)
            extra_files.append(path.name)
    if extra_files:
        _log(f"[stage] {run_name}: metadata {', '.join(extra_files)}")

    return {
        "run_name": run_name,
        "run_dir": run_dir,
        "config_json": config_json,
        "metrics": metrics,
        "extra_files": extra_files,
        "has_folds_json": "folds.json" in extra_files,
        "has_predictions": "oof_preds.csv" in extra_files,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Package and upload trained CrossVOI checkpoints to a HuggingFace Hub "
            "model repository."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="Target Hub model repository, e.g. <owner>/<repo>.",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        action="append",
        required=True,
        help="Local run directory produced by train.py (repeatable for several runs).",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the Hub repository as private. Defaults to public.",
    )
    parser.add_argument(
        "--commit-message",
        type=str,
        default="Upload CrossVOI checkpoints",
        help="Commit message for the upload.",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Hub token. Defaults to $HF_TOKEN or the cached login (hf auth login).",
    )
    parser.add_argument(
        "--model-card",
        type=str,
        default=None,
        help="Use this Markdown file as the repository README.md instead of the generated card.",
    )
    parser.add_argument(
        "--no-model-card",
        action="store_true",
        help="Do not write/upload a README.md (keeps an existing card untouched).",
    )
    parser.add_argument(
        "--include-metrics",
        action="store_true",
        help="Include the run's final/std metrics table in the generated model card.",
    )
    parser.add_argument(
        "--include-predictions",
        action="store_true",
        help=(
            "Also upload oof_preds.csv, fold_metrics.csv and fold_<k>_preds.csv "
            "when present (needed by cv_report and paired-AUC tools)."
        ),
    )
    parser.add_argument(
        "--no-folds-json",
        action="store_true",
        help="Do not upload folds.json (CV train/val row indices) even when present.",
    )
    parser.add_argument(
        "--staging-dir",
        type=str,
        default=None,
        help="Directory used to assemble the upload tree. Defaults to a temporary directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and stage only; never contact the Hub.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    run_dirs = [Path(path).expanduser().resolve() for path in args.run_dir]
    if len(set(run_dirs)) != len(run_dirs):
        parser.error("Duplicate --run-dir entries were given.")

    if args.staging_dir:
        staging_root = Path(args.staging_dir).expanduser().resolve()
        if staging_root.exists() and any(staging_root.iterdir()):
            _log(f"[warn] Reusing non-empty staging directory: {staging_root}")
        staging_root.mkdir(parents=True, exist_ok=True)
    else:
        staging_root = Path(tempfile.mkdtemp(prefix="crossvoi_publish_"))

    entries: List[Dict[str, object]] = []
    for run_dir in run_dirs:
        entries.append(
            stage_run(
                run_dir,
                staging_root,
                include_folds_json=not args.no_folds_json,
                include_predictions=args.include_predictions,
            )
        )

    run_names = [entry["run_name"] for entry in entries]
    if len(set(run_names)) != len(run_names):
        parser.error(f"Duplicate run names derived from --run-dir: {run_names}")

    if not args.no_model_card:
        card_path = staging_root / "README.md"
        if args.model_card:
            shutil.copy2(Path(args.model_card).expanduser().resolve(), card_path)
            _log(f"[stage] model card copied from {args.model_card}")
        else:
            card_path.write_text(
                build_model_card(args.repo_id, entries, include_metrics=args.include_metrics),
                encoding="utf-8",
            )
            _log("[stage] generated README.md model card")

    _log(f"Staging tree: {staging_root}")
    for path in sorted(staging_root.rglob("*")):
        if path.is_file():
            _log(f"  {path.relative_to(staging_root)}")

    if args.dry_run:
        _log("Dry run: nothing was uploaded.")
        return 0

    from huggingface_hub import HfApi

    api = HfApi(token=args.token)
    repo_url = api.create_repo(
        repo_id=args.repo_id,
        repo_type="model",
        private=args.private,
        exist_ok=True,
    )
    _log(f"Repository ready: {repo_url}")
    commit = api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=str(staging_root),
        commit_message=args.commit_message,
        token=args.token,
    )
    commit_url = getattr(commit, "commit_url", None)
    _log(f"Upload complete: {commit_url or f'https://huggingface.co/{args.repo_id}'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
