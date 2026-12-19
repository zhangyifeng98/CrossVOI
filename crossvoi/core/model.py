# -*- coding: utf-8 -*-
"""Checkpoint / config resolution, model loading and run discovery.

Checkpoints written by ``train.py`` are plain ``state_dict`` objects
(``runs/<run_name>/fold_<k>.pt`` or ``best_model.pt``). Architecture
hyperparameters live in ``runs/<run_name>/metrics.json`` under ``config`` or
``model_hparams``.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# Single bridge to the root-level ``models.py``; the rest of ``crossvoi``
# imports the model class and helpers from this module.
from models import ProteinLigandInteractionModel

# Hyperparameters that define the model architecture. They are read from the
# run's metrics.json when available and can be overridden from the CLI.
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

ARCH_DEFAULTS = {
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


def log(message: str):
    """Print with an explicit flush so progress survives redirected stdout."""
    print(message, flush=True)


# ---------------------------------------------------------------------------
# Checkpoint / config resolution
# ---------------------------------------------------------------------------
def _resolve_hf_checkpoint(model_arg: str, run_dir: Optional[str],
                           fold: Optional[int]) -> Tuple[Path, Optional[Path]]:
    """Fetch an ``hf://`` checkpoint through ``tools/hf_checkpoint.py``."""
    from crossvoi.core import hf_checkpoint  # lazy: only for HuggingFace runs

    return hf_checkpoint.resolve_checkpoint(
        model_arg,
        run_dir=(run_dir if not hf_checkpoint.is_hf_spec(run_dir or "") else None),
        fold=fold,
    )


def resolve_checkpoint(model_arg: Optional[str], run_dir: Optional[str] = None,
                       fold: Optional[int] = None) -> Tuple[Path, Optional[Path]]:
    """Resolve the checkpoint path and the associated run directory.

    ``model_arg`` may be a local checkpoint file, a local run directory, or a
    HuggingFace spec ``hf://<owner>/<repo>[/<run_name>]``. In the latter case the
    run directory is downloaded into the local HF cache first.

    Returns ``(checkpoint_path, run_dir_or_None)``.
    """
    for value in (model_arg, run_dir):
        if value and str(value).startswith("hf://"):
            return _resolve_hf_checkpoint(str(value), run_dir, fold)

    candidate = model_arg or run_dir
    if not candidate:
        raise ValueError("Please provide --model (a .pt file or a run directory) or --run_dir.")

    path = Path(candidate)
    if not path.exists():
        raise FileNotFoundError(f"Model path not found: {path}")

    if path.is_file():
        return path, path.parent

    # Directory: pick a fold checkpoint.
    if fold is not None:
        fold_path = path / f"fold_{fold}.pt"
        if not fold_path.exists():
            raise FileNotFoundError(f"Requested fold checkpoint not found: {fold_path}")
        return fold_path, path

    fold_files = sorted(path.glob("fold_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    if fold_files:
        return fold_files[0], path

    best_model = path / "best_model.pt"
    if best_model.exists():
        return best_model, path

    raise FileNotFoundError(f"No fold_*.pt or best_model.pt found in {path}")


def load_json(path) -> Dict[str, object]:
    """Read a JSON file into a dict."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_run_metrics(run_dir) -> Dict[str, object]:
    """Load ``metrics.json`` next to a checkpoint, or ``{}`` if absent."""
    if run_dir is None:
        return {}
    metrics_path = Path(run_dir) / "metrics.json"
    if not metrics_path.exists():
        log(f"[warn] metrics.json not found in {run_dir}; falling back to default architecture.")
        return {}
    return load_json(metrics_path)


def load_run_config(run_dir) -> Dict[str, object]:
    """Load the training config stored next to the checkpoint, if present."""
    if run_dir is None:
        return {}
    metrics_path = Path(run_dir) / "metrics.json"
    if not metrics_path.exists():
        log(f"[warn] metrics.json not found in {run_dir}; falling back to default architecture.")
        return {}
    payload = load_json(metrics_path)
    return payload.get("config", {}) or {}


def build_arch_config(run_config: Dict[str, object],
                      arch_override: Optional[str] = None) -> Dict[str, object]:
    """Merge defaults <- run config <- CLI override into a final architecture dict."""
    arch = dict(ARCH_DEFAULTS)
    for key in ARCH_KEYS:
        if key in run_config and run_config[key] is not None:
            arch[key] = run_config[key]
    if arch_override:
        try:
            override = json.loads(arch_override)
        except json.JSONDecodeError as exc:
            raise ValueError(f"--arch is not valid JSON: {exc}") from exc
        if not isinstance(override, dict):
            raise ValueError("--arch must be a JSON object.")
        arch.update(override)
    arch["fc_hidden_dims"] = [int(x) for x in arch["fc_hidden_dims"]]
    return arch


def resolve_device(gpu: Optional[int] = None, device_arg: Optional[str] = None,
                   run_config: Optional[Dict[str, object]] = None) -> torch.device:
    """Pick the torch device from ``--device`` / ``--gpu`` / availability."""
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is not available.")
        return torch.device(f"cuda:{0 if gpu is None else gpu}")
    if not torch.cuda.is_available():
        return torch.device("cpu")
    if gpu is None:
        gpu = (run_config or {}).get("gpu", 0)
    gpu = 0 if gpu is None else int(gpu)
    if gpu >= torch.cuda.device_count():
        log(f"[warn] GPU {gpu} not available ({torch.cuda.device_count()} visible); falling back to cuda:0.")
        gpu = 0
    return torch.device(f"cuda:{gpu}")


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def build_model(arch: Dict[str, object], protein_dim: int, ligand_dim: int):
    """Instantiate the reference model from an architecture dict."""
    return ProteinLigandInteractionModel(
        protein_embed_dim=protein_dim,
        ligand_embed_dim=ligand_dim,
        hidden_dim=int(arch["hidden_dim"]),
        protein_self_attn_layers=int(arch["protein_self_attn_layers"]),
        ligand_self_attn_layers=int(arch["ligand_self_attn_layers"]),
        cross_attn_layers=int(arch["cross_attn_layers"]),
        num_heads=int(arch["num_heads"]),
        fc_hidden_dims=arch["fc_hidden_dims"],
        dropout_rate=float(arch["dropout_rate"]),
        max_protein_len=int(arch["max_protein_len"]),
        max_ligand_len=int(arch["max_ligand_len"]),
    )


def load_model(checkpoint_path: Path, arch: Dict[str, object],
               protein_dim: int, ligand_dim: int, device: torch.device):
    """Instantiate the model and load the checkpoint weights."""
    model = build_model(arch, protein_dim, ligand_dim)

    state = torch.load(checkpoint_path, map_location="cpu")
    # Support both a raw state_dict and a wrapped checkpoint.
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    if isinstance(state, dict) and "model_state_dict" in state and isinstance(state["model_state_dict"], dict):
        state = state["model_state_dict"]

    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(
            f"Checkpoint {checkpoint_path} is missing {len(missing)} parameters, e.g. {missing[:5]}. "
            "The architecture does not match the checkpoint; pass --arch to override."
        )
    if unexpected:
        log(f"[warn] Ignoring {len(unexpected)} unexpected keys in checkpoint, e.g. {unexpected[:5]}")

    model.to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Run / shard discovery
# ---------------------------------------------------------------------------
def discover_runs(runs_root: str, split: str,
                  pattern: Optional[str] = None) -> List[Tuple[int, Path]]:
    """Find the CV run directories, sorted by seed.

    ``runs_root`` may be a local directory or a HuggingFace spec
    ``hf://<owner>/<repo>``; the latter is downloaded into the local HF cache
    and its ``runs/`` folder is used as the search root.
    """
    if isinstance(runs_root, (str, Path)) and str(runs_root).startswith("hf://"):
        from crossvoi.core import hf_checkpoint
        runs_root = str(hf_checkpoint.resolve_runs_root(str(runs_root)))
    glob = pattern or f"{split}_cv_seed*"
    runs: List[Tuple[int, Path]] = []
    for directory in sorted(Path(runs_root).glob(glob)):
        if not directory.is_dir():
            continue
        match = re.search(r"seed(\d+)", directory.name)
        if match is None:
            log(f"[warn] skipping {directory.name}: no 'seedN' in the name")
            continue
        if not (directory / "folds.json").exists():
            log(f"[warn] skipping {directory.name}: no folds.json")
            continue
        runs.append((int(match.group(1)), directory))
    runs.sort(key=lambda item: item[0])
    return runs


def build_shards(runs: Sequence[Tuple[int, Path]]) -> Dict[str, Dict[str, object]]:
    """One shard per (seed, fold), carrying the validation row indices."""
    shards: Dict[str, Dict[str, object]] = {}
    for seed, run_dir in runs:
        folds = load_json(run_dir / "folds.json")
        fold_names = sorted(folds.keys(), key=lambda name: int(name.split("_")[-1]))
        for name in fold_names:
            fold = int(name.split("_")[-1])
            shard = f"seed{seed}_fold{fold}"
            shards[shard] = {
                "seed": seed,
                "fold": fold,
                "run_dir": run_dir,
                "val_rows": np.asarray(folds[name]["val"], dtype=np.int64),
            }
    return shards


def resolve_run_dir(runs_root: str, split: str, seed: int,
                    pattern: Optional[str] = None) -> Path:
    """Return the run directory for ``seed``; if several exist, the latest (last sorted)."""
    runs = discover_runs(runs_root, split, pattern)
    hit = [d for s, d in runs if s == seed]
    if not hit:
        raise FileNotFoundError(
            f"{runs_root} 下找不到 {split} 的 seed {seed}（pattern={pattern or split + '_cv_seed*'}）")
    return hit[-1]


def shards_for(runs_root: str, split: str, pattern: Optional[str] = None,
               seeds: Optional[Sequence[int]] = None) -> List[Dict[str, object]]:
    """Return ``[{'shard','seed','fold','run_dir','val_rows'}, ...]`` sorted by (seed, fold)."""
    runs = discover_runs(runs_root, split, pattern)
    if seeds is not None:
        keep = {int(s) for s in seeds}
        runs = [(s, d) for s, d in runs if s in keep]
    if not runs:
        raise FileNotFoundError(f"{runs_root} 下没有匹配的运行目录")
    table = build_shards(runs)
    out = []
    for name in sorted(table, key=lambda k: (int(k.split("_")[0][4:]),
                                             int(k.split("_")[1][4:]))):
        body = table[name]
        out.append({"shard": name, **body})
    return out


def load_shard_model(shard: Dict[str, object], cache: Dict[str, object],
                     device: torch.device):
    """Load the checkpoint associated with a shard, return ``(model, hidden_dim)``."""
    run_dir: Path = shard["run_dir"]  # type: ignore[assignment]
    fold = int(shard["fold"])  # type: ignore[arg-type]
    run_config = load_run_config(run_dir)
    arch = build_arch_config(run_config, None)
    checkpoint = run_dir / f"fold_{fold}.pt"
    if not checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    protein_dim = int(cache["protein"].shape[2])
    ligand_dim = int(cache["ligand"].shape[2])
    model = load_model(checkpoint, arch, protein_dim, ligand_dim, device)
    return model, int(arch["hidden_dim"])
