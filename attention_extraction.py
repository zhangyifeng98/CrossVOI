# -*- coding: utf-8 -*-
"""Shared utilities for extracting attention scores from trained checkpoints.

This module is the single source of truth for the attention-extraction pipeline
used by ``extract_self_attention.py`` and ``extract_cross_attention.py``.

Design notes
------------
* Checkpoints written by ``train.py`` are plain ``state_dict`` objects
  (``runs/<run_name>/fold_<k>.pt`` or ``runs/<run_name>/best_model.pt``).
  The model hyperparameters are stored in ``runs/<run_name>/metrics.json``
  under the ``config`` key, so the architecture can be rebuilt automatically.
* Features are read from the same cache used for training
  (``data/Origin_data_features.npz``), which stores one feature matrix per
  *unique* protein / ligand plus per-sample index maps. This avoids
  re-encoding sequences and keeps memory usage low.
* Attention is aggregated into a single 1-D vector whose length equals the
  number of residues (protein) or atoms/tokens (ligand) of the input:

      (num_heads, seq_len, seq_len)  --mean over heads-->  (seq_len, seq_len)
                                     --max/mean over keys--> (seq_len,)

  The result is then truncated to the true (unpadded) sequence length.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from models import ProteinLigandInteractionModel


# ---------------------------------------------------------------------------
# Attention kinds
# ---------------------------------------------------------------------------
# Each kind maps to (model.attention_weights key, query side, key side).
#   query side -> length of the output vector
#   key side   -> length that is attended over
ATTENTION_KINDS = {
    "protein_self": ("protein_self", "protein", "protein"),
    "ligand_self": ("ligand_self", "ligand", "ligand"),
    "protein_cross": ("protein_cross", "protein", "ligand"),
    "ligand_cross": ("ligand_cross", "ligand", "protein"),
}

TARGET_ALIASES = {
    "protein": "protein",
    "protein_self": "protein",
    "protein_cross": "protein",
    "ligand": "ligand",
    "ligand_self": "ligand",
    "ligand_cross": "ligand",
    "small_molecule": "ligand",
    "smiles": "ligand",
}

ATTENTION_TYPE_ALIASES = {
    "self": "self",
    "cross": "cross",
    "protein_self": "self",
    "ligand_self": "self",
    "protein_cross": "cross",
    "ligand_cross": "cross",
}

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
# CLI helpers
# ---------------------------------------------------------------------------
def add_common_arguments(parser: argparse.ArgumentParser, default_attention_type: str):
    """Register the arguments shared by both extraction scripts."""
    parser.add_argument(
        "--target",
        type=str,
        default="protein",
        choices=sorted(TARGET_ALIASES.keys()),
        help="Which side to extract attention for: protein (default) or ligand (small molecule).",
    )
    parser.add_argument(
        "--attention_type",
        type=str,
        default=default_attention_type,
        choices=sorted(ATTENTION_TYPE_ALIASES.keys()),
        help="Attention kind: 'self' or 'cross'.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Checkpoint to load. A .pt file, a local run directory, or a HuggingFace "
            "spec 'hf://<owner>/<repo>[/<run_name>]' (downloaded and cached under "
            "models/hf/). For a run directory the first fold_*.pt (sorted) is used."
        ),
    )
    parser.add_argument(
        "--run_dir",
        type=str,
        default=None,
        help=(
            "Run directory (e.g. runs/random_cv_seed1_20261016_203920). Alias of "
            "--model for directories; for an 'hf://' --model it may hold the run name."
        ),
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Fold number to load when --model points to a run directory. Defaults to the first available fold.",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="data/Origin_data.csv",
        help="Raw dataset CSV (used to enumerate unique sequences).",
    )
    parser.add_argument(
        "--feature_cache_path",
        type=str,
        default="data/Origin_data_features.npz",
        help="Feature cache produced by data2feature.py / train.py.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output CSV path. Defaults to extracted_attention_scores/<target>_<attention_type>_attention_scores.csv",
    )
    parser.add_argument(
        "--aggregation",
        type=str,
        default="max",
        choices=["max", "mean"],
        help="How to reduce the key dimension of the attention matrix into one score per position.",
    )
    parser.add_argument(
        "--head_reduction",
        type=str,
        default="mean",
        choices=["mean", "max"],
        help="How to reduce the attention heads.",
    )
    parser.add_argument(
        "--layer_reduction",
        type=str,
        default="mean",
        choices=["mean", "last"],
        help="How to reduce the attention layers.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N unique sequences (useful for quick tests).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for the forward pass.",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=None,
        help="GPU index. Defaults to the value stored in the run config, or CPU if unavailable.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cpu", "cuda"],
        help="Force a device. Overrides --gpu.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default=None,
        help=(
            "Optional JSON string overriding architecture hyperparameters, "
            'e.g. \'{"hidden_dim": 256, "num_heads": 4}\'.'
        ),
    )


# ---------------------------------------------------------------------------
# Checkpoint / config resolution
# ---------------------------------------------------------------------------
def _resolve_hf_checkpoint(model_arg: str, run_dir: Optional[str], fold: Optional[int]) -> Tuple[Path, Optional[Path]]:
    """Fetch an ``hf://`` checkpoint through ``tools/hf_checkpoint.py``."""
    tools_dir = str(Path(__file__).resolve().parent / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import hf_checkpoint  # lazy: only needed for HuggingFace-backed runs

    return hf_checkpoint.resolve_checkpoint(
        model_arg,
        run_dir=(run_dir if not hf_checkpoint.is_hf_spec(run_dir or "") else None),
        fold=fold,
    )


def resolve_checkpoint(model_arg: Optional[str], run_dir: Optional[str], fold: Optional[int]) -> Tuple[Path, Optional[Path]]:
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


def load_run_config(run_dir: Optional[Path]) -> Dict[str, object]:
    """Load the training config stored next to the checkpoint, if present."""
    if run_dir is None:
        return {}
    metrics_path = Path(run_dir) / "metrics.json"
    if not metrics_path.exists():
        log(f"[warn] metrics.json not found in {run_dir}; falling back to default architecture.")
        return {}
    with open(metrics_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload.get("config", {}) or {}


def build_arch_config(run_config: Dict[str, object], arch_override: Optional[str] = None) -> Dict[str, object]:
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


def load_model(checkpoint_path: Path, arch: Dict[str, object], protein_dim: int, ligand_dim: int, device: torch.device):
    """Instantiate the model and load the checkpoint weights."""
    model = ProteinLigandInteractionModel(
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


def resolve_device(gpu: Optional[int], device_arg: Optional[str], run_config: Dict[str, object]) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is not available.")
        return torch.device(f"cuda:{0 if gpu is None else gpu}")
    if not torch.cuda.is_available():
        return torch.device("cpu")
    if gpu is None:
        gpu = run_config.get("gpu", 0)
    gpu = 0 if gpu is None else int(gpu)
    if gpu >= torch.cuda.device_count():
        log(f"[warn] GPU {gpu} not available ({torch.cuda.device_count()} visible); falling back to cuda:0.")
        gpu = 0
    return torch.device(f"cuda:{gpu}")


# ---------------------------------------------------------------------------
# Feature cache
# ---------------------------------------------------------------------------
def load_feature_cache(feature_cache_path: str) -> Dict[str, object]:
    """Load the unique-feature cache written by data2feature.py / train.py."""
    if not os.path.exists(feature_cache_path):
        raise FileNotFoundError(f"Feature cache not found: {feature_cache_path}")
    payload = np.load(feature_cache_path, allow_pickle=True)
    required = ("protein_features", "ligand_features", "protein_mask", "ligand_mask", "protein_indices", "ligand_indices")
    missing = [k for k in required if k not in payload]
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
    }


def _unique_in_order(values: Sequence[str]) -> List[str]:
    """Return unique values preserving first-appearance order."""
    seen = set()
    ordered = []
    for value in values:
        if value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def collect_unique_sequences(cache: Dict[str, object], dataset_path: Optional[str] = None) -> Dict[str, List[str]]:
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

    # Map each unique feature row to the first sample that uses it.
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


def build_display_labels(names: List[str], sequences: List[str], max_name_len: int = 40) -> List[str]:
    """Build short, unique labels for the output CSV.

    The OR name is used as the label. A few OR names map to more than one
    distinct sequence (11 of them in Origin_data), so a short sequence hash is
    appended for those to keep every row distinguishable.

    Some rows in Origin_data carry mutation annotations in the OR column
    (e.g. ``OR4A5@T8S_Y33H_...``), which can be hundreds of characters long.
    Those are truncated to ``max_name_len`` characters and always get a hash
    suffix so they stay unique.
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


# ---------------------------------------------------------------------------
# Attention aggregation
# ---------------------------------------------------------------------------
def reduce_attention(
    layer_weights: List[torch.Tensor],
    head_reduction: str = "mean",
    layer_reduction: str = "mean",
    aggregation: str = "max",
) -> np.ndarray:
    """Reduce a list of per-layer attention tensors into a 1-D score vector.

    ``layer_weights`` holds one tensor per attention layer for a single sample.
    ``nn.MultiheadAttention`` returns weights of shape ``(query_len, key_len)``
    when ``average_attn_weights=True`` (the default), i.e. already averaged over
    heads. A ``(num_heads, query_len, key_len)`` shape is also accepted in case
    the model is later changed to return per-head weights.
    """
    if not layer_weights:
        return np.array([], dtype=np.float32)

    matrices = []
    for weight in layer_weights:
        w = weight.detach().float().cpu()
        if w.dim() == 3:
            # (num_heads, q, k) -> reduce heads
            w = w.max(dim=0).values if head_reduction == "max" else w.mean(dim=0)
        elif w.dim() != 2:
            raise ValueError(f"Unexpected attention weight shape: {tuple(w.shape)}")
        matrices.append(w)

    stacked = torch.stack(matrices, dim=0)  # (layers, q, k)
    if layer_reduction == "last":
        matrix = stacked[-1]
    else:
        matrix = stacked.mean(dim=0)

    matrix = matrix.numpy()

    if aggregation == "mean":
        scores = matrix.mean(axis=1)
    else:
        scores = matrix.max(axis=1)

    return np.asarray(scores, dtype=np.float32)


def true_length(mask_row: np.ndarray) -> int:
    """Number of valid (non-padded) positions in a mask row."""
    mask_row = np.asarray(mask_row, dtype=bool).reshape(-1)
    valid = np.flatnonzero(mask_row)
    if valid.size == 0:
        return 0
    return int(valid[-1] + 1)


# ---------------------------------------------------------------------------
# Extraction driver
# ---------------------------------------------------------------------------
def extract_attention(
    model,
    cache: Dict[str, object],
    target: str,
    attention_type: str,
    device: torch.device,
    batch_size: int = 16,
    aggregation: str = "max",
    head_reduction: str = "mean",
    layer_reduction: str = "mean",
    limit: Optional[int] = None,
) -> Tuple[List[str], List[np.ndarray], List[int], List[str]]:
    """Run the model over every unique protein/ligand and collect attention scores.

    Returns ``(labels, score_vectors, true_lengths, sequences)`` where ``labels``
    are the short display names (OR name for proteins, SMILES for ligands) and
    ``sequences`` are the full protein sequences / SMILES strings.
    """
    target = TARGET_ALIASES[target]
    attention_type = ATTENTION_TYPE_ALIASES[attention_type]

    if target == "protein":
        kind = "protein_self" if attention_type == "self" else "protein_cross"
    else:
        kind = "ligand_self" if attention_type == "self" else "ligand_cross"

    weight_key, query_side, key_side = ATTENTION_KINDS[kind]

    unique_entries = collect_unique_sequences(cache)
    if query_side == "protein":
        query_features = cache["protein"]
        query_mask = cache["protein_mask"]
        sequences = unique_entries["protein"]
        labels = build_display_labels(unique_entries["protein_names"], sequences)
    else:
        query_features = cache["ligand"]
        query_mask = cache["ligand_mask"]
        sequences = unique_entries["ligand"]
        labels = list(unique_entries["ligand_names"])

    total = query_features.shape[0]
    if limit is not None and limit > 0:
        total = min(total, int(limit))

    log(f"Attention kind: {kind} (query={query_side}, key={key_side})")
    log(f"Unique {query_side} entries to process: {total}")

    collected_names: List[str] = []
    collected_scores: List[np.ndarray] = []
    collected_lengths: List[int] = []

    # The model forward always requires both a protein and a ligand tensor.
    # For self-attention the "other" side is irrelevant to the recorded weights,
    # so a single placeholder entry is reused for the whole run. For cross
    # attention the other side is the real key sequence.
    if attention_type == "self":
        if query_side == "protein":
            key_features = cache["ligand"][:1]
            key_mask = cache["ligand_mask"][:1]
        else:
            key_features = cache["protein"][:1]
            key_mask = cache["protein_mask"][:1]
        num_keys = 1
    else:
        if key_side == "protein":
            key_features = cache["protein"]
            key_mask = cache["protein_mask"]
        else:
            key_features = cache["ligand"]
            key_mask = cache["ligand_mask"]
        num_keys = key_features.shape[0]

    with torch.no_grad():
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch_indices = list(range(start, end))
            key_indices = [i % num_keys for i in batch_indices]

            query_batch = torch.from_numpy(query_features[batch_indices]).to(device)
            key_batch = torch.from_numpy(key_features[key_indices]).to(device)
            query_mask_batch = torch.from_numpy(query_mask[batch_indices]).to(device)
            key_mask_batch = torch.from_numpy(key_mask[key_indices]).to(device)

            # The model always expects (protein, ligand) in that order, so assign
            # the query/key batches to the correct side.
            if query_side == "protein":
                protein_batch, ligand_batch = query_batch, key_batch
                protein_mask_batch, ligand_mask_batch = query_mask_batch, key_mask_batch
            else:
                protein_batch, ligand_batch = key_batch, query_batch
                protein_mask_batch, ligand_mask_batch = key_mask_batch, query_mask_batch

            model(
                protein_batch,
                ligand_batch,
                protein_mask_batch,
                ligand_mask_batch,
                save_attention=True,
            )

            layer_weights = model.attention_weights.get(weight_key, [])
            if not layer_weights:
                raise RuntimeError(f"Model did not record attention weights for '{weight_key}'.")

            for offset, query_idx in enumerate(batch_indices):
                per_layer = [layer[offset] for layer in layer_weights]
                scores = reduce_attention(
                    per_layer,
                    head_reduction=head_reduction,
                    layer_reduction=layer_reduction,
                    aggregation=aggregation,
                )
                length = true_length(query_mask[query_idx])
                if length > 0:
                    scores = scores[:length]
                else:
                    scores = np.array([], dtype=np.float32)
                collected_names.append(labels[query_idx])
                collected_scores.append(scores)
                collected_lengths.append(length)

            log(f"  processed {end}/{total}")

    return collected_names, collected_scores, collected_lengths, sequences


def save_scores_csv(
    output_path: str,
    names: List[str],
    scores: List[np.ndarray],
    lengths: List[int],
    target: str,
    attention_type: str,
    metadata: Optional[Dict[str, object]] = None,
    sequences: Optional[List[str]] = None,
):
    """Write the attention scores to a CSV file.

    Layout: one row per unique sequence, columns ``name``, ``length``,
    ``sequence`` and ``position_1..position_N`` (N = longest sequence).
    Padding positions are 0. ``name`` is the short OR name (proteins) or the
    SMILES string (ligands); ``sequence`` keeps the full protein sequence so the
    rows remain traceable.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    max_length = max((len(s) for s in scores), default=0)
    if sequences is None:
        sequences = [""] * len(names)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        import csv

        writer = csv.writer(f)
        header = ["name", "length", "sequence"] + [f"position_{i + 1}" for i in range(max_length)]
        writer.writerow(header)
        for name, score, length, sequence in zip(names, scores, lengths, sequences):
            score = np.asarray(score, dtype=np.float32)
            if score.size < max_length:
                score = np.pad(score, (0, max_length - score.size), "constant", constant_values=0.0)
            writer.writerow([name, int(length), sequence] + score.tolist())

    log(f"Saved {len(names)} rows to {output_path}")

    if metadata:
        meta_path = output_path.with_suffix(".meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        log(f"Saved metadata to {meta_path}")


def default_output_path(target: str, attention_type: str) -> str:
    target = TARGET_ALIASES[target]
    attention_type = ATTENTION_TYPE_ALIASES[attention_type]
    return f"extracted_attention_scores/{target}_{attention_type}_attention_scores.csv"


def run_extraction(args, default_attention_type: str):
    """Full pipeline shared by both entry-point scripts."""
    target = TARGET_ALIASES[args.target]
    attention_type = ATTENTION_TYPE_ALIASES[args.attention_type or default_attention_type]

    checkpoint_path, run_dir = resolve_checkpoint(args.model, args.run_dir, args.fold)
    log(f"Checkpoint: {checkpoint_path}")

    run_config = load_run_config(run_dir)
    arch = build_arch_config(run_config, args.arch)
    device = resolve_device(args.gpu, args.device, run_config)
    log(f"Device: {device}")

    cache = load_feature_cache(args.feature_cache_path)
    protein_dim = int(cache["protein"].shape[-1])
    ligand_dim = int(cache["ligand"].shape[-1])
    log(f"Feature dims: protein={protein_dim}, ligand={ligand_dim}")

    model = load_model(checkpoint_path, arch, protein_dim, ligand_dim, device)

    names, scores, lengths, sequences = extract_attention(
        model,
        cache,
        target=target,
        attention_type=attention_type,
        device=device,
        batch_size=args.batch_size,
        aggregation=args.aggregation,
        head_reduction=args.head_reduction,
        layer_reduction=args.layer_reduction,
        limit=args.limit,
    )

    output_path = args.output or default_output_path(target, attention_type)
    metadata = {
        "checkpoint": str(checkpoint_path),
        "run_dir": str(run_dir) if run_dir else None,
        "target": target,
        "attention_type": attention_type,
        "aggregation": args.aggregation,
        "head_reduction": args.head_reduction,
        "layer_reduction": args.layer_reduction,
        "feature_cache_path": args.feature_cache_path,
        "num_entries": len(names),
        "arch": arch,
    }
    save_scores_csv(
        output_path,
        names,
        scores,
        lengths,
        target,
        attention_type,
        metadata,
        sequences=sequences,
    )

    non_empty = sum(1 for s in scores if len(s) > 0)
    log(f"Done. {non_empty}/{len(scores)} entries have non-empty attention scores.")
    return output_path
