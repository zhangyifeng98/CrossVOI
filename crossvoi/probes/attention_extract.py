# -*- coding: utf-8 -*-
"""Extract per-residue attention for every unique protein using all 25 sequence-CV models.

Migrated from ``tools/extract_multi_attention.py``. The algorithm, printed
diagnostics and output layout are unchanged; the logic lives here so downstream
tools (``protein_cross_probe``, ``linear_probe``, ``attention_counterfactual``)
can import it as a library.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from attention_extraction import (  # noqa: E402
    build_arch_config,
    build_display_labels,
    collect_unique_sequences,
    load_feature_cache,
    load_model,
    load_run_config,
    log,
    true_length,
)
from models import ProteinLigandInteractionModel  # noqa: E402
from crossvoi.core.data import usable_ligands  # noqa: E402,F401
from crossvoi.core.progress import ProgressBar, fmt_duration  # noqa: E402,F401
from crossvoi.core.schema import build_manifest, write_manifest  # noqa: E402

DEFAULT_RUNS_ROOT = "runs"
DEFAULT_FEATURE_CACHE = "data/Origin_data_features.npz"
DEFAULT_DATASET = "data/Origin_data.csv"
DEFAULT_OUT_DIR = "extracted_attention"

SELF_KINDS = ("protein_self",)
CROSS_KINDS = ("ligand_cross",)
ALL_KINDS = SELF_KINDS + CROSS_KINDS

VOC_SELECTIONS = ("positive", "all", "negative")

SUM_PRESERVING_HEADS = ("mean", "all")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract per-residue attention for all unique proteins using the 25 "
            "sequence-CV checkpoints (5 seeds x 5 folds), cross-validation style."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--attention_kind",
        type=str,
        default="ligand_cross",
        choices=list(ALL_KINDS),
        help=(
            "ligand_cross = ligand attends to protein (residue importance, the "
            "statistically meaningful direction). protein_self = protein "
            "self-attention."
        ),
    )

    parser.add_argument("--runs_root", type=str, default=DEFAULT_RUNS_ROOT)
    parser.add_argument(
        "--split",
        type=str,
        default="sequence",
        help="Split name; runs are discovered as <runs_root>/<split>_cv_seed*_*.",
    )
    parser.add_argument(
        "--run_pattern",
        type=str,
        default=None,
        help="Override the run glob (default '<split>_cv_seed*').",
    )
    parser.add_argument("--feature_cache", type=str, default=DEFAULT_FEATURE_CACHE)
    parser.add_argument("--dataset_path", type=str, default=DEFAULT_DATASET,
                        help="Fallback CSV if the feature cache lacks raw strings.")
    parser.add_argument("--arch", type=str, default=None,
                        help="JSON string overriding architecture hyper-parameters.")

    parser.add_argument(
        "--layer_reduction",
        type=str,
        default="last",
        choices=["last", "mean", "first", "all"],
        help="How to combine the 2 cross-attention layers.",
    )
    parser.add_argument(
        "--head_reduction",
        type=str,
        default="mean",
        choices=["mean", "max", "all"],
        help=(
            "mean = the default of nn.MultiheadAttention (free, no extra memory). "
            "max/all request per-head weights via average_attn_weights=False."
        ),
    )
    parser.add_argument(
        "--token_aggregation",
        type=str,
        default="mean",
        choices=["mean", "sum"],
        help=(
            "How ligand tokens are combined for ligand_cross. 'mean' keeps the "
            "output a normalised profile (sum == 1). 'sum' scales with T_v and is "
            "for debugging only."
        ),
    )
    parser.add_argument(
        "--self_aggregation",
        type=str,
        default="max",
        choices=["max", "sum", "mean"],
        help=(
            "Key-axis reduction for protein_self. 'max' matches the existing "
            "extracted_attention_scores CSV. 'mean' is degenerate (constant "
            "1/len) and only kept for inspection."
        ),
    )

    parser.add_argument(
        "--voc_selection",
        type=str,
        default="positive",
        choices=list(VOC_SELECTIONS),
        help=(
            "positive = only ligands with Responsive==1 (main definition). "
            "negative = only Responsive==0 (for contrast analyses). "
            "all = every ligand paired with the protein. Ignored for protein_self."
        ),
    )
    parser.add_argument("--min_voc", type=int, default=1,
                        help="Proteins with fewer usable ligands are skipped.")

    parser.add_argument("--shards", type=int, default=25,
                        help="Unused for scheduling (one shard per seed x fold); kept for symmetry.")
    parser.add_argument("--only_shard", type=str, default=None,
                        help="Run a single shard, e.g. seed2_fold3.")
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip shards whose output npz already exists (resume).")
    parser.add_argument("--list_shards", action="store_true",
                        help="Print the shard table and exit.")
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)

    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--gpu", type=int, default=0, help="GPU index (within visible devices).")
    parser.add_argument("--gpu_fraction", type=float, default=0.3,
                        help="Cap this process at a fraction of the GPU memory (0 disables).")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--progress_interval", type=int, default=10)
    parser.add_argument("--max_minutes", type=float, default=0.0,
                        help="Soft time budget per shard; >0 writes a .PARTIAL.npz and exits.")
    parser.add_argument("--mmap_cache", action="store_true",
                        help="Use a .npy mirror of the feature cache for low RAM usage.")
    parser.add_argument("--build_mmap_cache", action="store_true",
                        help="Create the .npy mirror then exit.")

    parser.add_argument("--limit", type=int, default=0,
                        help="Only process the first N proteins of each shard.")
    parser.add_argument("--random_init", type=int, default=-1,
                        help=(
                            "If >= 0, ignore the checkpoint and use weights from "
                            "this torch seed instead (untrained-architecture "
                            "control). The run directory is still used for "
                            "folds.json / metrics.json so the protein sets match."
                        ))
    parser.add_argument("--dry_run", action="store_true",
                        help="Print the plan (counts, output paths) and exit.")
    parser.add_argument("--validate_sum", action="store_true",
                        help="Assert that ligand_cross profiles sum to 1 (mean token aggregation).")
    parser.add_argument("--quiet", action="store_true")
    return parser


# ---------------------------------------------------------------------------
# Feature cache
# ---------------------------------------------------------------------------
def _npy_mirror_dir(npz_path: str) -> Path:
    path = Path(npz_path)
    return path.parent / f"{path.stem}_npy"


def build_mmap_cache(npz_path: str) -> Path:
    mirror = _npy_mirror_dir(npz_path)
    mirror.mkdir(parents=True, exist_ok=True)
    payload = np.load(npz_path, allow_pickle=True)
    for key in payload.files:
        target = mirror / f"{key}.npy"
        if target.exists():
            continue
        np.save(target, np.asarray(payload[key]))
        log(f"  wrote {target}")
    return mirror


def load_cache(npz_path: str, use_mmap: bool) -> Dict[str, object]:
    if use_mmap:
        mirror = _npy_mirror_dir(npz_path)
        if not mirror.exists():
            raise SystemExit(
                f"--mmap_cache requested but {mirror} does not exist. "
                f"Run: python tools/extract_multi_attention.py --build_mmap_cache "
                f"--feature_cache {npz_path}"
            )
        raw: Dict[str, np.ndarray] = {}
        for path in sorted(mirror.glob("*.npy")):
            try:
                raw[path.stem] = np.load(path, mmap_mode="r")
            except ValueError:
                raw[path.stem] = np.load(path, allow_pickle=True)
        log(f"[cache] memory-mapped from {mirror}")
    else:
        cache = load_feature_cache(npz_path)
        log(f"[cache] loaded {npz_path}")
        return cache

    for required in ("protein_features", "ligand_features", "protein_mask",
                     "ligand_mask", "protein_indices", "ligand_indices"):
        if required not in raw:
            raise SystemExit(f"Feature cache mirror is missing required key '{required}'.")
    return {
        "protein": raw["protein_features"],
        "ligand": raw["ligand_features"],
        "protein_mask": raw["protein_mask"],
        "ligand_mask": raw["ligand_mask"],
        "protein_indices": raw["protein_indices"],
        "ligand_indices": raw["ligand_indices"],
        "OR": raw.get("OR"),
        "Sequence": raw.get("Sequence"),
        "SMILES": raw.get("SMILES"),
        "Responsive": raw.get("Responsive"),
    }


def ensure_key(cache: Dict[str, object], key: str) -> np.ndarray:
    if key not in cache:
        raise SystemExit(f"Feature cache is missing required key '{key}'.")
    return cache[key]


# ---------------------------------------------------------------------------
# Shard planning
# ---------------------------------------------------------------------------
def discover_runs(runs_root: str, split: str, pattern: Optional[str]) -> List[Tuple[int, Path]]:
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
    shards: Dict[str, Dict[str, object]] = {}
    for seed, run_dir in runs:
        with open(run_dir / "folds.json", "r", encoding="utf-8") as handle:
            folds = json.load(handle)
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


def output_dir_for(args) -> Path:
    if args.attention_kind in SELF_KINDS:
        return Path(args.out_dir) / args.attention_kind
    return Path(args.out_dir) / f"{args.attention_kind}_{args.voc_selection}"


def shard_path(out_dir: Path, shard: str) -> Path:
    return out_dir / f"{shard}.npz"


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
def resolve_torch_device(args) -> torch.device:
    if args.device == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        if args.device == "cuda":
            raise SystemExit("--device cuda requested but CUDA is unavailable.")
        log("[warn] CUDA unavailable, falling back to CPU (this will be slow)")
        return torch.device("cpu")
    count = torch.cuda.device_count()
    index = 0 if args.gpu is None else int(args.gpu)
    if index >= count:
        log(f"[warn] GPU {index} not visible ({count} available); using cuda:0")
        index = 0
    device = torch.device(f"cuda:{index}")
    if args.gpu_fraction and 0 < args.gpu_fraction < 1:
        torch.cuda.set_per_process_memory_fraction(float(args.gpu_fraction), index)
        log(f"[gpu] {device} capped at {args.gpu_fraction:.0%} of memory")
    else:
        log(f"[gpu] {device}")
    return device


# ---------------------------------------------------------------------------
# Ligand selection
# ---------------------------------------------------------------------------
# ``usable_ligands`` lives in crossvoi.core.data and is re-exported above.


# ---------------------------------------------------------------------------
# Attention reduction
# ---------------------------------------------------------------------------
def reduce_heads(weights: torch.Tensor, head_reduction: str) -> torch.Tensor:
    if weights.dim() == 3:
        return weights
    if weights.dim() != 4:
        raise ValueError(f"Unexpected attention tensor rank: {tuple(weights.shape)}")
    if head_reduction == "max":
        return weights.max(dim=1).values
    if head_reduction == "mean":
        return weights.mean(dim=1)
    return weights  # 'all'


def reduce_layers(stack: np.ndarray, layer_reduction: str) -> np.ndarray:
    if stack.shape[0] == 0:
        raise ValueError("No attention layers were recorded.")
    if layer_reduction == "last":
        return stack[-1]
    if layer_reduction == "first":
        return stack[0]
    if layer_reduction == "mean":
        return stack.mean(axis=0)
    return stack  # 'all'


def normalise_axes(vector: np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32)
    while array.ndim < 3:
        array = array[None, ...]
    return array


# ---------------------------------------------------------------------------
# Core extraction
# ---------------------------------------------------------------------------
def extract_self_shard(
    args,
    model,
    cache,
    protein_ids: np.ndarray,
    protein_length: np.ndarray,
    device: torch.device,
    deadline: Optional[float] = None,
) -> Tuple[List[np.ndarray], List[int], List[int], List[float], bool]:
    proteins = ensure_key(cache, "protein")
    protein_mask = ensure_key(cache, "protein_mask")
    ligands = ensure_key(cache, "ligand")
    ligand_mask = ensure_key(cache, "ligand_mask")

    num_layers = int(model.hparams["protein_self_attn_layers"])
    placeholder_ligand = torch.from_numpy(np.asarray(ligands[0:1])).to(device)
    placeholder_mask = torch.from_numpy(np.asarray(ligand_mask[0:1])).to(device)
    average_heads = args.head_reduction == "mean"

    vectors: List[np.ndarray] = []
    lengths: List[int] = []
    sum_devs: List[float] = []

    bar = ProgressBar("self", len(protein_ids), interval=args.progress_interval)
    batch_size = max(int(args.batch_size), 1)
    timed_out = False

    with torch.no_grad():
        for start in range(0, len(protein_ids), batch_size):
            if deadline is not None and time.time() > deadline:
                timed_out = True
                log("\n[timeout] soft time budget reached; stopping this shard")
                break
            stop = min(start + batch_size, len(protein_ids))
            indices = protein_ids[start:stop]
            count = stop - start

            protein_batch = torch.from_numpy(
                np.asarray(proteins[indices], dtype=np.float32)
            ).to(device)
            mask_batch = torch.from_numpy(
                np.asarray(protein_mask[indices], dtype=bool)
            ).to(device)
            ligand_batch = placeholder_ligand.expand(count, -1, -1)
            ligand_mask_batch = placeholder_mask.expand(count, -1)

            model(
                protein_batch,
                ligand_batch,
                mask_batch,
                ligand_mask_batch,
                save_attention=True,
                average_attn_weights=average_heads,
            )
            layers = model.attention_weights.get("protein_self", [])
            if not layers:
                raise RuntimeError("Model did not record 'protein_self' weights.")

            layer_arrays = [layer.detach().float().cpu().numpy() for layer in layers]

            for offset in range(count):
                length = true_length(np.asarray(protein_mask[indices[offset]]))
                if length <= 0:
                    continue
                per_layer = []
                for array in layer_arrays:
                    single = array[offset]
                    single = reduce_heads_torch_to_numpy(single, args.head_reduction)
                    square = single[..., :length, :length]
                    if args.self_aggregation == "max":
                        reduced = square.max(axis=-1)
                    elif args.self_aggregation == "sum":
                        reduced = square.sum(axis=-1)
                    else:
                        reduced = square.mean(axis=-1)
                    per_layer.append(np.asarray(reduced, dtype=np.float32))
                stacked = np.stack(per_layer, axis=0)
                if stacked.ndim == 2:
                    stacked = stacked[:, None, :]
                vectors.append(stacked)
                lengths.append(length)
                sum_devs.append(float("nan"))
            bar.update(count)

    bar.close()
    return vectors, lengths, [0] * len(vectors), sum_devs, timed_out


def reduce_heads_torch_to_numpy(single: np.ndarray, head_reduction: str) -> np.ndarray:
    if single.ndim == 3 and head_reduction in ("mean", "max"):
        if head_reduction == "max":
            return single.max(axis=0)
        return single.mean(axis=0)
    return single


def extract_cross_shard(
    args,
    model,
    cache,
    protein_ids: np.ndarray,
    voc_lists: Sequence[np.ndarray],
    device: torch.device,
    deadline: Optional[float] = None,
) -> Tuple[List[np.ndarray], List[int], List[int], List[float], bool]:
    proteins = ensure_key(cache, "protein")
    protein_mask = ensure_key(cache, "protein_mask")
    ligands = ensure_key(cache, "ligand")
    ligand_mask = ensure_key(cache, "ligand_mask")

    num_layers = int(model.hparams["cross_attn_layers"])
    num_heads = int(model.hparams["num_heads"])
    head_slots = num_heads if args.head_reduction == "all" else 1
    average_heads = args.head_reduction == "mean"

    protein_lengths = [true_length(np.asarray(protein_mask[p])) for p in protein_ids]
    accumulators = [
        np.zeros((num_layers, head_slots, max(length, 1)), dtype=np.float64)
        for length in protein_lengths
    ]

    pair_protein: List[int] = []
    pair_ligand: List[int] = []
    pair_owner: List[int] = []
    pair_count_per_owner = np.zeros(len(protein_ids), dtype=np.int64)
    for owner, (protein, vocs) in enumerate(zip(protein_ids, voc_lists)):
        for ligand in vocs:
            pair_protein.append(int(protein))
            pair_ligand.append(int(ligand))
            pair_owner.append(owner)
        pair_count_per_owner[owner] = len(vocs)

    total_pairs = len(pair_protein)
    if total_pairs == 0:
        return [], [], [], [], False

    bar = ProgressBar("cross", total_pairs, interval=args.progress_interval)
    batch_size = max(int(args.batch_size), 1)
    timed_out = False
    processed_pairs = 0

    with torch.no_grad():
        for start in range(0, total_pairs, batch_size):
            if deadline is not None and time.time() > deadline:
                timed_out = True
                log("\n[timeout] soft time budget reached; stopping this shard")
                break
            stop = min(start + batch_size, total_pairs)
            p_idx = np.asarray(pair_protein[start:stop], dtype=np.int64)
            l_idx = np.asarray(pair_ligand[start:stop], dtype=np.int64)

            protein_batch = torch.from_numpy(
                np.asarray(proteins[p_idx], dtype=np.float32)
            ).to(device)
            ligand_batch = torch.from_numpy(
                np.asarray(ligands[l_idx], dtype=np.float32)
            ).to(device)
            protein_mask_batch = torch.from_numpy(
                np.asarray(protein_mask[p_idx], dtype=bool)
            ).to(device)
            ligand_mask_batch = torch.from_numpy(
                np.asarray(ligand_mask[l_idx], dtype=bool)
            ).to(device)

            model(
                protein_batch,
                ligand_batch,
                protein_mask_batch,
                ligand_mask_batch,
                save_attention=True,
                average_attn_weights=average_heads,
            )
            layers = model.attention_weights.get("ligand_cross", [])
            if not layers:
                raise RuntimeError("Model did not record 'ligand_cross' weights.")

            for layer_index, layer in enumerate(layers):
                weights = layer.detach()
                if weights.dim() == 4:
                    if args.head_reduction == "max":
                        weights = weights.max(dim=1).values
                    elif args.head_reduction == "mean":
                        weights = weights.mean(dim=1)
                    else:
                        weights = weights.permute(0, 2, 3, 1)
                array = weights.float().cpu().numpy()

                for offset in range(stop - start):
                    owner = pair_owner[start + offset]
                    ligand = int(l_idx[offset])
                    tokens = true_length(np.asarray(ligand_mask[ligand]))
                    residues = protein_lengths[owner]
                    if tokens <= 0 or residues <= 0:
                        continue
                    if array.ndim == 4:
                        block = array[offset, :tokens, :residues, :]
                        if args.token_aggregation == "mean":
                            reduced = block.mean(axis=0)
                        else:
                            reduced = block.sum(axis=0)
                        accumulators[owner][layer_index, :, :residues] += reduced.T
                    else:
                        block = array[offset, :tokens, :residues]
                        if args.token_aggregation == "mean":
                            reduced = block.mean(axis=0)
                        else:
                            reduced = block.sum(axis=0)
                        accumulators[owner][layer_index, 0, :residues] += reduced
            bar.update(stop - start)
            processed_pairs = stop

    bar.close()

    vectors: List[np.ndarray] = []
    lengths: List[int] = []
    counts: List[int] = []
    sum_devs: List[float] = []

    check_sum = (
        args.token_aggregation == "mean" and args.head_reduction in SUM_PRESERVING_HEADS
    )

    cumulative_end = np.cumsum(pair_count_per_owner)

    for owner in range(len(protein_ids)):
        count = int(pair_count_per_owner[owner])
        length = protein_lengths[owner]
        if count == 0 or length <= 0:
            continue
        if timed_out and int(cumulative_end[owner]) > processed_pairs:
            continue
        averaged = accumulators[owner][:, :, :length] / float(count)
        vectors.append(np.asarray(averaged, dtype=np.float32))
        lengths.append(length)
        counts.append(count)

        if check_sum:
            sums = averaged.sum(axis=-1)
            sum_devs.append(float(np.abs(sums - 1.0).max()))
        else:
            sum_devs.append(float("nan"))

    return vectors, lengths, counts, sum_devs, timed_out


# ---------------------------------------------------------------------------
# Per-shard driver
# ---------------------------------------------------------------------------
def run_shard(args, shard_name: str, info, cache, context) -> Optional[Path]:
    out_dir = output_dir_for(args)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = shard_path(out_dir, shard_name)
    skipped_path = out_dir / f"skipped_{shard_name}.csv"

    if args.skip_existing and final_path.exists():
        log(f"[skip] {shard_name}: {final_path} already exists")
        return None

    protein_of_row = context["protein_of_row"]
    ligand_of_row = context["ligand_of_row"]
    responsive = context["responsive"]
    rows_by_protein = context["rows_by_protein"]
    protein_sequences = context["protein_sequences"]
    protein_names = context["protein_names"]
    protein_labels = context["protein_labels"]
    protein_mask = ensure_key(cache, "protein_mask")

    val_rows = info["val_rows"]
    val_proteins = np.unique(protein_of_row[val_rows])

    log("")
    log("=" * 78)
    log(f"shard {shard_name}  run={info['run_dir'].name}  fold={info['fold']}  seed={info['seed']}")
    log(f"validation rows: {len(val_rows)}  unique proteins: {len(val_proteins)}")
    log(f"attention_kind={args.attention_kind}  layer={args.layer_reduction}  "
        f"head={args.head_reduction}  voc={args.voc_selection}")

    voc_lists: List[np.ndarray] = []
    skipped: List[Tuple[int, str]] = []
    kept_proteins: List[int] = []
    for protein in val_proteins:
        length = true_length(np.asarray(protein_mask[protein]))
        if length <= 0:
            skipped.append((int(protein), "zero_length"))
            continue
        if args.attention_kind in CROSS_KINDS:
            vocs = usable_ligands(
                int(protein), rows_by_protein, ligand_of_row, responsive, args.voc_selection
            )
            if vocs.size < max(int(args.min_voc), 1):
                skipped.append((int(protein), f"no_{args.voc_selection}_voc"))
                continue
            voc_lists.append(vocs)
        kept_proteins.append(int(protein))

    if args.limit and args.limit > 0:
        kept_proteins = kept_proteins[: args.limit]
        if args.attention_kind in CROSS_KINDS:
            voc_lists = voc_lists[: args.limit]
        log(f"[limit] truncated to {len(kept_proteins)} proteins")

    if not kept_proteins:
        log(f"[warn] {shard_name}: nothing to do after filtering")
        return None

    if args.dry_run:
        if args.attention_kind in CROSS_KINDS:
            total_pairs = int(sum(len(v) for v in voc_lists))
            log(f"[dry_run] would forward {total_pairs} (protein, ligand) pairs")
        else:
            log(f"[dry_run] would forward {len(kept_proteins)} proteins")
        log(f"[dry_run] output would be {final_path}")
        return None

    device = context["device"]
    run_config = load_run_config(info["run_dir"])
    arch = build_arch_config(run_config, args.arch)
    checkpoint = info["run_dir"] / f"fold_{info['fold']}.pt"
    if args.random_init is not None and args.random_init >= 0:
        torch.manual_seed(int(args.random_init) + int(info["fold"]))
        model = ProteinLigandInteractionModel(
            protein_embed_dim=ensure_key(cache, "protein").shape[2],
            ligand_embed_dim=ensure_key(cache, "ligand").shape[2],
            hidden_dim=int(arch["hidden_dim"]),
            protein_self_attn_layers=int(arch["protein_self_attn_layers"]),
            ligand_self_attn_layers=int(arch["ligand_self_attn_layers"]),
            cross_attn_layers=int(arch["cross_attn_layers"]),
            num_heads=int(arch["num_heads"]),
            fc_hidden_dims=arch["fc_hidden_dims"],
            dropout_rate=float(arch["dropout_rate"]),
            max_protein_len=int(arch["max_protein_len"]),
            max_ligand_len=int(arch["max_ligand_len"]),
        ).to(device)
        model.eval()
        log(
            f"[random-init] {shard_name}: weights from torch seed "
            f"{int(args.random_init) + int(info['fold'])} (no checkpoint loaded)"
        )
    else:
        if not checkpoint.exists():
            raise SystemExit(f"checkpoint not found: {checkpoint}")
        model = load_model(
            checkpoint,
            arch,
            ensure_key(cache, "protein").shape[2],
            ensure_key(cache, "ligand").shape[2],
            device,
        )

    deadline = None
    if args.max_minutes and args.max_minutes > 0:
        deadline = time.time() + args.max_minutes * 60.0

    started = time.time()
    if args.attention_kind in SELF_KINDS:
        vectors, lengths, counts, sum_devs, timed_out = extract_self_shard(
            args, model, cache, np.asarray(kept_proteins, dtype=np.int64),
            np.asarray([true_length(np.asarray(protein_mask[p])) for p in kept_proteins]),
            device, deadline,
        )
    else:
        vectors, lengths, counts, sum_devs, timed_out = extract_cross_shard(
            args, model, cache, np.asarray(kept_proteins, dtype=np.int64),
            voc_lists, device, deadline,
        )

    elapsed = time.time() - started
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if not vectors:
        log(f"[warn] {shard_name}: no attention vectors produced")
        return None
    if len(vectors) > len(kept_proteins):
        raise RuntimeError(
            f"{shard_name}: produced {len(vectors)} vectors for "
            f"{len(kept_proteins)} proteins; the skip logic diverged"
        )
    if len(vectors) < len(kept_proteins):
        log(
            f"[truncate] {shard_name}: keeping the first {len(vectors)} of "
            f"{len(kept_proteins)} proteins (soft time budget)"
        )
        kept_proteins = kept_proteins[: len(vectors)]

    partial = bool(timed_out)
    if partial:
        log(f"[partial] {shard_name}: stopping early, {len(kept_proteins)} proteins written")
    reduced = [
        normalise_axes(reduce_layers(vector, args.layer_reduction)) for vector in vectors
    ]
    layer_axis = reduced[0].shape[0]
    head_axis = reduced[0].shape[1]
    max_length = max(lengths)

    padded = np.zeros((len(reduced), layer_axis, head_axis, max_length), dtype=np.float32)
    for index, profile in enumerate(reduced):
        padded[index, :, :, : lengths[index]] = profile

    if args.head_reduction == "all":
        attn = np.zeros((len(reduced), layer_axis, max_length), dtype=np.float32)
        extra = {"attn_head": padded}
    else:
        attn = padded[:, :, 0, :]
        extra = {}

    layer_labels = (
        ",".join(str(i) for i in range(layer_axis))
        if args.layer_reduction == "all"
        else args.layer_reduction
    )
    head_labels = (
        ",".join(str(i) for i in range(head_axis))
        if args.head_reduction == "all"
        else args.head_reduction
    )

    meta = {
        "attention_kind": args.attention_kind,
        "shard": shard_name,
        "seed": info["seed"],
        "fold": info["fold"],
        "run_dir": str(info["run_dir"]),
        "checkpoint": str(checkpoint),
        "voc_selection": args.voc_selection if args.attention_kind in CROSS_KINDS else None,
        "layer_reduction": args.layer_reduction,
        "head_reduction": args.head_reduction,
        "token_aggregation": args.token_aggregation,
        "self_aggregation": args.self_aggregation,
        "min_voc": args.min_voc,
        "batch_size": args.batch_size,
        "n_proteins": len(kept_proteins),
        "n_skipped": len(skipped),
        "n_pairs": int(sum(counts)) if args.attention_kind in CROSS_KINDS else 0,
        "layer_slots": int(layer_axis),
        "head_slots": int(head_axis),
        "num_heads": int(arch.get("num_heads", 0)),
        "elapsed_seconds": round(elapsed, 2),
        "timed_out": bool(partial),
        "validated_sum": bool(
            args.validate_sum and args.attention_kind in CROSS_KINDS
            and args.token_aggregation == "mean"
            and args.head_reduction in SUM_PRESERVING_HEADS
        ),
    }

    target = out_dir / f"{shard_name}.PARTIAL.npz" if partial else final_path

    np.savez_compressed(
        target,
        protein_idx=np.asarray(kept_proteins, dtype=np.int32),
        name=np.asarray([protein_labels[p] for p in kept_proteins]),
        sequence=np.asarray([protein_sequences[p] for p in kept_proteins]),
        length=np.asarray(lengths, dtype=np.int32),
        attn=attn,
        n_voc=np.asarray(counts, dtype=np.int32),
        sum_dev=np.asarray(sum_devs, dtype=np.float32),
        layer_labels=np.asarray(layer_labels),
        head_labels=np.asarray(head_labels),
        meta_json=np.asarray(json.dumps(meta, ensure_ascii=False)),
        **extra,
    )

    if args.validate_sum and args.attention_kind in CROSS_KINDS:
        finite = [value for value in sum_devs if np.isfinite(value)]
        if finite:
            worst = max(finite)
            status = "ok" if worst <= 5e-3 else "WARNING"
            log(f"[validate] max |sum-1| = {worst:.3e} ({status}, {len(finite)} vectors)")
        else:
            log("[validate] skipped: only defined for --token_aggregation mean "
                "with --head_reduction mean/all")

    with open(skipped_path, "w", encoding="utf-8") as handle:
        handle.write("protein_idx,name,reason\n")
        for protein, reason in skipped:
            handle.write(f"{protein},{protein_labels[protein]},{reason}\n")

    suffix = " (PARTIAL)" if partial else ""
    log(f"[write] {target.name}{suffix}  proteins={len(kept_proteins)}  "
        f"skipped={len(skipped)}  max_len={max_length}  layers={layer_axis}  "
        f"heads={head_axis}  {fmt_duration(elapsed)}")
    return target


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def load_responsive(cache: Dict[str, object], dataset_path: str) -> np.ndarray:
    if cache.get("Responsive") is not None:
        return np.asarray(cache["Responsive"], dtype=np.int64)
    if not Path(dataset_path).exists():
        raise SystemExit(
            "Responsive labels are not in the feature cache and the dataset is "
            f"missing: {dataset_path}"
        )
    import pandas as pd

    frame = pd.read_csv(dataset_path, usecols=["Responsive"])
    return np.asarray(frame["Responsive"].to_numpy(), dtype=np.int64)


def build_context(args, cache) -> Dict[str, object]:
    protein_of_row = np.asarray(ensure_key(cache, "protein_indices"), dtype=np.int64)
    ligand_of_row = np.asarray(ensure_key(cache, "ligand_indices"), dtype=np.int64)
    responsive = load_responsive(cache, args.dataset_path)

    num_rows = protein_of_row.shape[0]
    rows_by_protein: List[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(
        int(protein_of_row.max()) + 1
    )]
    buckets: List[List[int]] = [[] for _ in range(len(rows_by_protein))]
    for row in range(num_rows):
        buckets[int(protein_of_row[row])].append(row)
    for index, bucket in enumerate(buckets):
        rows_by_protein[index] = np.asarray(bucket, dtype=np.int64)

    unique = collect_unique_sequences(cache, args.dataset_path)
    protein_sequences = unique["protein"]
    protein_names = unique["protein_names"]
    protein_labels = build_display_labels(protein_names, protein_sequences)

    return {
        "protein_of_row": protein_of_row,
        "ligand_of_row": ligand_of_row,
        "responsive": responsive,
        "rows_by_protein": rows_by_protein,
        "protein_sequences": protein_sequences,
        "protein_names": protein_names,
        "protein_labels": protein_labels,
    }


def _manifest(args, command: Optional[str], written: int = 0,
              pending: int = 0) -> Dict[str, object]:
    config = {
        "attention_kind": args.attention_kind,
        "split": args.split,
        "run_pattern": args.run_pattern,
        "layer_reduction": args.layer_reduction,
        "head_reduction": args.head_reduction,
        "token_aggregation": args.token_aggregation,
        "self_aggregation": args.self_aggregation,
        "voc_selection": args.voc_selection,
        "min_voc": args.min_voc,
        "only_shard": args.only_shard,
        "skip_existing": bool(args.skip_existing),
        "limit": args.limit,
        "random_init": args.random_init,
        "batch_size": args.batch_size,
        "device": args.device,
        "gpu": args.gpu,
        "validate_sum": bool(args.validate_sum),
    }
    inputs = {
        "runs_root": args.runs_root,
        "feature_cache": args.feature_cache,
        "dataset_path": args.dataset_path,
    }
    extra = {"written": written, "pending": pending}
    return build_manifest(
        "attention_extract",
        probe="attention_extract",
        config=config,
        command=command,
        inputs=inputs,
        extra=extra,
    )


def run(args, command: Optional[str] = None) -> int:
    """Execute an extraction plan from a parsed argparse namespace."""
    if args.build_mmap_cache:
        mirror = build_mmap_cache(args.feature_cache)
        log(f"[cache] mirror ready at {mirror}")
        return 0

    runs = discover_runs(args.runs_root, args.split, args.run_pattern)
    if not runs:
        raise SystemExit(
            f"No runs matched '{args.run_pattern or args.split + '_cv_seed*'}' under {args.runs_root}"
        )
    log(f"[runs] {len(runs)} run(s): " + ", ".join(f"seed{seed}:{path.name}" for seed, path in runs))

    shards = build_shards(runs)
    out_dir = output_dir_for(args)
    log(f"[plan] {len(shards)} shard(s) -> {out_dir}")

    if args.list_shards:
        for name, info in shards.items():
            exists = "done" if shard_path(out_dir, name).exists() else "todo"
            log(f"  {name:14s} fold={info['fold']} val_rows={len(info['val_rows']):6d}  {exists}")
        return 0

    if args.only_shard:
        if args.only_shard not in shards:
            raise SystemExit(
                f"--only_shard {args.only_shard} not found. Available: {', '.join(sorted(shards))}"
            )
        selected = {args.only_shard: shards[args.only_shard]}
    else:
        selected = shards

    cache = load_cache(args.feature_cache, args.mmap_cache)
    context = build_context(args, cache)
    context["device"] = torch.device("cpu") if args.dry_run else resolve_torch_device(args)

    pending = []
    for name, info in selected.items():
        if args.skip_existing and shard_path(out_dir, name).exists():
            log(f"[skip] {name} already complete")
            continue
        pending.append((name, info))
    if not pending:
        log("[done] nothing to do -- all selected shards already exist")
        if not args.dry_run:
            manifest = _manifest(args, command, written=0, pending=0)
            write_manifest(out_dir, manifest)
        return 0

    log(f"[run] {len(pending)} shard(s) pending on {context['device']}")
    started = time.time()
    written = 0
    for index, (name, info) in enumerate(pending, start=1):
        log(f"\n### shard {index}/{len(pending)}: {name}")
        try:
            result = run_shard(args, name, info, cache, context)
        except Exception as error:  # keep the sweep alive on a single bad shard
            log(f"[error] {name} failed: {type(error).__name__}: {error}")
            import traceback

            traceback.print_exc()
            continue
        if result is not None:
            written += 1

    if args.dry_run:
        log(f"\n[dry run] inspected {len(pending)} shard(s); nothing was written")
        return 0

    manifest = _manifest(args, command, written=written, pending=len(pending))
    write_manifest(out_dir, manifest)

    log(f"\n[all done] {written}/{len(pending)} shard(s) written "
        f"in {fmt_duration(time.time() - started)}")
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return run(args, command=" ".join(sys.argv))


__all__ = [
    "DEFAULT_RUNS_ROOT", "DEFAULT_FEATURE_CACHE", "DEFAULT_DATASET", "DEFAULT_OUT_DIR",
    "SELF_KINDS", "CROSS_KINDS", "ALL_KINDS", "VOC_SELECTIONS", "SUM_PRESERVING_HEADS",
    "fmt_duration", "ProgressBar", "build_parser", "_npy_mirror_dir", "build_mmap_cache",
    "load_cache", "ensure_key", "discover_runs", "build_shards", "output_dir_for",
    "shard_path", "resolve_torch_device", "usable_ligands", "reduce_heads",
    "reduce_layers", "normalise_axes", "extract_self_shard",
    "reduce_heads_torch_to_numpy", "extract_cross_shard", "run_shard",
    "load_responsive", "build_context", "run", "main",
]
