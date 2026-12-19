#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate sequence-similarity-aware train/test or cross-validation split files.

WHY THIS EXISTS
---------------
``train.py --split_strategy sequence`` only guarantees that no *identical*
protein sequence appears in both train and test. It does not prevent a
near-identical homolog from leaking across the split, which inflates test
metrics: an olfactory receptor in the test set may be 85% identical to one the
model trained on. This tool clusters protein sequences by pairwise identity and
assigns **whole clusters** to a single split, so no protein in one split is more
than ``--identity_threshold`` similar to a protein in another. It is a stricter
version of the ``sequence`` strategy.

WHEN TO RUN IT
--------------
Before training, whenever a leakage-free evaluation is required. Generate the
files once per (threshold, seed) combination and reuse them across runs and
models. The output is consumed by ``train.py --split_strategy idx``.

``--seed`` only controls how clusters are distributed across splits; the
clustering itself is deterministic, so different seeds give equally valid,
differently-composed splits (useful for multi-seed error bars).

KEY CAVEAT — CHOOSING THE THRESHOLD
-----------------------------------
This dataset is 100% olfactory receptors, so *all* sequences are already related:
the minimum pairwise identity is about 0.36. A threshold at or below 0.50
therefore collapses every sequence into a single cluster, and the script will
refuse to run when the cluster count is too small. Measured cluster counts on
``data/Origin_data.csv`` (1205 unique sequences):

    threshold  0.50  0.55  0.60  0.65  0.70  0.80  0.90
    clusters      1    11    69   176   236   323   370

Use 0.60-0.80 for 5-fold CV; 0.70 is the default and a reasonable middle ground.

METHOD
------
1. Deduplicate protein sequences from the dataset.
2. Compute pairwise global-alignment identity between the unique sequences.
   Identity is ``n_identical_residues / denominator``, where the denominator is
   controlled by ``--identity_denominator`` (default ``min``, i.e. containment
   identity, which groups truncated variants together).
3. Build similarity clusters at ``--identity_threshold``.
   ``--linkage single`` (default) uses connected components, which is the only
   choice that *strictly guarantees* no above-threshold pair crosses splits.
   ``average`` / ``complete`` are available but can split a connected component
   and therefore re-introduce leakage; they emit a warning when that happens.
4. Assign whole clusters to splits with a greedy pass followed by a refinement
   pass, balancing row counts and positive-label counts across folds.
5. Verify (completeness, exclusivity, max cross-split identity) and write.

PERFORMANCE
-----------
All 725,410 sequence pairs take roughly 20-25 s with 16 worker processes. The
result is cached in ``.cache/sequence_similarity_pairs.npz`` and keyed by a
fingerprint of the sequence set, so changing ``--seed`` or
``--identity_threshold`` reuses the matrix and finishes in about a second.

OUTPUT FORMAT
-------------
Exactly what ``train.py`` expects:

* single split -> ``--split_strategy idx --idx_split_file <file>``
* cross-validation -> ``--split_strategy idx --idx_split_dir <dir>``
  ``--idx_split_prefix <prefix>`` (one CSV per fold)

Each CSV has two columns::

    idx,dataset

``idx`` is the original ``idx`` value of ``data/Origin_data.csv`` (verified to
equal the positional row index). ``dataset`` is ``train`` / ``test`` for a
single split, and ``train`` / ``val`` for each CV fold. ``train.py`` lowercases
these values and accepts ``train|training`` and ``test|testing|val|valid|validation``.

A ``cluster_assignments.csv`` (``idx,OR,label,cluster,cluster_size,split``) is
written alongside the split files to make the grouping inspectable.

EXAMPLES
--------
Single 80/20 split at 70% identity, seed 1::

    python3 tools/make_similarity_split.py \\
        --dataset_path data/Origin_data.csv \\
        --identity_threshold 0.7 \\
        --seed 1 \\
        --test_size 0.2 \\
        --output_dir splits/seqsim_t07_seed1

5-fold CV at 70% identity, seed 1::

    python3 tools/make_similarity_split.py \\
        --dataset_path data/Origin_data.csv \\
        --identity_threshold 0.7 \\
        --seed 1 \\
        --cross_validation --n_splits 5 \\
        --output_dir splits/seqsim_t07_seed1

Then train with::

    python3 train.py --split_strategy idx \\
        --idx_split_file splits/seqsim_t07_seed1/split01.csv

    python3 train.py --split_strategy idx --cross_validation \\
        --idx_split_dir splits/seqsim_t07_seed1 --idx_split_prefix split
"""

from __future__ import annotations

import argparse
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from crossvoi.core.schema import build_manifest, write_manifest


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_DATASET = "data/Origin_data.csv"
DEFAULT_CACHE = ".cache/sequence_similarity_pairs.npz"
DEFAULT_THRESHOLD = 0.7
MIN_MEANINGFUL_THRESHOLD = 0.40  # below this, every OR collapses into one cluster

# Modules that require NumPy float64 comparisons; keep the tolerance tight.
_IDENTITY_DECIMALS = 6


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def log(message: str) -> None:
    """Print immediately so progress survives an interrupted run."""
    print(message, flush=True)


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------
def load_dataset(path: str) -> pd.DataFrame:
    """Load the dataset and normalise the column names used by ``train.py``."""
    df = pd.read_csv(path)
    rename = {}
    for col in df.columns:
        low = col.strip().lower()
        if low == "idx":
            rename[col] = "idx"
        elif low == "or":
            rename[col] = "OR"
        elif low == "sequence":
            rename[col] = "Sequence"
        elif low == "smiles":
            rename[col] = "SMILES"
        elif low == "responsive":
            rename[col] = "Responsive"
    df = df.rename(columns=rename)

    required = ["idx", "Sequence", "Responsive"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset {path} is missing required columns: {missing}")

    df = df.copy()
    df["idx"] = df["idx"].astype(int)
    df["Sequence"] = df["Sequence"].astype(str)
    df["Responsive"] = df["Responsive"].astype(int)

    if df["idx"].duplicated().any():
        raise ValueError(f"Dataset {path} contains duplicated idx values.")

    return df


def unique_sequences(df: pd.DataFrame) -> list[str]:
    """Return unique sequences in first-appearance order (deterministic)."""
    return list(dict.fromkeys(df["Sequence"].tolist()))


# ---------------------------------------------------------------------------
# Pairwise identity via global alignment
# ---------------------------------------------------------------------------
_SEQS: list[str] | None = None
_N_SEQ: int = 0


def _make_aligner():
    """Global aligner that maximises the number of identical residues.

    With match=1 and mismatch/gap=0, ``aligner.score(a, b)`` is exactly the
    maximum number of identical positions achievable in a global alignment,
    which is the numerator of sequence identity. This avoids materialising full
    alignment objects (much faster and lower memory).
    """
    from Bio.Align import PairwiseAligner

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 1.0
    aligner.mismatch_score = 0.0
    aligner.open_gap_score = 0.0
    aligner.extend_gap_score = 0.0
    return aligner


_ALIGNER = None


def _init_worker(seqs: list[str]) -> None:
    """Initialise per-process state (executed once per worker under fork)."""
    global _SEQS, _N_SEQ, _ALIGNER
    _SEQS = seqs
    _N_SEQ = len(seqs)
    _ALIGNER = _make_aligner()


def _score_block(bounds: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score all pairs ``(i, j)`` with ``i`` in ``[lo, hi)`` and ``j > i``."""
    lo, hi = bounds
    out_i, out_j, out_s = [], [], []
    aligner = _ALIGNER
    seqs = _SEQS
    for i in range(lo, hi):
        si = seqs[i]
        for j in range(i + 1, _N_SEQ):
            out_i.append(i)
            out_j.append(j)
            out_s.append(aligner.score(si, seqs[j]))
    return (
        np.asarray(out_i, dtype=np.int32),
        np.asarray(out_j, dtype=np.int32),
        np.asarray(out_s, dtype=np.float32),
    )


def _fingerprint(seqs: list[str]) -> str:
    """Stable fingerprint of the sequence set, used to validate the cache."""
    digest = hashlib.sha1()
    for s in seqs:
        digest.update(s.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def compute_pairwise_scores(
    seqs: list[str],
    cache_path: Path,
    num_workers: int | None,
    force_recompute: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(ii, jj, scores)`` for every pair ``j > i``.

    Results are cached on disk, keyed by a fingerprint of the sequence set, so
    repeated runs with different seeds or thresholds reuse the same matrix.
    """
    fp = _fingerprint(seqs)

    if cache_path.exists() and not force_recompute:
        try:
            payload = np.load(cache_path, allow_pickle=True)
            if str(payload["fingerprint"]) == fp:
                log(f"[similarity] reusing cache: {cache_path}")
                return payload["ii"], payload["jj"], payload["scores"]
            log(f"[similarity] cache fingerprint mismatch, recomputing: {cache_path}")
        except Exception as exc:  # corrupt or incompatible cache
            log(f"[similarity] could not read cache ({exc}), recomputing")

    n = len(seqs)
    total = n * (n - 1) // 2
    workers = num_workers or min(os.cpu_count() or 1, 16)

    # Chunk by the first index so every task owns a contiguous set of rows.
    chunk_rows = max(1, n // (workers * 4))
    bounds = [(lo, min(lo + chunk_rows, n)) for lo in range(0, n, chunk_rows)]

    log(f"[similarity] scoring {total:,} pairs with {workers} workers "
        f"({len(bounds)} chunks)")

    start = time.time()
    if workers <= 1:
        _init_worker(seqs)
        parts = [_score_block(b) for b in bounds]
    else:
        from multiprocessing import Pool

        with Pool(processes=workers, initializer=_init_worker, initargs=(seqs,)) as pool:
            parts = pool.map(_score_block, bounds, chunksize=1)
    elapsed = time.time() - start

    ii = np.concatenate([p[0] for p in parts])
    jj = np.concatenate([p[1] for p in parts])
    scores = np.concatenate([p[2] for p in parts]).astype(np.float64)

    order = np.lexsort((jj, ii))
    ii, jj, scores = ii[order], jj[order], scores[order]

    log(f"[similarity] done in {elapsed:.1f}s")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        ii=ii,
        jj=jj,
        scores=scores,
        fingerprint=np.array(fp),
    )
    log(f"[similarity] cache written: {cache_path}")
    return ii, jj, scores


def compute_identity(
    ii: np.ndarray,
    jj: np.ndarray,
    scores: np.ndarray,
    seqs: list[str],
    denominator: str,
) -> np.ndarray:
    """Convert raw match counts into identity values."""
    lengths = np.asarray([len(s) for s in seqs], dtype=np.float64)
    la, lb = lengths[ii], lengths[jj]
    if denominator == "min":
        denom = np.minimum(la, lb)
    elif denominator == "max":
        denom = np.maximum(la, lb)
    elif denominator == "mean":
        denom = 0.5 * (la + lb)
    else:
        raise ValueError(f"Unsupported identity denominator: {denominator}")
    return np.round(scores / denom, _IDENTITY_DECIMALS)


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------
def _renumber_by_size(labels: np.ndarray, n: int) -> np.ndarray:
    """Renumber cluster ids so that id 0 is the largest cluster."""
    counts = np.bincount(labels, minlength=n)
    order = np.argsort(-counts, kind="stable")
    remap = np.empty_like(order)
    remap[order] = np.arange(order.size)
    return remap[labels]


def build_clusters(
    seqs: list[str],
    ii: np.ndarray,
    jj: np.ndarray,
    identity: np.ndarray,
    threshold: float,
    linkage: str,
) -> np.ndarray:
    """Return ``cluster_of_seq``: an int label per unique sequence.

    ``single`` linkage is the default because connected components guarantee
    that every pair above ``threshold`` lands in the same cluster. ``average``
    and ``complete`` are supported for comparison but do not provide that
    guarantee.
    """
    n = len(seqs)

    if linkage == "single":
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        keep = identity >= threshold
        if not keep.any():
            labels = np.arange(n, dtype=np.int64)
        else:
            rows, cols = ii[keep], jj[keep]
            graph = coo_matrix(
                (np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(n, n)
            )
            _, labels = connected_components(graph, directed=False)
            labels = labels.astype(np.int64)
        # Renumber clusters by descending size so cluster ids are informative.
        labels = _renumber_by_size(labels, n)
        log(f"[cluster] single linkage @ {threshold:.2f}: "
            f"{int(labels.max()) + 1} clusters from {n} sequences")
        return labels

    if linkage in {"average", "complete"}:
        from scipy.cluster.hierarchy import fcluster, linkage as scipy_linkage
        from scipy.spatial.distance import squareform

        full = np.zeros((n, n), dtype=np.float64)
        full[ii, jj] = 1.0 - identity
        full[jj, ii] = 1.0 - identity
        np.fill_diagonal(full, 0.0)
        condensed = squareform(full, checks=False)
        tree = scipy_linkage(condensed, method=linkage)
        raw = fcluster(tree, t=1.0 - threshold, criterion="distance").astype(np.int64)
        labels = _renumber_by_size(raw, n)
        log(f"[cluster] {linkage} linkage @ {threshold:.2f}: "
            f"{int(labels.max()) + 1} clusters from {n} sequences")
        return labels

    raise ValueError(f"Unsupported linkage: {linkage}")


# ---------------------------------------------------------------------------
# Split assignment
# ---------------------------------------------------------------------------
def _row_weights(df: pd.DataFrame, cluster_of_seq: np.ndarray, seq_to_id: dict[str, int]):
    """Return per-cluster row counts and positive counts."""
    cluster_of_row = np.asarray([cluster_of_seq[seq_to_id[s]] for s in df["Sequence"]], dtype=np.int64)
    n_clusters = int(cluster_of_row.max()) + 1
    sizes = np.bincount(cluster_of_row, minlength=n_clusters)
    positives = np.bincount(cluster_of_row, weights=df["Responsive"].to_numpy(), minlength=n_clusters)
    return cluster_of_row, sizes, positives.astype(np.int64)


def _ordering(sizes: np.ndarray, seed: int) -> np.ndarray:
    """Cluster order for greedy assignment: largest first, seeded random ties."""
    rng = np.random.default_rng(seed)
    jitter = rng.random(sizes.size)
    return np.lexsort((jitter, -sizes))


def _refine_assignments(
    assign: np.ndarray,
    sizes: np.ndarray,
    positives: np.ndarray,
    target_rows: np.ndarray,
    target_pos: np.ndarray,
    max_passes: int = 200,
) -> np.ndarray:
    """Move whole clusters between buckets to reduce size/label imbalance.

    The greedy pass leaves a few clusters poorly placed because assignment is
    irreversible. This pass repeatedly tries relocating single clusters and keeps
    any move that lowers the combined squared deviation from the targets. Whole
    clusters only, so the no-leakage guarantee is preserved.
    """
    n_buckets = target_rows.size
    sizes = sizes.astype(np.float64)
    positives = positives.astype(np.float64)
    tr = np.maximum(target_rows, 1.0)
    tp = np.maximum(target_pos, 1.0)

    bucket_size = np.zeros(n_buckets, dtype=np.float64)
    bucket_pos = np.zeros(n_buckets, dtype=np.float64)
    for c, k in enumerate(assign):
        bucket_size[k] += sizes[c]
        bucket_pos[k] += positives[c]

    def objective(sz: np.ndarray, ps: np.ndarray) -> float:
        return float(np.sum(((sz - tr) / tr) ** 2) + np.sum(((ps - tp) / tp) ** 2))

    for _ in range(max_passes):
        improved = False
        for c in np.argsort(-sizes):
            k = assign[c]
            best_val = objective(bucket_size, bucket_pos)
            best_k = k
            for k2 in range(n_buckets):
                if k2 == k:
                    continue
                bucket_size[k] -= sizes[c]
                bucket_pos[k] -= positives[c]
                bucket_size[k2] += sizes[c]
                bucket_pos[k2] += positives[c]
                val = objective(bucket_size, bucket_pos)
                bucket_size[k2] -= sizes[c]
                bucket_pos[k2] -= positives[c]
                bucket_size[k] += sizes[c]
                bucket_pos[k] += positives[c]
                if val < best_val - 1e-12:
                    best_val, best_k = val, k2
            if best_k != k:
                bucket_size[k] -= sizes[c]
                bucket_pos[k] -= positives[c]
                bucket_size[best_k] += sizes[c]
                bucket_pos[best_k] += positives[c]
                assign[c] = best_k
                improved = True
        if not improved:
            break

    return assign


def assign_folds(
    sizes: np.ndarray,
    positives: np.ndarray,
    n_splits: int,
    seed: int,
) -> np.ndarray:
    """Assign each cluster to a fold, balancing row count and positive count.

    Clusters are visited largest-first and each one goes to the fold whose
    normalised (row, positive) load is lowest. Positives can be heavily
    concentrated inside a single large cluster, so balancing on rows alone would
    leave folds with very different positive counts; the combined cost avoids
    that. No cluster is ever split.
    """
    n_clusters = sizes.size
    total_rows = float(sizes.sum())
    total_pos = float(positives.sum())

    target_rows = max(total_rows / n_splits, 1.0)
    target_pos = max(total_pos / n_splits, 1.0)

    fold_of_cluster = np.full(n_clusters, -1, dtype=np.int64)
    fold_size = np.zeros(n_splits, dtype=np.float64)
    fold_pos = np.zeros(n_splits, dtype=np.float64)

    for c in _ordering(sizes, seed):
        cost = (fold_size + sizes[c]) / target_rows + (fold_pos + positives[c]) / target_pos
        k = int(np.argmin(cost))
        fold_of_cluster[c] = k
        fold_size[k] += sizes[c]
        fold_pos[k] += positives[c]

    fold_of_cluster = _refine_assignments(
        fold_of_cluster,
        sizes,
        positives,
        target_rows=np.full(n_splits, target_rows),
        target_pos=np.full(n_splits, target_pos),
    )
    return fold_of_cluster


def assign_train_test(
    sizes: np.ndarray,
    positives: np.ndarray,
    test_size: float,
    seed: int,
) -> np.ndarray:
    """Assign each cluster to ``0`` (train) or ``1`` (test) with size balance.

    Greedy: visit clusters largest-first and move a cluster to the test side
    whenever doing so brings the test side closer to its target row count and
    positive count. A cluster is never split.
    """
    n_clusters = sizes.size
    target_rows = max(test_size * float(sizes.sum()), 1.0)
    target_pos = max(test_size * float(positives.sum()), 1.0)

    group_of_cluster = np.zeros(n_clusters, dtype=np.int64)
    test_rows = 0.0
    test_pos = 0.0

    for c in _ordering(sizes, seed):
        current = abs(test_rows - target_rows) / target_rows + abs(test_pos - target_pos) / target_pos
        moved = (
            abs(test_rows + sizes[c] - target_rows) / target_rows
            + abs(test_pos + positives[c] - target_pos) / target_pos
        )
        if moved < current:
            group_of_cluster[c] = 1
            test_rows += sizes[c]
            test_pos += positives[c]

    total_rows = float(sizes.sum())
    total_pos = float(positives.sum())
    group_of_cluster = _refine_assignments(
        group_of_cluster,
        sizes,
        positives,
        target_rows=np.array([total_rows * (1.0 - test_size), total_rows * test_size]),
        target_pos=np.array([total_pos * (1.0 - test_size), total_pos * test_size]),
    )
    return group_of_cluster


# ---------------------------------------------------------------------------
# Writing and verification
# ---------------------------------------------------------------------------
def write_split_file(path: Path, idx_values: np.ndarray, dataset_labels: np.ndarray) -> None:
    """Write a ``idx,dataset`` CSV in the format ``train.py`` expects."""
    out = pd.DataFrame({
        "idx": np.asarray(idx_values, dtype=np.int64),
        "dataset": np.asarray(dataset_labels, dtype=object),
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)


def verify_split(
    name: str,
    idx_values: np.ndarray,
    dataset_labels: np.ndarray,
    df: pd.DataFrame,
    seq_fold: np.ndarray,
    ii: np.ndarray,
    jj: np.ndarray,
    identity: np.ndarray,
    threshold: float,
) -> dict:
    """Check completeness, exclusivity, and cross-split identity leakage."""
    label_of_idx = dict(zip(df["idx"].tolist(), df["Responsive"].tolist()))
    expected = set(df["idx"].tolist())
    seen = set(idx_values.tolist())

    problems: list[str] = []
    if seen != expected:
        missing = expected - seen
        extra = seen - expected
        if missing:
            problems.append(f"{len(missing)} dataset rows missing from the split")
        if extra:
            problems.append(f"{len(extra)} unknown idx values in the split")
    if len(seen) != len(idx_values):
        problems.append("duplicated idx values in the split")

    # Cross-split similarity: no pair above threshold may straddle two splits.
    fold_of_seq = seq_fold
    straddle = fold_of_seq[ii] != fold_of_seq[jj]
    max_cross = float(identity[straddle].max()) if straddle.any() else 0.0
    if max_cross >= threshold:
        problems.append(
            f"max cross-split identity {max_cross:.4f} >= threshold {threshold:.2f}"
        )

    groups = {}
    for label in np.unique(dataset_labels):
        mask = dataset_labels == label
        ids = idx_values[mask]
        pos = sum(label_of_idx[i] for i in ids)
        rows = int(mask.sum())
        groups[str(label)] = {
            "rows": rows,
            "positives": int(pos),
            "rate": (pos / rows) if rows else 0.0,
        }

    status = "OK" if not problems else "FAIL"
    log(f"  [{status}] {name}: "
        + ", ".join(
            f"{k}={v['rows']} (pos={v['positives']}, {v['rate'] * 100:.2f}%)"
            for k, v in groups.items()
        )
        + f", max_cross_identity={max_cross:.4f}")
    for p in problems:
        log(f"        ! {p}")

    return {"name": name, "groups": groups, "max_cross_identity": max_cross, "problems": problems}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Cluster protein sequences by pairwise identity and emit split files "
            "compatible with train.py --split_strategy idx."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset_path", type=str, default=DEFAULT_DATASET,
        help="Raw dataset CSV (must contain idx / Sequence / Responsive).",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Directory for the generated split CSVs. Defaults to "
             "splits/seqsim_t<thr>_seed<seed>.",
    )
    parser.add_argument(
        "--identity_threshold", type=float, default=DEFAULT_THRESHOLD,
        help="Sequences with identity >= this value are forced into the same cluster.",
    )
    parser.add_argument(
        "--identity_denominator", type=str, default="min",
        choices=["min", "max", "mean"],
        help="Denominator for identity: min length (containment), max, or mean.",
    )
    parser.add_argument(
        "--linkage", type=str, default="single",
        choices=["single", "average", "complete"],
        help="Clustering linkage. 'single' (connected components) is the only "
             "option that strictly prevents above-threshold leakage.",
    )
    parser.add_argument("--seed", type=int, default=1, help="Seed for fold assignment.")
    parser.add_argument(
        "--cross_validation", action="store_true",
        help="Emit one CSV per fold instead of a single train/test split.",
    )
    parser.add_argument("--n_splits", type=int, default=5, help="Number of CV folds.")
    parser.add_argument(
        "--test_size", type=float, default=0.2,
        help="Fraction of rows for the test split (non-CV mode only).",
    )
    parser.add_argument(
        "--file_prefix", type=str, default="split",
        help="Prefix of the generated CSV files. Pass the same value to "
             "train.py --idx_split_prefix.",
    )
    parser.add_argument(
        "--cache_path", type=str, default=DEFAULT_CACHE,
        help="Cache for the pairwise similarity matrix (reused across seeds).",
    )
    parser.add_argument(
        "--force_recompute", action="store_true",
        help="Ignore the similarity cache and recompute.",
    )
    parser.add_argument(
        "--num_workers", type=int, default=None,
        help="Worker processes for the pairwise scoring. Defaults to min(cpu, 16).",
    )
    parser.add_argument(
        "--save_assignments", dest="save_assignments", action="store_true",
        default=argparse.SUPPRESS,
        help="Write cluster_assignments.csv alongside the split files.",
    )
    parser.add_argument(
        "--no_save_assignments", dest="save_assignments", action="store_false",
        default=argparse.SUPPRESS,
        help="Do not write cluster_assignments.csv.",
    )
    parser.set_defaults(save_assignments=True)
    return parser



def run(args, command=None) -> int:

    if not 0.0 < args.identity_threshold <= 1.0:
        log("ERROR: --identity_threshold must be in (0, 1].")
        return 2
    if args.cross_validation and args.n_splits < 2:
        log("ERROR: --n_splits must be >= 2 for cross-validation.")
        return 2
    if not 0.0 < args.test_size < 1.0:
        log("ERROR: --test_size must be in (0, 1).")
        return 2

    dataset_path = Path(args.dataset_path)
    if not dataset_path.exists():
        log(f"ERROR: dataset not found: {dataset_path}")
        return 2

    output_dir = Path(args.output_dir) if args.output_dir else Path(
        f"splits/seqsim_t{str(args.identity_threshold).replace('.', '')}_seed{args.seed}"
    )

    log("=" * 72)
    log("Sequence-similarity split generator")
    log("=" * 72)
    log(f"dataset            : {dataset_path}")
    log(f"output_dir         : {output_dir}")
    log(f"identity_threshold : {args.identity_threshold}")
    log(f"identity_denominator: {args.identity_denominator}")
    log(f"linkage            : {args.linkage}")
    log(f"mode               : {'cross-validation' if args.cross_validation else 'single split'}")
    if args.cross_validation:
        log(f"n_splits           : {args.n_splits}")
    else:
        log(f"test_size          : {args.test_size}")
    log(f"seed               : {args.seed}")
    log("")

    # ---- 1. load -----------------------------------------------------------
    df = load_dataset(str(dataset_path))
    seqs = unique_sequences(df)
    log(f"[data] rows={len(df)}  unique sequences={len(seqs)}  "
        f"positives={int(df['Responsive'].sum())}")

    if args.identity_threshold <= MIN_MEANINGFUL_THRESHOLD:
        log(f"[warn] threshold {args.identity_threshold:.2f} is <= "
            f"{MIN_MEANINGFUL_THRESHOLD:.2f}; all olfactory receptors are at least "
            "~36% identical, so expect a single cluster.")

    # ---- 2. similarity -----------------------------------------------------
    ii, jj, scores = compute_pairwise_scores(
        seqs,
        cache_path=Path(args.cache_path),
        num_workers=args.num_workers,
        force_recompute=args.force_recompute,
    )
    identity = compute_identity(ii, jj, scores, seqs, args.identity_denominator)
    log(f"[identity] pairs={identity.size:,}  min={identity.min():.4f}  "
        f"median={np.median(identity):.4f}  max={identity.max():.4f}")

    # ---- 3. cluster --------------------------------------------------------
    cluster_of_seq = build_clusters(
        seqs, ii, jj, identity,
        threshold=args.identity_threshold,
        linkage=args.linkage,
    )
    n_clusters = int(cluster_of_seq.max()) + 1
    seq_to_id = {s: i for i, s in enumerate(seqs)}

    cluster_of_row, sizes, positives = _row_weights(df, cluster_of_seq, seq_to_id)
    log(f"[cluster] sizes: max={sizes.max()} mean={sizes.mean():.1f} "
        f"singletons={int((sizes == 1).sum())}")

    required = args.n_splits if args.cross_validation else 2
    if n_clusters < required:
        log(f"ERROR: only {n_clusters} cluster(s) at threshold "
            f"{args.identity_threshold:.2f}, but {required} are required. "
            "Raise --identity_threshold.")
        return 2

    # ---- 4. assign ---------------------------------------------------------
    row_labels = df["Responsive"].to_numpy()
    idx_values = df["idx"].to_numpy(dtype=np.int64)
    results = []

    if args.cross_validation:
        fold_of_cluster = assign_folds(sizes, positives, args.n_splits, args.seed)
        fold_of_row = fold_of_cluster[cluster_of_row]

        width = max(2, len(str(args.n_splits)))
        output_dir.mkdir(parents=True, exist_ok=True)

        log("")
        log(f"[write] {args.n_splits} fold files under {output_dir}")
        for k in range(args.n_splits):
            is_val = fold_of_row == k
            labels = np.where(is_val, "val", "train")
            path = output_dir / f"{args.file_prefix}{k + 1:0{width}d}.csv"
            write_split_file(path, idx_values, labels)
            results.append(verify_split(
                name=path.name,
                idx_values=idx_values,
                dataset_labels=labels,
                df=df,
                seq_fold=fold_of_cluster[cluster_of_seq],
                ii=ii, jj=jj, identity=identity,
                threshold=args.identity_threshold,
            ))
        seq_split = fold_of_cluster[cluster_of_seq]
    else:
        group_of_cluster = assign_train_test(sizes, positives, args.test_size, args.seed)
        group_of_row = group_of_cluster[cluster_of_row]

        labels = np.where(group_of_row == 1, "test", "train")
        width = 2
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"{args.file_prefix}{1:0{width}d}.csv"
        write_split_file(path, idx_values, labels)
        log("")
        log(f"[write] single split -> {path}")
        results.append(verify_split(
            name=path.name,
            idx_values=idx_values,
            dataset_labels=labels,
            df=df,
            seq_fold=group_of_cluster[cluster_of_seq],
            ii=ii, jj=jj, identity=identity,
            threshold=args.identity_threshold,
        ))
        seq_split = group_of_cluster[cluster_of_seq]

    # ---- 5. assignments ----------------------------------------------------
    if args.save_assignments:
        assign_df = pd.DataFrame({
            "idx": idx_values,
            "OR": df["OR"].astype(str).to_numpy() if "OR" in df.columns else "",
            "label": row_labels,
            "cluster": cluster_of_row,
            "cluster_size": sizes[cluster_of_row],
            "split": seq_split[cluster_of_row],
        })
        assign_path = output_dir / "cluster_assignments.csv"
        assign_df.to_csv(assign_path, index=False)
        log(f"[write] cluster assignments -> {assign_path}")

    # ---- manifest ----------------------------------------------------------
    written = [r["name"] for r in results]
    if args.save_assignments:
        written.append("cluster_assignments.csv")
    manifest = build_manifest(
        "sequence_similarity_split",
        probe="make_similarity_split",
        config={
            "identity_threshold": float(args.identity_threshold),
            "identity_denominator": args.identity_denominator,
            "linkage": args.linkage,
            "seed": int(args.seed),
            "cross_validation": bool(args.cross_validation),
            "n_splits": int(args.n_splits),
            "test_size": float(args.test_size),
            "file_prefix": args.file_prefix,
            "save_assignments": bool(args.save_assignments),
        },
        inputs={
            "dataset": str(dataset_path),
            "cache_path": str(args.cache_path),
        },
        extra={
            "n_rows": int(len(df)),
            "n_unique_sequences": int(len(seqs)),
            "n_clusters": int(n_clusters),
            "failures": int(sum(1 for r in results if r["problems"])),
            "files": written,
            "checks": results,
        },
        command=command,
    )
    write_manifest(output_dir, manifest)

    # ---- 6. summary --------------------------------------------------------
    failures = sum(1 for r in results if r["problems"])
    log("")
    log("=" * 72)
    log(f"clusters={n_clusters}  splits={len(results)}  failures={failures}")
    if failures:
        log("Some checks failed; inspect the messages above before training.")
    else:
        log("All checks passed: no above-threshold protein crosses splits.")
    log("=" * 72)

    log("")
    log("Use with train.py:")
    if args.cross_validation:
        log("  python3 train.py --split_strategy idx --cross_validation \\")
        log(f"      --idx_split_dir {output_dir} --idx_split_prefix {args.file_prefix}")
    else:
        path = output_dir / f"{args.file_prefix}{1:02d}.csv"
        log("  python3 train.py --split_strategy idx \\")
        log(f"      --idx_split_file {path}")

    if args.linkage != "single":
        log("")
        log(f"[warn] linkage='{args.linkage}' does not guarantee that every "
            "above-threshold pair shares a cluster; check max_cross_identity above.")

    return 0 if failures == 0 else 1



def main(argv=None) -> int:
    import sys
    args = build_parser().parse_args(argv)
    return run(args, command=" ".join(sys.argv))


if __name__ == "__main__":
    raise SystemExit(main())
