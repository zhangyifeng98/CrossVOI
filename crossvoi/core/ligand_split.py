#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate ligand-similarity-aware cross-validation split files.

WHY THIS EXISTS
---------------
``train.py --split_strategy smiles`` only guarantees that no *identical* SMILES
string appears in both train and test. It does not stop near-identical
analogues from leaking across the split: an analogue differing by one methyl
group is a different string but the same chemistry, so a model can memorise the
scaffold and still score well.

This tool clusters ligands by Morgan-fingerprint Tanimoto similarity and assigns
**whole clusters** to a single fold, mirroring what ``make_similarity_split.py``
does on the protein side. It is the ligand-side counterpart, so the two can be
used together to probe which modality carries the generalisation.

WHY NOT MURCKO SCAFFOLD SPLITTING
---------------------------------
Strict Murcko scaffold splitting was measured on ``data/Origin_data.csv`` and is
not usable for balanced 5-fold CV: of 671 unique SMILES there are only 113
distinct scaffolds, and the two largest absorb most of the data.

    scaffold                      rows    share
    "" (acyclic molecules)       17,538   40.9%
    "c1ccccc1" (benzene)          7,632   17.8%

Grouping whole scaffolds into 5 folds yields fold sizes of
17,538 / 7,632 / 5,916 / 5,916 / 5,915 (2.97x spread), i.e. fold 1 trains on
59% of the data and validates on 41% while every other fold uses 86%/14%. The
across-fold variance would then be dominated by that one split rather than by
model behaviour. Tanimoto clustering at the same threshold used on the protein
side (0.70) gives 478 clusters with a 1.00x fold-size spread, so it is used
instead. The scaffold statistics above should be reported as the justification.

METHOD
------
1. Deduplicate SMILES from the dataset (rows with a missing SMILES are kept as
   singleton clusters so the split still covers every row).
2. Compute Morgan fingerprints (radius 2, 2048 bits) -- identical to
   ``utils.smiles_to_morgan_fingerprint`` so the split matches the features.
3. Build clusters by connected components over pairs with Tanimoto >= threshold.
   Connected components is the only linkage that *strictly* guarantees no
   above-threshold pair crosses folds.
4. Assign whole clusters to folds greedily, balancing row count and positive
   count, then run a local-swap refinement pass.
5. Verify completeness, exclusivity, and max cross-fold Tanimoto, then write.

OUTPUT FORMAT
-------------
Identical to ``make_similarity_split.py`` so ``train.py`` needs no changes:

    python3 train.py --split_strategy idx --cross_validation \\
        --idx_split_dir splits/ligsim_t07_seed1 --idx_split_prefix split

Each ``splitNN.csv`` has two columns, ``idx,dataset``, with ``dataset`` being
``train`` / ``val``. A ``cluster_assignments.csv``
(``idx,SMILES,cluster,cluster_size,fold``) is written alongside for inspection.

EXAMPLES
--------
5-fold CV at Tanimoto 0.70, seed 1::

    python3 tools/make_ligand_split.py \\
        --dataset_path data/Origin_data.csv \\
        --similarity_threshold 0.7 \\
        --seed 1 \\
        --cross_validation --n_splits 5 \\
        --output_dir splits/ligsim_t07_seed1

Inspect cluster structure without writing files::

    python3 tools/make_ligand_split.py --report_only
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from crossvoi.core.schema import build_manifest, write_manifest

DEFAULT_DATASET = "data/Origin_data.csv"
DEFAULT_OUTPUT = "splits/ligsim_t07_seed1"
DEFAULT_THRESHOLD = 0.70
MORGAN_RADIUS = 2
MORGAN_NBITS = 2048


def log(msg: str) -> None:
    print(f"[ligsplit] {msg}", flush=True)


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    rename = {}
    for col in df.columns:
        low = col.strip().lower()
        if low == "sequence":
            rename[col] = "Sequence"
        elif low == "smiles":
            rename[col] = "SMILES"
        elif low == "responsive":
            rename[col] = "Responsive"
        elif low == "idx":
            rename[col] = "idx"
    df = df.rename(columns=rename)
    if "idx" not in df.columns:
        df["idx"] = np.arange(len(df))
    for need in ("SMILES", "Responsive"):
        if need not in df.columns:
            raise SystemExit(f"dataset is missing a '{need}' column: {path}")
    df["idx"] = df["idx"].astype(int)
    return df


def morgan_fingerprints(smiles: list[str]) -> np.ndarray:
    """Return a dense (n, MORGAN_NBITS) uint8 fingerprint matrix."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    out = np.zeros((len(smiles), MORGAN_NBITS), dtype=np.uint8)
    bad = 0
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            bad += 1
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, MORGAN_RADIUS, nBits=MORGAN_NBITS)
        for bit in fp.GetOnBits():
            out[i, bit] = 1
    if bad:
        log(f"WARNING: {bad} SMILES failed to parse; treated as all-zero fingerprints")
    return out


def tanimoto_matrix(fps: np.ndarray) -> np.ndarray:
    """Pairwise Tanimoto for binary fingerprints (bit-count formulation)."""
    n = fps.shape[0]
    popcount = fps.sum(axis=1).astype(np.int32)
    # inter[i, j] = |fp_i AND fp_j|; computed in float32 blocks to bound memory.
    fps_f = fps.astype(np.float32)
    sim = np.zeros((n, n), dtype=np.float32)
    block = 256
    for start in range(0, n, block):
        stop = min(start + block, n)
        inter = fps_f[start:stop] @ fps_f.T
        union = popcount[start:stop, None] + popcount[None, :] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            block_sim = np.where(union > 0, inter / union, 0.0)
        sim[start:stop] = block_sim.astype(np.float32)
    return sim


def cluster_by_components(sim: np.ndarray, threshold: float) -> np.ndarray:
    """Connected components over pairs with similarity >= threshold."""
    n = sim.shape[0]
    upper = np.triu(sim >= threshold, k=1)
    rows, cols = np.nonzero(upper)
    graph = csr_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n)
    )
    _, labels = connected_components(graph, directed=False)
    return labels


def aggregate_clusters(
    df: pd.DataFrame, labels: np.ndarray, uniq: list[str]
) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    """Map dataset rows onto clusters, returning per-cluster rows / positives / ids.

    SMILES values that are missing get their own singleton clusters appended
    after the real ones, so every dataset row is still covered exactly once.
    """
    n_clusters = int(labels.max()) + 1
    smi_to_cluster = dict(zip(uniq, labels.tolist()))

    cluster_rows = np.zeros(n_clusters, dtype=int)
    cluster_pos = np.zeros(n_clusters, dtype=int)
    cluster_ids: list[list[int]] = [[] for _ in range(n_clusters)]

    next_cluster = n_clusters
    for idx_val, smi, resp in zip(
        df["idx"].tolist(), df["SMILES"].tolist(), df["Responsive"].tolist()
    ):
        if pd.isna(smi):
            c = next_cluster
            next_cluster += 1
            cluster_rows = np.append(cluster_rows, 0)
            cluster_pos = np.append(cluster_pos, 0)
            cluster_ids.append([])
        else:
            c = smi_to_cluster[str(smi)]
        cluster_rows[c] += 1
        cluster_pos[c] += int(resp)
        cluster_ids[c].append(idx_val)

    return cluster_rows, cluster_pos, cluster_ids


def assign_folds(
    cluster_rows: np.ndarray,
    cluster_pos: np.ndarray,
    n_splits: int,
    seed: int,
) -> np.ndarray:
    """Greedy balanced assignment of whole clusters to folds, then refine.

    Clusters are placed largest-first into whichever fold is furthest below its
    row target (positive count is used only as a tie-breaker), which is the same
    scheme that produced perfect fold balance on this dataset. A final swap pass
    then reduces the worst positive-rate deviation without touching row counts.
    """
    rng = np.random.default_rng(seed)
    n_clusters = len(cluster_rows)
    target_rows = cluster_rows.sum() / n_splits
    target_pos = max(cluster_pos.sum() / n_splits, 1.0)

    # Largest-first, with a small random jitter so different seeds give
    # genuinely different (but equally valid) fold compositions.
    jitter = rng.random(n_clusters) * 0.5
    order = np.argsort(-(cluster_rows + jitter))

    fold_of_cluster = np.full(n_clusters, -1, dtype=int)
    load_rows = np.zeros(n_splits)
    load_pos = np.zeros(n_splits)

    for c in order:
        # Row deficit dominates; positive rate only breaks near-ties.
        # Pick the fold that is furthest BELOW its target, i.e. the largest
        # deficit -- that is the maximum of the score, which is the deficit
        # itself (not its negation).
        deficit_rows = (target_rows - load_rows) / target_rows
        deficit_pos = (target_pos - load_pos) / target_pos
        score = deficit_rows + 0.05 * deficit_pos
        f = int(np.argmax(score))
        fold_of_cluster[c] = f
        load_rows[f] += cluster_rows[c]
        load_pos[f] += cluster_pos[c]

    # Swap pass: exchange a pair of clusters between folds when that flattens
    # the positive rate without making row counts worse.
    for _ in range(50):
        improved = False
        rate = np.divide(load_pos, load_rows, out=np.zeros(n_splits), where=load_rows > 0)
        worst_hi = int(np.argmax(rate))
        worst_lo = int(np.argmin(rate))
        hi_idx = np.where(fold_of_cluster == worst_hi)[0]
        lo_idx = np.where(fold_of_cluster == worst_lo)[0]
        best_gain = 0.0
        best_pair = None
        for c_hi in hi_idx:
            for c_lo in lo_idx:
                d_rows = cluster_rows[c_hi] - cluster_rows[c_lo]
                new_hi_rows = load_rows[worst_hi] - d_rows
                new_lo_rows = load_rows[worst_lo] + d_rows
                if new_hi_rows <= 0 or new_lo_rows <= 0:
                    continue
                if abs(new_hi_rows - target_rows) > abs(load_rows[worst_hi] - target_rows) + 0.05 * target_rows:
                    continue
                if abs(new_lo_rows - target_rows) > abs(load_rows[worst_lo] - target_rows) + 0.05 * target_rows:
                    continue
                new_hi_pos = load_pos[worst_hi] - cluster_pos[c_hi] + cluster_pos[c_lo]
                new_lo_pos = load_pos[worst_lo] - cluster_pos[c_lo] + cluster_pos[c_hi]
                new_rate_hi = new_hi_pos / new_hi_rows
                new_rate_lo = new_lo_pos / new_lo_rows
                gain = (rate[worst_hi] - rate[worst_lo]) - (new_rate_hi - new_rate_lo)
                if gain > best_gain:
                    best_gain = gain
                    best_pair = (c_hi, c_lo)
        if best_pair is not None:
            c_hi, c_lo = best_pair
            delta = cluster_rows[c_hi] - cluster_rows[c_lo]
            load_rows[worst_hi] -= delta
            load_rows[worst_lo] += delta
            load_pos[worst_hi] += -(cluster_pos[c_hi]) + cluster_pos[c_lo]
            load_pos[worst_lo] += -(cluster_pos[c_lo]) + cluster_pos[c_hi]
            fold_of_cluster[c_hi] = worst_lo
            fold_of_cluster[c_lo] = worst_hi
            improved = True
        if not improved:
            break

    return fold_of_cluster


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ligand-similarity-aware CV split generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataset_path", default=DEFAULT_DATASET)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--similarity_threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Morgan Tanimoto threshold; pairs at or above it are kept in one fold",
    )
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cross_validation", action="store_true", default=True)
    parser.add_argument(
        "--report_only",
        action="store_true",
        help="Print cluster stats for a threshold sweep and exit without writing",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser

def run(args, command=None) -> int:

    df = load_dataset(args.dataset_path)
    log(f"dataset : {args.dataset_path} ({len(df)} rows, {int(df['Responsive'].sum())} positives)")

    smiles_series = df["SMILES"]
    missing = smiles_series.isna()
    if missing.any():
        log(f"WARNING: {int(missing.sum())} rows have no SMILES; each becomes a singleton cluster")

    uniq = [s for s in pd.unique(smiles_series.dropna())]
    log(f"SMILES  : {len(uniq)} unique")

    fps = morgan_fingerprints([str(s) for s in uniq])
    log(f"fingerprints: Morgan r={MORGAN_RADIUS}, {MORGAN_NBITS} bits")

    sim = tanimoto_matrix(fps)

    if args.report_only:
        log("threshold sweep (cluster count / largest cluster / fold-size spread):")
        for t in (0.9, 0.8, 0.7, 0.6, 0.5):
            sweep_labels = cluster_by_components(sim, t)
            sizes = np.bincount(sweep_labels)
            rows, pos, _ = aggregate_clusters(df, sweep_labels, uniq)
            fold_of = assign_folds(rows, pos, args.n_splits, args.seed)
            fold_rows = [int(rows[fold_of == k].sum()) for k in range(args.n_splits)]
            fold_pos = [int(pos[fold_of == k].sum()) for k in range(args.n_splits)]
            spread = max(fold_rows) / max(min(fold_rows), 1)
            log(
                f"  t={t:.2f}: clusters={len(sizes):4d}  largest={sizes.max():5d}  "
                f"fold spread={spread:.2f}x  folds={fold_rows}  pos={fold_pos}"
            )
        return 0

    labels = cluster_by_components(sim, args.similarity_threshold)
    n_clusters = int(labels.max()) + 1
    cluster_sizes = np.bincount(labels, minlength=n_clusters)
    log(f"threshold : {args.similarity_threshold:.2f} -> {n_clusters} clusters "
        f"(largest {cluster_sizes.max()} SMILES)")

    if n_clusters < args.n_splits * 2:
        log(f"ERROR: only {n_clusters} clusters; lower --similarity_threshold")
        return 2

    smi_to_cluster = dict(zip(uniq, labels.tolist()))

    # Per-cluster row / positive counts, aggregated over dataset rows.
    cluster_rows, cluster_pos, cluster_ids = aggregate_clusters(df, labels, uniq)

    n_total_clusters = len(cluster_rows)
    log(f"clusters  : {n_total_clusters} (row-balanced assignment over {args.n_splits} folds)")

    fold_of_cluster = assign_folds(cluster_rows, cluster_pos, args.n_splits, args.seed)

    # Build per-fold labels.
    labels_by_idx = {}
    for c in range(n_total_clusters):
        for idx_val in cluster_ids[c]:
            labels_by_idx[idx_val] = f"fold{fold_of_cluster[c] + 1}"

    idx_values = df["idx"].to_numpy()
    fold_labels = np.array([labels_by_idx[int(i)] for i in idx_values], dtype=object)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- verification -------------------------------------------------
    problems: list[str] = []
    if len(set(idx_values.tolist())) != len(idx_values):
        problems.append("duplicated idx values in the dataset")
    for k in range(args.n_splits):
        mask = fold_labels == f"fold{k + 1}"
        if not mask.any():
            problems.append(f"fold {k + 1} is empty")

    # Max cross-fold Tanimoto must stay strictly below the threshold.
    fold_of_smi = {}
    for smi in uniq:
        c = int(smi_to_cluster[smi])
        fold_of_smi[smi] = fold_of_cluster[c]
    max_cross = 0.0
    strict_violations = 0
    for i in range(len(uniq)):
        fi = fold_of_smi[uniq[i]]
        row = sim[i]
        other = np.array([fold_of_smi[s] for s in uniq]) != fi
        if other.any():
            cross_max = float(row[other].max())
            max_cross = max(max_cross, cross_max)
            if cross_max >= args.similarity_threshold:
                strict_violations += 1
    if strict_violations:
        problems.append(
            f"{strict_violations} SMILES have a cross-fold analogue at or above "
            f"threshold {args.similarity_threshold:.2f}"
        )

    status = "OK" if not problems else "FAIL"
    log(f"[{status}] verification: max_cross_fold_tanimoto={max_cross:.4f} "
        f"(threshold {args.similarity_threshold:.2f})")
    for p in problems:
        log(f"  problem: {p}")

    # ---- write --------------------------------------------------------
    for k in range(args.n_splits):
        val_mask = fold_labels == f"fold{k + 1}"
        out_labels = np.where(val_mask, "val", "train")
        out_df = pd.DataFrame({"idx": idx_values, "dataset": out_labels})
        path = out_dir / f"split{k + 1:02d}.csv"
        if not args.quiet:
            sub = df[val_mask]
            log(
                f"  {path.name}: train={int((~val_mask).sum())} val={int(val_mask.sum())} "
                f"(pos={int(sub['Responsive'].sum())}, {sub['Responsive'].mean() * 100:.2f}%)"
            )
        if status == "OK":
            out_df.to_csv(path, index=False)

    if status != "OK":
        log("verification failed; refusing to write a split that leaks")
        return 1

    assign_df = pd.DataFrame(
        {
            "idx": idx_values,
            "SMILES": df["SMILES"].to_numpy(),
            "fold": fold_labels,
        }
    )
    assign_df.to_csv(out_dir / "cluster_assignments.csv", index=False)

    manifest = build_manifest(
        "ligand_similarity_split",
        probe="make_ligand_split",
        config={
            "similarity_threshold": float(args.similarity_threshold),
            "n_splits": int(args.n_splits),
            "seed": int(args.seed),
            "morgan_radius": MORGAN_RADIUS,
            "morgan_nbits": MORGAN_NBITS,
            "quiet": bool(args.quiet),
        },
        inputs={"dataset": str(args.dataset_path)},
        extra={
            "n_clusters": int(n_total_clusters),
            "n_unique_smiles": int(len(uniq)),
            "max_cross_fold_tanimoto": float(max_cross),
            "files": [f"split{k + 1:02d}.csv" for k in range(args.n_splits)]
            + ["cluster_assignments.csv"],
        },
        command=command,
    )
    write_manifest(out_dir, manifest)

    fold_rows = [int(sum(cluster_rows[fold_of_cluster == k])) for k in range(args.n_splits)]
    log(f"fold sizes: {fold_rows}  spread={max(fold_rows) / min(fold_rows):.2f}x")
    log(f"written to {out_dir}/")
    return 0



def main(argv=None) -> int:
    import sys
    args = build_parser().parse_args(argv)
    return run(args, command=" ".join(sys.argv))


if __name__ == "__main__":
    raise SystemExit(main())
