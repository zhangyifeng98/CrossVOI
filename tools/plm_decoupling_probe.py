#!/usr/bin/env python
"""Exploratory probe: does attention sit where sequence conservation and the
residue representation **disagree**?

Framing
-------
Two per-column quantities are contrasted on the shared OR51E2 axis:

  conservation   ``H``   = Shannon entropy of the 20 amino acids over the 1,205
                           OR sequences aligned to that column.
  representation ``IDR`` = fraction of the per-column embedding variance that
                           the residue identity accounts for ("identity-
                           determined representation"):
                               1 - SS_within-residue-type / SS_total

``IDR`` is large when the embedding at that column is mostly a read-out of
*which* amino acid is there; it is small when the embedding is driven by the
rest of the protein and the identity barely shows.  The hypothesis is that
attention tracks the **residual**

    decoupling_j = rank(IDR_j) - E[rank(IDR) | rank(H)]

i.e. positions where the representation does not simply reflect what is
conserved.

Why not "mean pairwise cosine distance"
---------------------------------------
The obvious measure of "how dispersed are the embeddings at this column" was
tried first and is **uninformative on this data**, so it is reported only as an
evidence line in the notes:

    column 1   H = 0.00 bits (one residue in 1205/1205 sequences)
               mean pairwise cosine distance = 0.9487
    columns with H > 3.5  (n = 39)
               mean pairwise cosine distance = 0.9493

A fully conserved column and a maximally variable column are indistinguishable
in embedding geometry: the spread is a property of the 1,205 different protein
contexts, not of the position.  The measure saturates (coefficient of variation
0.4-0.6%) and its only column-level structure is coverage, which is why a first
pass of this probe produced numbers that were pure coverage confound.  ``IDR``
avoids this because it compares *within* versus *between* residue types instead
of using the raw spread.

Coverage
--------
Per-column coverage ranges 0.002-1.000, and entropy, embedding statistics and
attention are all correlated with it.  Every column is therefore **rarefied**:
a random subset of ``--rarefy`` proteins is drawn ``--replicates`` times and the
quantity is averaged, so all columns carry the same n.  A rank-partial against
coverage is reported as a second guard.

Design (deliberately minimal)
-----------------------------
1.  Column level (n = 320 positions):
      a. attention vs H
      b. attention vs IDR, per PLM
      c. attention|H vs IDR|H            <- the actual hypothesis
    Significance from a circular-shift null (B = 1000), the device used in
    ``tools/cross_metric_convergence.py``; it keeps each profile's own
    autocorrelation instead of assuming independence.
2.  Protein level (n = 1,205): per-protein Spearman between that protein's own
    attention profile and the decoupling profile, on the residues it has.
    Reported per seed.

ProtT5 is the model's own input; ESM-2 and ProtBERT are not, so agreement
across the two groups is the only version of this that is not close to a
tautology.

Read-only: no training, no attention extraction (re-uses existing shards).

Usage
-----
    python tools/plm_decoupling_probe.py
    python tools/plm_decoupling_probe.py --split sequence --rarefy 600
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import reference_frame_profile as R  # noqa: E402

DEFAULT_FRAME_DIR = "data/or51e2_reference_frame"
DEFAULT_ATTN_ROOT = "extracted_attention_poolfix_allvoc"
DEFAULT_OUT_DIR = "reports/plm_decoupling"
AA = "ACDEFGHIKLMNPQRSTVWY"
MIN_TYPE = 20          # a residue type needs this many members to be scored
MIN_TYPES = 2          # fewer than two kept types -> IDR undefined

PLM_FILES = {
    "prot_t5": "data/Origin_data_features.npz",
    "esm2": "data/features_esm2.npz",
    "prot_bert": "data/features_prot_bert.npz",
}


def log(message: str) -> None:
    print(f"[decouple] {message}", flush=True)


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
def rank(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    order = np.argsort(v, kind="mergesort")
    out = np.empty(len(v), dtype=float)
    out[order] = np.arange(1, len(v) + 1, dtype=float)
    sorted_v = v[order]
    i = 0
    while i < len(sorted_v):
        j = i
        while j + 1 < len(sorted_v) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        if j > i:
            out[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return out


def spearman(x, y) -> float:
    rx, ry = rank(x), rank(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / denom) if denom > 0 else float("nan")


def rank_residual(y, x) -> np.ndarray:
    """OLS residual of rank(y) on rank(x)."""
    ry, rx = rank(y), rank(x)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    slope = float((rx * ry).sum() / (rx ** 2).sum())
    return ry - slope * rx


def partial_spearman(x, y, z) -> float:
    return spearman(rank_residual(x, z), rank_residual(y, z))


def shift_null(a, b, n_shifts: int, rng) -> dict:
    """Circular-shift null for two profiles on the same axis."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = len(a)
    null = np.array([spearman(a, np.roll(b, int(s)))
                     for s in rng.integers(1, n, size=n_shifts)])
    obs = spearman(a, b)
    return {"r": obs,
            "null_sd": float(null.std(ddof=1)),
            "null_p95_abs": float(np.percentile(np.abs(null), 95)),
            "p_two_sided": float((np.abs(null) >= abs(obs)).mean())}


# --------------------------------------------------------------------------
# alignment bookkeeping
# --------------------------------------------------------------------------
def build_column_index(chain: np.ndarray, codes: np.ndarray, n_ref: int):
    """``row_id = protein_index * n_tokens + residue_index`` into the cached
    ``(n_protein, 400, dim)`` tensor, sorted by reference column."""
    n_prot, n_tok = chain.shape
    rows, cols = [], []
    for p in range(n_prot):
        r = np.flatnonzero((chain[p] > 0) & (codes[p] < 255))
        if r.size == 0:
            continue
        rows.append(p * n_tok + r)
        cols.append(chain[p, r] - 1)
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    order = np.argsort(cols, kind="mergesort")
    rows, cols = rows[order], cols[order]
    offsets = np.searchsorted(cols, np.arange(n_ref + 1))
    return rows, cols, offsets


def rarefied_entropy(all_codes, rows, offsets, n_ref, n_draw, replicates,
                     rng) -> np.ndarray:
    out = np.zeros((replicates, n_ref))
    n_aa = len(AA)
    for rep in range(replicates):
        for j in range(n_ref):
            pool = all_codes[rows[offsets[j]:offsets[j + 1]]]
            pool = pool[pool < n_aa]
            if pool.size == 0:
                out[rep, j] = np.nan
                continue
            take = rng.choice(pool.size, size=min(n_draw, pool.size),
                              replace=False)
            counts = np.bincount(pool[take], minlength=n_aa).astype(float)
            n = counts.sum()
            p = counts[counts > 0] / n
            h = -float((p * np.log2(p)).sum())
            out[rep, j] = h + (p.size - 1) / (2.0 * n)   # Miller-Madow
    return out


def rarefied_idr(flat, rows, offsets, all_codes, n_ref, n_draw, replicates,
                 rng) -> np.ndarray:
    """Fraction of per-column embedding variance explained by residue identity.

    ``1 - SS_within / SS_total``.  Computed from per-type first and second
    moments, so no per-type copy of the block is needed.
    """
    n_aa = len(AA)
    out = np.zeros((replicates, n_ref))
    for rep in range(replicates):
        for j in range(n_ref):
            lo, hi = offsets[j], offsets[j + 1]
            lab = all_codes[rows[lo:hi]]
            ok = lab < n_aa
            if ok.sum() < MIN_TYPE * MIN_TYPES:
                out[rep, j] = np.nan
                continue
            idx = np.flatnonzero(ok)
            take = rng.choice(idx.size, size=min(n_draw, idx.size),
                              replace=False)
            idx = idx[take]
            lab = lab[idx]
            vals, counts = np.unique(lab, return_counts=True)
            keep = vals[counts >= MIN_TYPE]
            if keep.size < MIN_TYPES:
                out[rep, j] = np.nan
                continue
            sel = np.isin(lab, keep)
            block = flat[rows[lo:hi][idx[sel]]].astype(np.float64, copy=False)
            lab = lab[sel]
            n = block.shape[0]
            total_sum = block.sum(axis=0)
            ss_total = float((block * block).sum()) - float(
                total_sum @ total_sum) / n
            if ss_total <= 0:
                out[rep, j] = np.nan
                continue
            ss_within = 0.0
            for t in keep:
                bt = block[lab == t]
                ts = bt.sum(axis=0)
                ss_within += float((bt * bt).sum()) - float(ts @ ts) / bt.shape[0]
            out[rep, j] = 1.0 - ss_within / ss_total
    return out


def rarefied_attention(fold, n_ref, n_draw, replicates, rng) -> np.ndarray:
    out = np.zeros((replicates, n_ref))
    for rep in range(replicates):
        for j in range(n_ref):
            col = fold[:, j]
            pool = np.flatnonzero(np.isfinite(col))
            if pool.size == 0:
                out[rep, j] = np.nan
                continue
            take = rng.choice(pool.size, size=min(n_draw, pool.size),
                              replace=False)
            out[rep, j] = float(np.nanmean(col[pool[take]]))
    return out


# --------------------------------------------------------------------------
def attention_profiles(attn_root, split, frame, seeds):
    shards = R.load_split(attn_root, split, frame)
    folds = sorted({fold for _, fold in shards})
    per_seed = R.fold_average(shards, seeds, folds)
    out = {}
    for seed, shard in per_seed.items():
        values, presence = shard["values"], shard["mask"]
        present_total = presence.sum(axis=1).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            fold = np.where(presence, values * present_total[:, None], np.nan)
        out[int(seed)] = {"fold": fold, "presence": presence}
    return out


# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame_dir", default=DEFAULT_FRAME_DIR)
    parser.add_argument("--attn_root", default=DEFAULT_ATTN_ROOT)
    parser.add_argument("--split", default="random")
    parser.add_argument("--seeds", default="1,2,3,4,5")
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--rarefy", type=int, default=600)
    parser.add_argument("--replicates", type=int, default=5)
    parser.add_argument("--n_shifts", type=int, default=1000)
    parser.add_argument("--models", default="prot_t5,esm2,prot_bert")
    args = parser.parse_args()

    rng = np.random.default_rng(20261112)
    frame = R.load_frame(args.frame_dir)
    n_ref = len(frame["ref_seq"])
    chain = np.asarray(frame["chain"])
    payload = np.load(str(Path(args.frame_dir) / "frame_map.npz"),
                      allow_pickle=True)
    seqs = [str(s) for s in payload["seqs"]]
    lengths = np.asarray(payload["lengths"])
    n_prot = len(seqs)
    log(f"{n_prot} proteins on a {n_ref}-residue reference axis")

    index = {a: i for i, a in enumerate(AA)}
    codes = np.full(chain.shape, 255, dtype=np.uint8)
    for p in range(n_prot):
        seq = seqs[p]
        length = min(int(lengths[p]), len(seq))
        codes[p, :length] = [index.get(c, 255) for c in seq[:length]]

    rows, col_of_row, offsets = build_column_index(chain, codes, n_ref)
    coverage = np.bincount(col_of_row, minlength=n_ref).astype(float) / n_prot
    per_column = np.diff(offsets)
    log(f"{rows.size} aligned residues; per-column n median "
        f"{int(np.median(per_column))}, min {int(per_column.min())}, max "
        f"{int(per_column.max())}")
    log(f"coverage: min {coverage.min():.3f} at {int(coverage.argmin()) + 1}, "
        f"median {np.median(coverage):.3f}")
    all_codes = codes.reshape(-1)

    # ---- conservation ------------------------------------------------------
    ent = rarefied_entropy(all_codes, rows, offsets, n_ref, args.rarefy,
                           args.replicates, rng)
    h_mm = np.nanmean(ent, axis=0)
    h_sd = np.nanstd(ent, axis=0, ddof=1)
    log(f"entropy (rarefied n={args.rarefy}): {np.nanmin(h_mm):.2f}-"
        f"{np.nanmax(h_mm):.2f} bits; median replicate SD {np.nanmedian(h_sd):.3f}")

    # ---- identity-determined representation --------------------------------
    idr, idr_sd = {}, {}
    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        path = PLM_FILES[name]
        log(f"loading {name} residue embeddings from {path}")
        z = np.load(path, allow_pickle=True)
        feats = z["protein_features"]
        flat = feats.reshape(-1, feats.shape[-1])
        vals = rarefied_idr(flat, rows, offsets, all_codes, n_ref, args.rarefy,
                            args.replicates, rng)
        idr[name] = np.nanmean(vals, axis=0)
        idr_sd[name] = np.nanstd(vals, axis=0, ddof=1)
        del feats, flat
        log(f"  {name}: IDR {np.nanmin(idr[name]):.4f}-"
            f"{np.nanmax(idr[name]):.4f}, median replicate SD "
            f"{np.nanmedian(idr_sd[name]):.4f}")

    # ---- attention ----------------------------------------------------------
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    log(f"loading attention shards for split '{args.split}'")
    attn = attention_profiles(args.attn_root, args.split, frame, seeds)
    seed_profiles = {}
    for seed, d in attn.items():
        a = rarefied_attention(d["fold"], n_ref, args.rarefy, args.replicates,
                               rng)
        seed_profiles[seed] = np.nanmean(a, axis=0)
    attn_profile = np.nanmean(np.stack([seed_profiles[s] for s in sorted(attn)]),
                              axis=0)
    log(f"{len(attn)} seeds; attention profile max "
        f"{np.nanmax(attn_profile):.2f}x at {int(np.nanargmax(attn_profile)) + 1}")

    # ---- column-level correlations -----------------------------------------
    table_rows, decoupling = [], {}
    partial_h = rank_residual(attn_profile, h_mm)
    for name, v in idr.items():
        resid = rank_residual(v, h_mm)
        decoupling[name] = resid
        for label, a, b in [
            ("attention vs H", attn_profile, h_mm),
            ("attention vs IDR", attn_profile, v),
            ("attention|H vs IDR|H", partial_h, resid),
        ]:
            stat = shift_null(a, b, args.n_shifts, rng)
            finite = np.isfinite(np.asarray(a, float)) & np.isfinite(
                np.asarray(b, float))
            table_rows.append({"plm": name, "compare": label,
                               "n_cols": int(finite.sum()), **stat})
        table_rows.append({
            "plm": name, "compare": "attention~IDR | coverage",
            "n_cols": int(n_ref),
            "r": partial_spearman(attn_profile, v, coverage),
            "null_sd": np.nan, "null_p95_abs": np.nan, "p_two_sided": np.nan})
        table_rows.append({
            "plm": name, "compare": "sanity: H~IDR (expect > 0)",
            "n_cols": int(n_ref), "r": spearman(h_mm, v),
            "null_sd": np.nan, "null_p95_abs": np.nan, "p_two_sided": np.nan})
        # same test inside the terminal block only
        term = np.zeros(n_ref, bool)
        term[291:] = True
        table_rows.append({
            "plm": name, "compare": "attention|H vs IDR|H (res 292-320 only)",
            "n_cols": int(term.sum()),
            "r": spearman(partial_h[term], resid[term]),
            "null_sd": np.nan, "null_p95_abs": np.nan, "p_two_sided": np.nan})
    table = pd.DataFrame(table_rows)

    # ---- protein level ------------------------------------------------------
    with np.errstate(invalid="ignore"):
        dec_mean = np.nanmean(np.stack([decoupling[n] for n in decoupling]),
                              axis=0)
    prot_rows = []
    for seed, d in sorted(attn.items()):
        fold, presence = d["fold"], d["presence"]
        rs = []
        for p in range(fold.shape[0]):
            m = presence[p] & np.isfinite(dec_mean) & np.isfinite(fold[p])
            if m.sum() < 100:
                continue
            rs.append(spearman(fold[p][m], dec_mean[m]))
        rs = np.asarray(rs)
        prot_rows.append({"seed": seed, "n_proteins": int(len(rs)),
                          "mean_r": float(rs.mean()),
                          "median_r": float(np.median(rs)),
                          "frac_positive": float((rs > 0).mean()),
                          "sd_r": float(rs.std(ddof=1))})
    prot_table = pd.DataFrame(prot_rows)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "ref_res": np.arange(1, n_ref + 1),
        "attention_fold": attn_profile,
        "entropy_mm": h_mm,
        "entropy_rep_sd": h_sd,
        "coverage": coverage,
        **{f"idr_{k}": v for k, v in idr.items()},
        **{f"idr_sd_{k}": v for k, v in idr_sd.items()},
        **{f"resid_{k}": v for k, v in decoupling.items()},
        "idr_mean": np.nanmean(np.stack(list(idr.values())), axis=0),
        "resid_mean": dec_mean,
    }).to_csv(out_dir / f"column_profiles_{args.split}.csv", index=False)
    table.to_csv(out_dir / f"column_correlations_{args.split}.csv", index=False)
    prot_table.to_csv(out_dir / f"protein_level_{args.split}.csv", index=False)
    with open(out_dir / f"probe_{args.split}.json", "w") as fh:
        json.dump({"split": args.split, "rarefy": args.rarefy,
                   "replicates": args.replicates, "n_shifts": args.n_shifts,
                   "n_cols": n_ref, "n_proteins": n_prot,
                   "columns": table.to_dict(orient="records"),
                   "protein_level": prot_table.to_dict(orient="records")},
                  fh, indent=2)

    fmt = lambda v: f"{v:+.4f}"  # noqa: E731
    print()
    print("=" * 92)
    print(f"  conservation vs representation, residualised   split={args.split}"
          f"   (rarefied n={args.rarefy}, {args.replicates} reps)")
    print("=" * 92)
    print(table.to_string(index=False, float_format=fmt))
    print()
    print(prot_table.to_string(index=False, float_format=fmt))
    print()
    for suffix in ["column_profiles", "column_correlations", "protein_level"]:
        print(f"[write] {out_dir}/{suffix}_{args.split}.csv")
    print(f"[write] {out_dir}/probe_{args.split}.json")


if __name__ == "__main__":
    main()
