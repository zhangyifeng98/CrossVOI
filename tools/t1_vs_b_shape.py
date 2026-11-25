#!/usr/bin/env python3
"""T1 (0/0/2) vs B (2/2/2): shape of the residue-importance profile.

Zero-cost, CPU-only.  Reads the extracted attention shards, never a GPU.

Background
----------
Cross-fold replication is *structurally impossible* here: every protein appears
in exactly one validation fold (fold-count check: 547 proteins, all count 1).
So no cross-model "reproducibility" claim is made.  Everything below is PAIRED
on the same proteins and the identical fold split (the two ``folds.json`` files
are byte-identical), which makes a paired comparison legitimate.

What is measured
----------------
S1  flatness / locality of the residue-importance profile
S2  how much of the profile is a generic positional prior (per-protein R^2)
S3  agreement between B and T1 profiles, with an across-model noise floor
    derived from B seed1 vs B seed2..5

Read this before interpreting any number
----------------------------------------
* ``entropy`` / ``gini`` / ``top5`` / ``max_over_med`` are **temperature
  sensitive**.  ``CrossAttentionLayer.forward`` ends with ``norm(query + ...)``,
  so LayerNorm absorbs the overall logit scale and the softmax temperature is a
  free parameter that drifts during training.  These four numbers are shape
  *descriptions*; they are NOT evidence that T1 is "more focused" than B.
  See ``tools/t1_vs_b_temperature.py``.
* Every per-region claim must be reported with the prior removed as well.
  See ``tools/t1_vs_b_residual.py``.

Usage
-----
    python tools/t1_vs_b_shape.py                       # defaults match the report
    python tools/t1_vs_b_shape.py --n-boot 10000
    python tools/t1_vs_b_shape.py --out reports/t1_vs_b/shape.json

Inputs (must already exist)
---------------------------
    <prefix-b>/<kind>_<voc>/*.npz    attention shards of the baseline (seeds 1..5)
    <prefix-t1>/<kind>_<voc>/*.npz   attention shards of T1 (seed 1)

Output
------
    <out>  JSON with the pooled priors, localisation stats, per-protein R^2,
           the B-vs-T1 agreement and the seed-to-seed noise floor.

Cost: < 1 min on CPU, ~0.3 GB RAM.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import numpy as np

NB_DEFAULT = 20
KIND_DEFAULT = "ligand_cross"
VOC_DEFAULT = "positive"
PREFIX_B_DEFAULT = "extracted_attention_poolfix"
PREFIX_T1_DEFAULT = "extracted_attention_t1"
MIN_LEN_DEFAULT = 60
N_BOOT_DEFAULT = 4000


# --------------------------------------------------------------- primitives
def pearson(a, b):
    a = np.asarray(a, float) - np.mean(a)
    b = np.asarray(b, float) - np.mean(b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b) / (na * nb) if na > 1e-12 and nb > 1e-12 else np.nan


def spearman(a, b):
    def rank(x):
        x = np.asarray(x, float)
        o = np.argsort(x, kind="mergesort")
        r = np.empty(len(x))
        r[o] = np.arange(len(x))
        xs = x[o]
        i = 0
        while i < len(xs):                      # average ties
            j = i
            while j + 1 < len(xs) and xs[j + 1] == xs[i]:
                j += 1
            if j > i:
                r[o[i:j + 1]] = (i + j) / 2.0
            i = j + 1
        return r

    return pearson(rank(a), rank(b))


def relpos(x, nb=NB_DEFAULT):
    """Resample a residue-level profile onto ``nb`` equal relative-position bins."""
    x = np.asarray(x, float)
    L = x.size
    idx = np.minimum((np.arange(L) * nb) // L, nb - 1)
    out = np.bincount(idx, weights=x, minlength=nb).astype(float)
    return out / out.sum() if out.sum() > 0 else out


def broadcast_prior(prior, L, nb=NB_DEFAULT):
    """Broadcast an ``nb``-bin relative profile back to length ``L`` (nearest bin)."""
    idx = np.minimum((np.arange(L) * nb) // L, nb - 1)
    return np.asarray(prior, float)[idx]


def load(prefix, kind, voc, min_len, seed=None):
    """protein_idx -> {(seed, fold): residue-level profile}."""
    acc = {}
    pattern = os.path.join(prefix, f"{kind}_{voc}", "*.npz")
    for path in sorted(glob.glob(pattern)):
        z = np.load(path, allow_pickle=True)
        meta = json.loads(str(z["meta_json"]))
        if seed is not None and int(meta["seed"]) != seed:
            continue
        key = (int(meta["seed"]), int(meta["fold"]))
        attn = z["attn"]
        for r, pid in enumerate(z["protein_idx"]):
            L = int(z["length"][r])
            if L < min_len:
                continue
            row = np.asarray(attn[r], float)
            vec = row[:L] if row.ndim == 1 else (
                row.mean(axis=0)[:L] if row.shape[0] > 1 else row[0][:L])
            acc.setdefault(int(pid), {})[key] = vec
    if not acc:
        raise SystemExit(f"[error] no shards matched {pattern}")
    return acc


def localisation(profiles):
    """Mean profile shape statistics over ``{pid: {key: vec}}``."""
    ent, gini, top5, ratio = [], [], [], []
    for d in profiles.values():
        for v in d.values():
            q = np.asarray(v, float)
            q = q / q.sum()
            L = q.size
            ent.append(-float((q * np.log(q + 1e-30)).sum()) / math.log(L))
            s = np.sort(q)
            n = s.size
            gini.append(float((2 * np.arange(1, n + 1) - n - 1) @ s) / n)
            k = max(1, int(round(0.05 * n)))
            top5.append(float(s[-k:].sum()))
            ratio.append(float(q.max() / (np.median(q) + 1e-30)))
    return dict(entropy=float(np.mean(ent)), gini=float(np.mean(gini)),
                top5=float(np.mean(top5)), max_over_med=float(np.median(ratio)))


def boot(d, n=N_BOOT_DEFAULT, seed=0):
    """Mean with a percentile bootstrap CI over the given per-item values."""
    d = np.asarray([x for x in d if np.isfinite(x)], float)
    if d.size < 10:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, d.size, size=(n, d.size))].mean(axis=1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ------------------------------------------------------------------- driver
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="B (2/2/2) vs T1 (0/0/2) attention-profile shape, paired on shared proteins.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--prefix-b", default=PREFIX_B_DEFAULT,
                    help="Attention shard root of the baseline (B, seeds 1..5).")
    ap.add_argument("--prefix-t1", default=PREFIX_T1_DEFAULT,
                    help="Attention shard root of T1 (0/0/2 cross-only).")
    ap.add_argument("--kind", default=KIND_DEFAULT,
                    help="Attention kind sub-directory prefix (see tools/extract_multi_attention.py).")
    ap.add_argument("--voc", default=VOC_DEFAULT, choices=["positive", "negative", "all"],
                    help="Which ligands define a protein's profile.")
    ap.add_argument("--nb", type=int, default=NB_DEFAULT,
                    help="Number of relative-position bins for the positional prior.")
    ap.add_argument("--min-len", type=int, default=MIN_LEN_DEFAULT,
                    help="Skip proteins shorter than this many residues.")
    ap.add_argument("--n-boot", type=int, default=N_BOOT_DEFAULT,
                    help="Bootstrap resamples for every CI.")
    ap.add_argument("--seed", type=int, default=0, help="Bootstrap RNG seed.")
    ap.add_argument("--noise-floor-seeds", default="2,3,4,5",
                    help="Comma-separated baseline seeds used for the retraining noise floor.")
    ap.add_argument("--out", default="reports/t1_vs_b/shape.json",
                    help="Where to write the JSON summary.")
    args = ap.parse_args(argv)

    B1 = load(args.prefix_b, args.kind, args.voc, args.min_len, seed=1)
    Tall = load(args.prefix_t1, args.kind, args.voc, args.min_len)
    common = sorted(set(B1) & set(Tall))
    print(f"paired proteins: n = {len(common)}")
    if not common:
        raise SystemExit("[error] no protein is present in both prefixes")

    def one(d, pid):
        v = list(d[pid].values())
        assert len(v) == 1, f"protein {pid} has {len(v)} shards; expected exactly 1 per seed"
        return v[0]

    pB = {p: one(B1, p) for p in common}
    pT = {p: one(Tall, p) for p in common}

    # ------------- S2: positional prior (pooled over proteins) -------------
    priorB = np.mean([relpos(pB[p], args.nb) for p in common], axis=0)
    priorT = np.mean([relpos(pT[p], args.nb) for p in common], axis=0)
    print(f"\n=== S2  pooled {args.nb}-bin positional prior (relative position 1..{args.nb}) ===")
    print("  B :", " ".join(f"{v:.3f}" for v in priorB))
    print("  T1:", " ".join(f"{v:.3f}" for v in priorT))
    r_prior = pearson(priorB, priorT)
    # mid = bins nb/2-1 .. nb-3 (index 9..16 for nb=20), matching the report
    mid = slice(args.nb // 2 - 1, -3)
    print(f"  r(priorB, priorT) = {r_prior:+.4f}")
    print(f"  C-end / mid ratio  B = {priorB[-1] / priorB[mid].mean():.2f}   "
          f"T1 = {priorT[-1] / priorT[mid].mean():.2f}")
    print(f"  prior CV (how non-uniform)  B = {priorB.std() / priorB.mean():.3f}   "
          f"T1 = {priorT.std() / priorT.mean():.3f}")

    # per-protein R^2 against the model's own pooled prior
    r2B, r2T, cosP = [], [], []
    for p in common:
        vb, vt = pB[p], pT[p]
        L = vb.size
        gb = broadcast_prior(priorB, L, args.nb)
        gt = broadcast_prior(priorT, L, args.nb)
        r2B.append(pearson(vb, gb) ** 2)
        r2T.append(pearson(vt, gt) ** 2)
        cosP.append(pearson(vb, vt))
    m, lo, hi = boot(np.array(r2T) - np.array(r2B), args.n_boot, args.seed)
    print(f"\n  per-protein R^2 vs own prior:  B {np.mean(r2B):.4f}   "
          f"T1 {np.mean(r2T):.4f}   delta {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    # ---------------------- S1: locality -----------------------------------
    lB = localisation({p: {0: pB[p]} for p in common})
    lT = localisation({p: {0: pT[p]} for p in common})
    print("\n=== S1  profile shape (residue level; TEMPERATURE-SENSITIVE) ===")
    print(f"{'group':>6} {'norm.entropy':>13} {'gini':>8} {'top5%mass':>10} {'max/med':>9}")
    for name, l in [("B", lB), ("T1", lT)]:
        print(f"{name:>6} {l['entropy']:>13.4f} {l['gini']:>8.4f} "
              f"{l['top5']:>10.4f} {l['max_over_med']:>9.1f}")

    entB = [localisation({p: {0: pB[p]}})["entropy"] for p in common]
    entT = [localisation({p: {0: pT[p]}})["entropy"] for p in common]
    d_ent = boot(np.array(entT) - np.array(entB), args.n_boot, args.seed)
    print(f"  paired delta entropy (T1 - B) = {d_ent[0]:+.4f} [{d_ent[1]:+.4f}, {d_ent[2]:+.4f}]")
    ginB = [localisation({p: {0: pB[p]}})["gini"] for p in common]
    ginT = [localisation({p: {0: pT[p]}})["gini"] for p in common]
    d_gin = boot(np.array(ginT) - np.array(ginB), args.n_boot, args.seed)
    print(f"  paired delta gini   (T1 - B) = {d_gin[0]:+.4f} [{d_gin[1]:+.4f}, {d_gin[2]:+.4f}]")

    # ---------------- S3: agreement + noise floor --------------------------
    r_bt = boot(cosP, args.n_boot, args.seed)
    rho = [spearman(pB[p], pT[p]) for p in common]
    rho_bt = boot(rho, args.n_boot, args.seed)
    print("\n=== S3  agreement between models on the same protein/fold ===")
    print(f"  r(B_s1, T1)        = {r_bt[0]:+.4f} [{r_bt[1]:+.4f}, {r_bt[2]:+.4f}]")
    print(f"  spearman(B_s1, T1) = {rho_bt[0]:+.4f} [{rho_bt[1]:+.4f}, {rho_bt[2]:+.4f}]")
    jac_bt, ov_bt = [], []
    for p in common:
        a, b = pB[p], pT[p]
        k = max(1, int(round(0.05 * a.size)))
        ta = set(np.argsort(-a, kind="mergesort")[:k].tolist())
        tb = set(np.argsort(-b, kind="mergesort")[:k].tolist())
        jac_bt.append(len(ta & tb) / len(ta | tb))
        ov_bt.append(len(ta & tb) / k)
    print(f"  top-5% Jaccard     = {np.mean(jac_bt):.4f}   "
          f"overlap/|B| = {np.mean(ov_bt):.4f}")

    print("\n  ---- noise floor: B seed1 vs B seed2..5 (same arch, retrained) ----")
    print(f"  {'pair':>10} {'pearson':>22} {'spearman':>22} {'top5% Jaccard':>14}")
    floor = {}
    for s in [int(x) for x in args.noise_floor_seeds.split(",") if x.strip()]:
        Bs = load(args.prefix_b, args.kind, args.voc, args.min_len, seed=s)
        seen = [p for p in common if p in Bs]
        if not seen:
            continue
        pairs = [pearson(pB[p], one(Bs, p)) for p in seen]
        rhos = [spearman(pB[p], one(Bs, p)) for p in seen]
        jac = []
        for p in seen:
            a, b = pB[p], one(Bs, p)
            k = max(1, int(round(0.05 * a.size)))
            ta = set(np.argsort(-a, kind="mergesort")[:k].tolist())
            tb = set(np.argsort(-b, kind="mergesort")[:k].tolist())
            jac.append(len(ta & tb) / len(ta | tb))
        st = boot(pairs, args.n_boot, args.seed)
        sh = boot(rhos, args.n_boot, args.seed)
        floor[f"B_s{s}"] = dict(pearson=st[0], lo=st[1], hi=st[2],
                                spearman=sh[0], spearman_lo=sh[1], spearman_hi=sh[2],
                                jaccard=float(np.mean(jac)), n=len(pairs))
        print(f"  r(B_s1, B_s{s}) = {st[0]:+.4f} [{st[1]:+.4f}, {st[2]:+.4f}]  "
              f"rho {sh[0]:+.4f} [{sh[1]:+.4f}, {sh[2]:+.4f}]  "
              f"J {np.mean(jac):.4f}  (n={len(pairs)})")

    out = dict(
        n_paired=len(common), nb=args.nb,
        prior_B=priorB.tolist(), prior_T1=priorT.tolist(),
        r_prior=float(r_prior),
        localisation=dict(B=lB, T1=lT),
        delta_entropy=dict(mean=d_ent[0], lo=d_ent[1], hi=d_ent[2]),
        delta_gini=dict(mean=d_gin[0], lo=d_gin[1], hi=d_gin[2]),
        r2_prior=dict(B=float(np.mean(r2B)), T1=float(np.mean(r2T)),
                      delta=dict(mean=m, lo=lo, hi=hi)),
        r_B_T1=dict(pearson=dict(mean=r_bt[0], lo=r_bt[1], hi=r_bt[2]),
                    spearman=dict(mean=rho_bt[0], lo=rho_bt[1], hi=rho_bt[2])),
        noise_floor_pearson=floor,
        n=len(common),
        provenance=dict(prefix_B=args.prefix_b, prefix_T1=args.prefix_t1,
                        kind=args.kind, voc=args.voc, min_len=args.min_len,
                        n_boot=args.n_boot, seed=args.seed),
    )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
