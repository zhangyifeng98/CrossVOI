#!/usr/bin/env python3
"""T1 (0/0/2) vs B (2/2/2): is the sharper profile real, or a sharper C-terminal
positional artefact?

Zero-cost, CPU-only.  Reads the extracted attention shards, never a GPU.

This is the *addendum* to ``tools/t1_vs_b_shape.py``.  It answers the one
question that the raw shape numbers cannot:

    after dividing each protein's profile by its own model's pooled 20-bin
    positional prior, is anything left?

Both a raw and a prior-residualised table are printed, and every paired delta is
reported for both.  Per the project rule, **any per-region claim must show the
raw AND the residual row**; quoting only the raw row is restating "the model
likes the C-terminus".

Usage
-----
    python tools/t1_vs_b_residual.py                     # defaults match the report
    python tools/t1_vs_b_residual.py --terminal-frac 0.15
    python tools/t1_vs_b_residual.py --out reports/t1_vs_b/residual.json

Inputs (must already exist)
---------------------------
    <prefix-b>/<kind>_<voc>/*.npz    attention shards of the baseline (seed 1)
    <prefix-t1>/<kind>_<voc>/*.npz   attention shards of T1

Output
------
    <out>  JSON with the raw table, the residualised table, the paired deltas
           and the top-5% set overlap (with a random baseline).

Cost: < 1 min on CPU.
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
TOP_FRAC_DEFAULT = 0.05
TERMINAL_FRAC_DEFAULT = 0.10


# --------------------------------------------------------------- primitives
def pearson(a, b):
    a = np.asarray(a, float) - np.mean(a)
    b = np.asarray(b, float) - np.mean(b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b) / (na * nb) if na > 1e-12 and nb > 1e-12 else np.nan


def relpos(x, nb=NB_DEFAULT):
    L = x.size
    idx = np.minimum((np.arange(L) * nb) // L, nb - 1)
    o = np.bincount(idx, weights=x, minlength=nb).astype(float)
    return o / o.sum()


def broadcast(prior, L, nb=NB_DEFAULT):
    return np.asarray(prior, float)[np.minimum((np.arange(L) * nb) // L, nb - 1)]


def load(prefix, kind, voc, min_len, seed=None):
    """protein_idx -> residue-level profile (exactly one shard per seed)."""
    acc = {}
    pattern = os.path.join(prefix, f"{kind}_{voc}", "*.npz")
    for path in sorted(glob.glob(pattern)):
        z = np.load(path, allow_pickle=True)
        m = json.loads(str(z["meta_json"]))
        if seed is not None and int(m["seed"]) != seed:
            continue
        for r, pid in enumerate(z["protein_idx"]):
            L = int(z["length"][r])
            if L < min_len:
                continue
            row = np.asarray(z["attn"][r], float)
            acc[int(pid)] = row[:L] if row.ndim == 1 else (
                row.mean(axis=0)[:L] if row.shape[0] > 1 else row[0][:L])
    if not acc:
        raise SystemExit(f"[error] no shards matched {pattern}")
    return acc


def shapes(q, top_frac=TOP_FRAC_DEFAULT, terminal_frac=TERMINAL_FRAC_DEFAULT):
    """Localisation / terminal-budget descriptors of one normalised profile."""
    q = np.asarray(q, float)
    q = q / q.sum()
    L = q.size
    s = np.sort(q)
    ent = -float((q * np.log(q + 1e-30)).sum()) / math.log(L)
    gini = float((2 * np.arange(1, L + 1) - L - 1) @ s) / L
    k = max(1, int(round(top_frac * L)))
    top = set(np.argsort(-q, kind="mergesort")[:k].tolist())
    nterm_i = max(1, int(round(terminal_frac * L)))
    cterm = set(range(L - nterm_i, L))
    nterm = set(range(0, nterm_i))
    return dict(entropy=ent, gini=gini,
                top5_mass=float(s[-k:].sum()),
                frac_top5_in_C10=len(top & cterm) / k,
                frac_top5_in_N10=len(top & nterm) / k,
                mass_C10=float(q[sorted(cterm)].sum()),
                mass_N10=float(q[sorted(nterm)].sum()),
                top=top)


def boot(d, n=N_BOOT_DEFAULT, seed=0):
    d = np.asarray([x for x in d if np.isfinite(x)], float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, d.size, size=(n, d.size))].mean(axis=1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ------------------------------------------------------------------- driver
HEADER = (f"{'group':>6} {'norm.ent':>9} {'gini':>7} {'top5%':>7} "
          f"{'top5@C10':>9} {'top5@N10':>9} {'massC10':>8} {'massN10':>8}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="T1-vs-B profile locality, raw vs prior-residualised (paired).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--prefix-b", default=PREFIX_B_DEFAULT, help="Baseline shard root (seed 1 is used).")
    ap.add_argument("--prefix-t1", default=PREFIX_T1_DEFAULT, help="T1 shard root.")
    ap.add_argument("--kind", default=KIND_DEFAULT, help="Attention kind (see extract_multi_attention.py).")
    ap.add_argument("--voc", default=VOC_DEFAULT, choices=["positive", "negative", "all"],
                    help="Which ligands define a protein's profile.")
    ap.add_argument("--nb", type=int, default=NB_DEFAULT, help="Bins for the positional prior.")
    ap.add_argument("--min-len", type=int, default=MIN_LEN_DEFAULT, help="Skip proteins shorter than this.")
    ap.add_argument("--top-frac", type=float, default=TOP_FRAC_DEFAULT,
                    help="Fraction of residues treated as the 'top' set.")
    ap.add_argument("--terminal-frac", type=float, default=TERMINAL_FRAC_DEFAULT,
                    help="Fraction of the sequence treated as N-/C-terminal.")
    ap.add_argument("--n-boot", type=int, default=N_BOOT_DEFAULT, help="Bootstrap resamples.")
    ap.add_argument("--seed", type=int, default=0, help="Bootstrap / random-baseline RNG seed.")
    ap.add_argument("--out", default="reports/t1_vs_b/residual.json", help="Where to write the JSON.")
    args = ap.parse_args(argv)

    B = load(args.prefix_b, args.kind, args.voc, args.min_len, seed=1)
    T = load(args.prefix_t1, args.kind, args.voc, args.min_len)
    common = sorted(set(B) & set(T))
    print(f"n = {len(common)}")
    if not common:
        raise SystemExit("[error] no protein is present in both prefixes")

    priorB = np.mean([relpos(B[p], args.nb) for p in common], axis=0)
    priorT = np.mean([relpos(T[p], args.nb) for p in common], axis=0)

    kw = dict(top_frac=args.top_frac, terminal_frac=args.terminal_frac)
    rows = {}
    for tag, prof, prior in [("B", B, priorB), ("T1", T, priorT)]:
        raw, res = [], []
        for p in common:
            v = prof[p]
            L = v.size
            raw.append(shapes(v, **kw))
            r = np.maximum(v / broadcast(prior, L, args.nb), 0.0)
            if r.sum() <= 0:
                r = v
            res.append(shapes(r, **kw))
        rows[tag] = (raw, res)

    def table(which, title):
        print(f"\n=== {title} ===")
        print(HEADER)
        out = {}
        for tag in ["B", "T1"]:
            items = rows[tag][which]
            f = lambda k: float(np.mean([r[k] for r in items]))  # noqa: E731
            out[tag] = {k: f(k) for k in
                        ["entropy", "gini", "top5_mass", "frac_top5_in_C10",
                         "frac_top5_in_N10", "mass_C10", "mass_N10"]}
            print(f"{tag:>6} {out[tag]['entropy']:>9.4f} {out[tag]['gini']:>7.4f} "
                  f"{out[tag]['top5_mass']:>7.4f} {out[tag]['frac_top5_in_C10']:>9.4f} "
                  f"{out[tag]['frac_top5_in_N10']:>9.4f} {out[tag]['mass_C10']:>8.4f} "
                  f"{out[tag]['mass_N10']:>8.4f}")
        return out

    raw_tbl = table(0, "raw profile")
    res_tbl = table(1, "prior-residualised profile (divide by own model's "
                       f"{args.nb}-bin prior)")

    print("\n=== paired deltas T1 - B ===")
    deltas = {}
    for label, idx in [("raw", 0), ("prior-residualised", 1)]:
        deltas[label] = {}
        for k in ["entropy", "gini", "top5_mass", "frac_top5_in_C10"]:
            a = np.array([r[k] for r in rows["T1"][idx]])
            b = np.array([r[k] for r in rows["B"][idx]])
            m, lo, hi = boot(a - b, args.n_boot, args.seed)
            deltas[label][k] = dict(mean=m, lo=lo, hi=hi)
            print(f"  [{label:>19}] {k:>18}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    # top-5% set overlap between models
    bmap = {p: rows["B"][0][i] for i, p in enumerate(common)}
    tmap = {p: rows["T1"][0][i] for i, p in enumerate(common)}
    jac, ov = [], []
    for p in common:
        a, b = bmap[p]["top"], tmap[p]["top"]
        jac.append(len(a & b) / len(a | b))
        ov.append(len(a & b) / len(a))
    print(f"\n  top-5% residue set: Jaccard {np.mean(jac):.4f}   "
          f"overlap/|B| {np.mean(ov):.4f}")

    # baseline: two independent random top-5% sets of the same size
    rng = np.random.default_rng(args.seed)
    rand = []
    for p in common:
        L = B[p].size
        k = max(1, int(round(args.top_frac * L)))
        a = set(rng.choice(L, k, replace=False).tolist())
        b = set(rng.choice(L, k, replace=False).tolist())
        rand.append(len(a & b) / len(a | b))
    print(f"  random baseline Jaccard = {np.mean(rand):.4f}")

    out = dict(n=len(common), nb=args.nb,
               top_frac=args.top_frac, terminal_frac=args.terminal_frac,
               prior_B=priorB.tolist(), prior_T1=priorT.tolist(),
               raw=raw_tbl, residualised=res_tbl, deltas=deltas,
               top5_overlap=dict(jaccard=float(np.mean(jac)),
                                 overlap_over_B=float(np.mean(ov)),
                                 random_jaccard=float(np.mean(rand))),
               provenance=dict(prefix_B=args.prefix_b, prefix_T1=args.prefix_t1,
                               kind=args.kind, voc=args.voc, min_len=args.min_len,
                               n_boot=args.n_boot, seed=args.seed))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
