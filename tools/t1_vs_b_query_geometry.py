#!/usr/bin/env python3
"""Does the protein self-attention stack collapse the representations that the
cross-attention layer receives as its query?

Costs a few minutes of GPU; no training, no extraction.

Design
------
A pure *within-model* comparison, so there is no cross-model confound:

    B  : protein_projection output  ->  after 2 self-attn layers  ( = cross-attn query )
    T1 : protein_projection output  =                              ( = cross-attn query )

Per protein (mean over up to K positive ligands) we report the geometry of the
residue-representation cloud fed into the cross-attention:

    eff_rank      effective rank (spectral entropy of the normalised spectrum)
    eff_rank / L  the same, divided by the true sequence length
    mean cosine   mean pairwise cosine between residue vectors (anisotropy)
    global_share  energy along the protein-mean direction / total energy

Two questions this separates:
  * does stacking self-attention collapse the rank?   (rank-collapse hypothesis)
  * does it push every residue towards one shared direction?  (anisotropy /
    global-summary superposition)

Usage
-----
    python tools/t1_vs_b_query_geometry.py                # defaults match the report
    python tools/t1_vs_b_query_geometry.py --device cpu
    python tools/t1_vs_b_query_geometry.py --out-dir reports/t1_vs_b

Inputs
------
    <run-b>/folds.json, <run-b>/fold_*.pt
    <run-t1>/folds.json, <run-t1>/fold_*.pt
    <feature-cache>   e.g. data/Origin_data_features.npz
    <dataset>         e.g. data/Origin_data.csv   (only Responsive is used)

Output
------
    <out-dir>/geometry.json          aggregated metrics + paired deltas
    <out-dir>/geometry_<tag>.npz     raw per-protein vectors (kept for re-analysis)

Cost: ~1-3 min per model on one GPU, longer on CPU.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from attention_extraction import (  # noqa: E402
    build_arch_config, load_feature_cache, load_model, load_run_config, true_length,
)
from effective_rank import effective_rank, mean_pairwise_cosine  # noqa: E402

RUN_B_DEFAULT = "runs_poolfix/sequence_cv_seed1_20261024_185441"
RUN_T1_DEFAULT = "runs_poolfix/abl_crossonly_cv_seed1_20261028_223716"
K_LIG_DEFAULT = 4
N_BOOT_DEFAULT = 4000


def global_share(x):
    """Fraction of the total energy that lies along the sample-mean direction."""
    x = np.asarray(x, dtype=np.float64)
    m = x.mean(axis=0, keepdims=True)
    nm = np.linalg.norm(m)
    if nm < 1e-12:
        return float("nan")
    u = (m / nm).ravel()
    proj = x @ u
    tot = float((x * x).sum())
    return float((proj * proj).sum() / tot) if tot > 0 else float("nan")


def geometry(x):
    t = torch.as_tensor(np.asarray(x, dtype=np.float32))
    er = effective_rank(t)
    return dict(eff_rank=er["eff_rank"],
                eff_rank_ratio=er["eff_rank"] / max(x.shape[0], 1),
                cosine=float(mean_pairwise_cosine(t)),
                global_share=global_share(x))


def build_pair_table(run_dir, cache, resp, k_lig, min_len):
    """fold -> {protein_idx: [ligand_idx, ...]} using that fold's val rows."""
    folds = json.load(open(run_dir / "folds.json"))
    prot_of_row = cache["protein_indices"]
    lig_of_row = cache["ligand_indices"]
    out = {}
    for name in sorted(folds, key=lambda s: int(s.split("_")[-1])):
        rows = np.asarray(folds[name]["val"], dtype=np.int64)
        pos = rows[resp[rows] == 1]
        per_prot = {}
        for r in pos:
            p = int(prot_of_row[r])
            per_prot.setdefault(p, [])
            if len(per_prot[p]) < k_lig:
                per_prot[p].append(int(lig_of_row[r]))
        out[int(name.split("_")[-1])] = per_prot
    return out


def run_model(tag, run_dir, cache, resp, device, k_lig, min_len, out_dir):
    run_dir = Path(run_dir)
    arch = build_arch_config(load_run_config(run_dir))
    prot_dim = cache["protein"].shape[2]
    lig_dim = cache["ligand"].shape[2]
    pair_table = build_pair_table(run_dir, cache, resp, k_lig, min_len)

    results = {"proj": {}, "query": {}}
    for fold, per_prot in pair_table.items():
        ckpt = run_dir / f"fold_{fold}.pt"
        model = load_model(ckpt, arch, prot_dim, lig_dim, device)
        store = {}

        def hook_proj(module, inputs, output, _store=store):
            _store["proj"] = output.detach()

        model.protein_projection.register_forward_hook(hook_proj)
        if len(model.protein_self_attn) > 0:
            model.protein_self_attn[-1].register_forward_hook(
                lambda m, i, o, _store=store: _store.__setitem__("query", o[0].detach()))

        print(f"[{tag}] fold {fold}: {len(per_prot)} proteins", flush=True)
        with torch.no_grad():
            for pid, ligs in per_prot.items():
                L = true_length(cache["protein_mask"][pid])
                if L < min_len:
                    continue
                pf = torch.as_tensor(cache["protein"][pid][None]).to(device)
                pm = torch.as_tensor(cache["protein_mask"][pid][None]).to(device)
                lf = torch.as_tensor(cache["ligand"][ligs]).to(device)
                lm = torch.as_tensor(cache["ligand_mask"][ligs]).to(device)
                pb = pf.expand(len(ligs), -1, -1)
                pbm = pm.expand(len(ligs), -1)
                model(pb, lf, pbm, lm)
                proj = store["proj"][:, :L, :].mean(dim=0).float().cpu().numpy()
                query = (store["query"][:, :L, :].mean(dim=0).float().cpu().numpy()
                         if "query" in store else proj.copy())
                results["proj"][pid] = proj
                results["query"][pid] = query
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    np.savez_compressed(
        Path(out_dir) / f"geometry_{tag}.npz",
        **{f"{s}__{p}": m for s, mats in results.items() for p, m in mats.items()})
    return results


def paired_delta(a, b, n_boot, seed):
    """mean(a-b) with a percentile bootstrap CI."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    bs = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Residue-representation geometry of the cross-attention query (B vs T1).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--run-b", default=RUN_B_DEFAULT, help="Baseline run directory (2/2/2).")
    ap.add_argument("--run-t1", default=RUN_T1_DEFAULT, help="T1 run directory (0/0/2).")
    ap.add_argument("--k-lig", type=int, default=K_LIG_DEFAULT,
                    help="Positive ligands averaged per protein per fold.")
    ap.add_argument("--min-len", type=int, default=60, help="Skip proteins shorter than this.")
    ap.add_argument("--feature-cache", default="data/Origin_data_features.npz", help="Feature npz.")
    ap.add_argument("--dataset", default="data/Origin_data.csv", help="CSV holding Responsive.")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Compute device.")
    ap.add_argument("--n-boot", type=int, default=N_BOOT_DEFAULT, help="Bootstrap resamples.")
    ap.add_argument("--seed", type=int, default=0, help="Bootstrap RNG seed.")
    ap.add_argument("--out-dir", default="reports/t1_vs_b", help="Where to write JSON/NPZ outputs.")
    args = ap.parse_args(argv)

    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache = load_feature_cache(str(ROOT / args.feature_cache))
    resp = pd.read_csv(ROOT / args.dataset)["Responsive"].to_numpy()

    out = {}
    for tag, run_name in [("B", args.run_b), ("T1", args.run_t1)]:
        res = run_model(tag, ROOT / run_name, cache, resp, device,
                        args.k_lig, args.min_len, out_dir)
        out[tag] = {stage: {p: geometry(m) for p, m in mats.items()}
                    for stage, mats in res.items()}

    print("\n=== representation geometry of the cross-attn QUERY ===")
    print(f"{'group':>6} {'stage':>8} {'n_prot':>7} {'eff_rank':>9} "
          f"{'eff/L':>7} {'mean cos':>9} {'global_share':>13}")
    for tag in ["B", "T1"]:
        for stage in ["proj", "query"]:
            d = out[tag][stage]
            keys = list(d)
            def m(k, _d=d, _keys=keys):
                v = np.array([_d[p][k] for p in _keys], dtype=float)
                return np.nanmean(v)
            print(f"{tag:>6} {stage:>8} {len(keys):>7} {m('eff_rank'):>9.2f} "
                  f"{m('eff_rank_ratio'):>7.3f} {m('cosine'):>9.4f} "
                  f"{m('global_share'):>13.4f}")

    KEYS = ["eff_rank", "eff_rank_ratio", "cosine", "global_share"]

    # paired within-model delta (B only): proj -> query
    common = sorted(set(out["B"]["proj"]) & set(out["B"]["query"]))
    print(f"\n=== paired within-model delta, B only (n={len(common)}) ===")
    within = {}
    for k in KEYS:
        a = np.array([out["B"]["query"][p][k] for p in common])
        b = np.array([out["B"]["proj"][p][k] for p in common])
        m, lo, hi = paired_delta(a, b, args.n_boot, args.seed)
        within[k] = dict(proj=float(b.mean()), query=float(a.mean()),
                         delta=m, lo=lo, hi=hi)
        print(f"  {k:>16}: {b.mean():>8.4f} -> {a.mean():>8.4f}   "
              f"delta {m:>+8.4f} [{lo:>+7.4f}, {hi:>+7.4f}]")

    # B-query vs T1-query, paired across proteins
    common_ct = sorted(set(out["B"]["query"]) & set(out["T1"]["query"]))
    print(f"\n=== B query vs T1 query (paired, n={len(common_ct)}) ===")
    across = {}
    for k in KEYS:
        a = np.array([out["T1"]["query"][p][k] for p in common_ct])
        b = np.array([out["B"]["query"][p][k] for p in common_ct])
        m, lo, hi = paired_delta(a, b, args.n_boot, args.seed)
        across[k] = dict(B=float(b.mean()), T1=float(a.mean()),
                         delta=m, lo=lo, hi=hi)
        print(f"  {k:>16}: B {b.mean():>7.4f}  T1 {a.mean():>7.4f}   "
              f"delta {m:>+8.4f} [{lo:>+7.4f}, {hi:>+7.4f}]")

    payload = dict(metrics=out, within_model_B=within, B_query_vs_T1_query=across,
                   n_within=len(common), n_across=len(common_ct),
                   provenance=dict(run_B=args.run_b, run_T1=args.run_t1,
                                   k_lig=args.k_lig, min_len=args.min_len,
                                   n_boot=args.n_boot, seed=args.seed,
                                   device=str(device)))
    path = out_dir / "geometry.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=float)
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
