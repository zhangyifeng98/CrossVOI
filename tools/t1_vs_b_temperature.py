#!/usr/bin/env python3
"""Is T1's sharper attention real structure, or just a lower softmax temperature?

Costs a few minutes of GPU (or CPU); no training, no extraction.

Why this exists
---------------
``CrossAttentionLayer.forward`` ends with
``output = self.norm(query + self.dropout(attn_output))``.  LayerNorm absorbs the
overall logit scale, so the softmax temperature is a **free parameter** that has
almost no effect on the loss and therefore drifts during training.  Comparing
raw attention concentration (entropy, gini, top-k mass) across two checkpoints
is therefore meaningless until the temperature is factored out.

What is measured
----------------
For the last cross-attention layer (the one the reported profile comes from) we
recompute the attention logits ourselves and report, per model:

    logit_std   typical std of the logits over valid residues
    |Q|, |K|    mean token norms going into the layer
    H_native    entropy of the profile at the model's own temperature
    H_std1      entropy after standardising the logits per (head, query row) to
                unit std -- a scale-free "structure only" readout

If ``H_std1`` is (nearly) unchanged between B and T1 while ``H_native`` moves a
lot, the apparent sharpening is a temperature effect, not a structural one.

Usage
-----
    python tools/t1_vs_b_temperature.py                  # defaults match the report
    python tools/t1_vs_b_temperature.py --device cpu
    python tools/t1_vs_b_temperature.py --out reports/t1_vs_b/temperature.json

Inputs
------
    <run-b>/folds.json, <run-b>/fold_*.pt
    <run-t1>/folds.json, <run-t1>/fold_*.pt
    <feature-cache>   e.g. data/Origin_data_features.npz
    <dataset>         e.g. data/Origin_data.csv   (only the Responsive column is used)

Cost: ~1-3 min per model on one GPU, longer on CPU.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from attention_extraction import (  # noqa: E402
    build_arch_config, load_feature_cache, load_model, load_run_config, true_length,
)

RUN_B_DEFAULT = "runs_poolfix/sequence_cv_seed1_20261024_185441"
RUN_T1_DEFAULT = "runs_poolfix/abl_crossonly_cv_seed1_20261028_223716"
K_LIG_DEFAULT = 4


def entropy(p):
    p = np.asarray(p, float)
    p = p / p.sum()
    return -float((p * np.log(p + 1e-30)).sum()) / math.log(p.size)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Separate softmax temperature from attention structure for two checkpoints.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--run-b", default=RUN_B_DEFAULT, help="Baseline run directory (2/2/2).")
    ap.add_argument("--run-t1", default=RUN_T1_DEFAULT, help="T1 run directory (0/0/2).")
    ap.add_argument("--k-lig", type=int, default=K_LIG_DEFAULT,
                    help="Positive ligands sampled per protein per fold (first K encountered).")
    ap.add_argument("--feature-cache", default="data/Origin_data_features.npz", help="Feature npz.")
    ap.add_argument("--dataset", default="data/Origin_data.csv", help="CSV holding the Responsive column.")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Compute device.")
    ap.add_argument("--min-len", type=int, default=60, help="Skip proteins shorter than this.")
    ap.add_argument("--out", default="reports/t1_vs_b/temperature.json", help="Where to write the JSON.")
    args = ap.parse_args(argv)

    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    cache = load_feature_cache(str(ROOT / args.feature_cache))
    resp = pd.read_csv(ROOT / args.dataset)["Responsive"].to_numpy()
    prot_of_row = cache["protein_indices"]
    lig_of_row = cache["ligand_indices"]

    res = {}
    for tag, run_name in [("B", args.run_b), ("T1", args.run_t1)]:
        run_dir = ROOT / run_name
        folds = json.load(open(run_dir / "folds.json"))
        arch = build_arch_config(load_run_config(run_dir))
        hd = int(arch["hidden_dim"])
        nh = int(arch["num_heads"])
        dh = hd // nh
        stats = {"logit_std": [], "H_native": [], "H_std1": [], "qnorm": [], "knorm": []}

        for name in sorted(folds, key=lambda s: int(s.split("_")[-1])):
            rows = np.asarray(folds[name]["val"], dtype=np.int64)
            pos = rows[resp[rows] == 1]
            per_prot = {}
            for r in pos:
                p = int(prot_of_row[r])
                per_prot.setdefault(p, [])
                if len(per_prot[p]) < args.k_lig:
                    per_prot[p].append(int(lig_of_row[r]))

            model = load_model(run_dir / f"fold_{name.split('_')[-1]}.pt", arch,
                               cache["protein"].shape[2], cache["ligand"].shape[2],
                               device)
            store = {}

            def pre_hook(module, hook_args, kwargs, _store=store):
                _store["q"] = kwargs["query"].detach()
                _store["k"] = kwargs["key"].detach()

            model.ligand_cross_attn[-1].register_forward_pre_hook(pre_hook, with_kwargs=True)
            mha = model.ligand_cross_attn[-1].cross_attn
            W = mha.in_proj_weight.detach()
            bias = mha.in_proj_bias.detach()

            with torch.no_grad():
                for pid, ligs in per_prot.items():
                    L = true_length(cache["protein_mask"][pid])
                    if L < args.min_len:
                        continue
                    n = len(ligs)
                    pf = torch.as_tensor(cache["protein"][pid][None]).to(device).expand(n, -1, -1)
                    pm = torch.as_tensor(cache["protein_mask"][pid][None]).to(device).expand(n, -1)
                    lf = torch.as_tensor(cache["ligand"][ligs]).to(device)
                    lm = torch.as_tensor(cache["ligand_mask"][ligs]).to(device)
                    tl = [true_length(cache["ligand_mask"][g]) for g in ligs]
                    model(pf, lf, pm, lm)

                    q, k = store["q"], store["k"]
                    Q = q @ W[:hd].T + bias[:hd]
                    K = k @ W[hd:2 * hd].T + bias[hd:2 * hd]
                    Q = Q.view(n, -1, nh, dh).transpose(1, 2)
                    K = K.view(n, -1, nh, dh).transpose(1, 2)
                    logits = (Q[..., :, :] @ K[..., :L, :].transpose(-1, -2)) / math.sqrt(dh)
                    stats["qnorm"].append(float(Q.norm(dim=-1).mean()))
                    stats["knorm"].append(float(K[..., :L, :].norm(dim=-1).mean()))

                    native, std1 = [], []
                    for b in range(n):
                        lq = tl[b]
                        if lq < 1:
                            continue
                        lg = logits[b, :, :lq, :]              # (H, lq, L)
                        mu = lg.mean(dim=-1, keepdim=True)
                        sd = lg.std(dim=-1, keepdim=True).clamp_min(1e-6)
                        stats["logit_std"].append(float(sd.mean()))
                        a0 = torch.softmax(lg, dim=-1).mean(dim=(0, 1))
                        a1 = torch.softmax((lg - mu) / sd, dim=-1).mean(dim=(0, 1))
                        native.append(a0.cpu().numpy())
                        std1.append(a1.cpu().numpy())
                    if native:
                        stats["H_native"].append(entropy(np.mean(native, axis=0)))
                        stats["H_std1"].append(entropy(np.mean(std1, axis=0)))
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        res[tag] = {k: float(np.nanmean(v)) for k, v in stats.items()}
        res[tag]["n"] = len(stats["H_native"])
        print(f"[{tag}] done, n={res[tag]['n']}", flush=True)

    print("\n=== softmax temperature vs structure ===")
    print(f"{'group':>6} {'logit_std':>10} {'|Q|':>7} {'|K|':>7} "
          f"{'H_native':>9} {'H_std1':>8} {'n':>5}")
    for tag in ["B", "T1"]:
        r = res[tag]
        print(f"{tag:>6} {r['logit_std']:>10.3f} {r['qnorm']:>7.2f} {r['knorm']:>7.2f} "
              f"{r['H_native']:>9.4f} {r['H_std1']:>8.4f} {r['n']:>5}")
    gap_native = res["T1"]["H_native"] - res["B"]["H_native"]
    gap_std1 = res["T1"]["H_std1"] - res["B"]["H_std1"]
    print(f"\n  gap in H_native = {gap_native:+.4f}")
    print(f"  gap in H_std1   = {gap_std1:+.4f}")
    frac = 1.0 - abs(gap_std1) / abs(gap_native) if gap_native else float("nan")
    print(f"  => {100 * frac:.0f}% of the apparent sharpening is temperature")

    out = dict(models=res,
               gap_H_native=gap_native, gap_H_std1=gap_std1,
               temperature_fraction=frac,
               provenance=dict(run_B=args.run_b, run_T1=args.run_t1,
                               k_lig=args.k_lig, min_len=args.min_len,
                               device=str(device)))
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
