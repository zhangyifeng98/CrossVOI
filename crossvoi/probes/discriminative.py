# -*- coding: utf-8 -*-
"""Discriminative effective rank: on how many principal directions is *label
information* spread?

``effective_rank`` measures the participation ratio of the **variance**
spectrum and is blind to the labels. This probe separates that from the
information spectrum:

    d_eff    variance-spectrum participation ratio      "spread over directions"
    d_disc   label-info-spectrum participation ratio    "spread over discriminative directions"

If ``d_disc << d_eff`` the bulk of the effective variance directions are
orthogonal to the task.

Definition
----------
Centre ``X (n, d)``, take its SVD component scores ``t_i = X v_i``, run a
one-dimensional discrimination of each component against ``y`` (AUC, Hanley-
McNeil SE, James-Stein shrinkage of AUC, binormal mutual information). Keep
components with ``|z_i| >= z_thresh`` and compute the participation ratio of
their bit weights:

    pi_i = bit_i / sum_j bit_j
    d_disc = exp(-sum_i pi_i log pi_i)

Outputs (in ``out_dir``)
------------------------
``discriminative_per_shard.csv``   one row per (seed, fold)
``discriminative_summary.csv``     per-representation means / SDs
``null_distribution.csv``          permutation null (only when ``null_reps > 0``)
``SUMMARY.json``                   machine-readable summary
``run_meta.json``                  provenance manifest
``REPORT.md``                      human-readable report
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from crossvoi.core import schema
from crossvoi.core.artifacts import ensure_dir, write_json
from crossvoi.core.data import load_feature_cache, load_labels
from crossvoi.core.model import (
    load_shard_model,
    log,
    resolve_device,
    shards_for,
)
from crossvoi.core.adapter import batch_slices, get_batch
from crossvoi.metrics.info import safe_mi_binormal
from crossvoi.metrics.rank import effective_rank

DEFAULT_RUNS_ROOT = "runs_poolfix"
DEFAULT_SPLIT = "sequence"
DEFAULT_FEATURE_CACHE = "data/Origin_data_features.npz"
DEFAULT_DATASET = "data/Origin_data.csv"

TARGETS = ("protein_pooled", "ligand_pooled", "combined")


def seed_list(text: str) -> List[int]:
    return [int(x) for x in str(text).split(",") if x.strip()]


# ---------------------------------------------------------------------------
# One-dimensional discrimination
# ---------------------------------------------------------------------------
def fast_auc(y: np.ndarray, score: np.ndarray) -> float:
    """Rank-formula AUROC (average ranks for ties)."""
    n1 = int(y.sum())
    n0 = int(y.size - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    from scipy.stats import rankdata

    ranks = rankdata(score)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def hanley_se(auc: float, n1: int, n0: int) -> float:
    """Hanley & McNeil (1982) AUROC standard error."""
    if not np.isfinite(auc) or n1 < 1 or n0 < 1:
        return float("nan")
    q1 = auc / (2.0 - auc)
    q2 = 2.0 * auc * auc / (1.0 + auc)
    var = (auc * (1 - auc) + (n1 - 1) * (q1 - auc * auc)
           + (n0 - 1) * (q2 - auc * auc)) / (n1 * n0)
    return float(np.sqrt(max(var, 1e-12)))


def fit_spectrum(X: np.ndarray, max_components: int) -> Tuple[np.ndarray, np.ndarray]:
    """Centre, SVD, return principal scores ``U[:, :k]`` and variance shares."""
    Xc = X.astype(np.float64)
    Xc -= Xc.mean(axis=0, keepdims=True)
    U, s, _ = np.linalg.svd(Xc, full_matrices=False)
    k = min(max_components, s.size)
    U = U[:, :k]
    ss = s[:k] ** 2
    return U, ss / ss.sum()


def scan_spectrum(U: np.ndarray, var_share: np.ndarray, y: np.ndarray,
                  z_thresh: float, p1: float) -> Dict[str, object]:
    """Scan each principal direction against ``y``; return information concentration."""
    k = U.shape[1]
    n1 = int(y.sum())
    n0 = int(y.size - n1)
    aucs = np.full(k, np.nan)
    zs = np.full(k, np.nan)
    bits = np.zeros(k)
    for i in range(k):
        auc = fast_auc(y, U[:, i])
        aucs[i] = auc
        se = hanley_se(max(auc, 1 - auc), n1, n0)
        if not np.isfinite(se) or se <= 0:
            continue
        # A principal direction's sign is arbitrary; fold AUC<0.5 to >0.5.
        a = max(auc, 1.0 - auc)
        z = (a - 0.5) / se
        zs[i] = z
        if z <= 1.0:
            continue
        a_shrunk = 0.5 + (a - 0.5) * (1.0 - 1.0 / (z * z))
        a_shrunk = float(np.clip(a_shrunk, 0.5, 1 - 1e-6))
        bits[i] = max(safe_mi_binormal(a_shrunk, p1), 0.0)

    keep = np.abs(zs) >= z_thresh
    n_sig = int(keep.sum())
    if n_sig == 0 or bits[keep].sum() <= 0:
        d_disc = 0.0
        bit_total = 0.0
    else:
        pi = bits[keep] / bits[keep].sum()
        d_disc = float(np.exp(-(pi * np.log(np.clip(pi, 1e-300, None))).sum()))
        bit_total = float(bits[keep].sum())

    best = int(np.nanargmax(np.abs(aucs - 0.5))) if k else 0

    # Unthresholded variant: debiased signal energy weight (z^2 - 1).
    w = np.where(np.isfinite(zs), np.maximum(zs * zs - 1.0, 0.0), 0.0)
    if w.sum() > 0:
        pw = w / w.sum()
        d_disc_soft = float(np.exp(-(pw * np.log(np.clip(pw, 1e-300, None))).sum()))
    else:
        d_disc_soft = float("nan")

    return {
        "d_disc": d_disc,
        "d_disc_soft": d_disc_soft,
        "w_energy_sum": float(w.sum()),
        "n_sig": n_sig,
        "n_components_scanned": k,
        "bit_total_from_components": bit_total,
        "frac_sig_dirs": n_sig / k if k else float("nan"),
        "top_component_auc_insample": float(max(aucs[best], 1 - aucs[best])) if k else float("nan"),
        "top_component_var_share": float(var_share[best]) if k else float("nan"),
        "var_share_top10": float(var_share[:10].sum()) if k else float("nan"),
    }


def component_scan(X: np.ndarray, y: np.ndarray, max_components: int,
                   z_thresh: float, p1: float) -> Dict[str, object]:
    """One-shot scan (no null) — convenience wrapper."""
    return scan_spectrum(*fit_spectrum(X, max_components), y, z_thresh, p1)


def residual_eff_rank(Xp: np.ndarray, Xl: np.ndarray, alpha: float = 1.0,
                      n_folds: int = 5, seed: int = 0) -> Dict[str, float]:
    """Ridge-regress Xp on Xl; return residual effective rank and R²."""
    Pc = Xp.astype(np.float64)
    Pc -= Pc.mean(axis=0, keepdims=True)
    Lc = Xl.astype(np.float64)
    Lc -= Lc.mean(axis=0, keepdims=True)
    Z = Lc / (Lc.std(axis=0) + 1e-8)

    def _fit(A, Y):
        G = A.T @ A + alpha * np.eye(A.shape[1])
        return np.linalg.solve(G, A.T @ Y)

    B = _fit(Z, Pc)
    R = Pc - Z @ B
    eff = effective_rank(torch.from_numpy(R.astype(np.float32)), center=True)["eff_rank"]
    tot = float((Pc * Pc).sum())
    r2_in = 1.0 - float((R * R).sum()) / tot if tot > 0 else float("nan")

    perm = np.random.default_rng(seed).permutation(Pc.shape[0])
    chunks = np.array_split(perm, n_folds)
    pred = np.zeros_like(Pc)
    for test in chunks:
        tr = np.setdiff1d(perm, test, assume_unique=True)
        if tr.size <= 1 or test.size == 0:
            pred[test] = 0.0
            continue
        bt = _fit(Z[tr], Pc[tr])
        pred[test] = Z[test] @ bt
    r2_cv = 1.0 - float(((Pc - pred) ** 2).sum()) / tot if tot > 0 else float("nan")
    return {"resid_eff_rank": float(eff), "r2_insample": r2_in, "r2_cv": r2_cv}


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------
def capture_shard(shard: dict, args, cache, device,
                  labels: np.ndarray) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Capture the val-row readout representations of one shard."""
    model, hidden = load_shard_model(shard, cache, device)
    val_rows = np.asarray(shard["val_rows"], dtype=np.int64)
    rng = np.random.default_rng(args.sample_rng + int(shard["seed"]))
    if len(val_rows) > args.n_rows:
        val_rows = np.sort(rng.choice(val_rows, size=args.n_rows, replace=False))

    box: Dict[str, torch.Tensor] = {}
    head = model.classifier[0]
    handle = head.register_forward_pre_hook(
        lambda _m, inp: box.__setitem__("combined", inp[0].detach()))

    bag: Dict[str, List[np.ndarray]] = {k: [] for k in TARGETS}
    try:
        for rows in batch_slices(val_rows, args.batch_size):
            P, L, pm, lm = get_batch(cache, rows, device)
            box.clear()
            with torch.no_grad():
                model(P, L, pm, lm)
            comb = box["combined"].float().cpu().numpy()
            bag["protein_pooled"].append(comb[:, :hidden])
            bag["ligand_pooled"].append(comb[:, hidden:])
            bag["combined"].append(comb)
    finally:
        handle.remove()
        del model
        torch.cuda.empty_cache()

    mats = {k: np.concatenate(v, axis=0) for k, v in bag.items() if v}
    return mats, labels[val_rows]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run(
    runs_root: str = DEFAULT_RUNS_ROOT,
    split: str = DEFAULT_SPLIT,
    run_pattern: Optional[str] = None,
    feature_cache: str = DEFAULT_FEATURE_CACHE,
    dataset_path: str = DEFAULT_DATASET,
    out_dir: str = "reports/discriminative_rank",
    seeds: str = "1,2,3,4,5",
    n_rows: int = 1536,
    batch_size: int = 128,
    max_components: int = 200,
    z_thresh: float = 2.0,
    null_reps: int = 20,
    null_rng: int = 0,
    resid_alpha: float = 1.0,
    gpu: int = 0,
    device: str = "auto",
    gpu_fraction: float = 0.35,
    sample_rng: int = 0,
    smoke: bool = False,
    command: Optional[str] = None,
) -> Dict[str, object]:
    """Run the discriminative effective-rank probe."""
    from types import SimpleNamespace

    if smoke:
        n_rows = min(n_rows, 192)
        seeds = "1"

    out_path = ensure_dir(out_dir)
    torch_device = resolve_device(gpu=gpu, device_arg=device)
    if torch_device.type == "cuda" and 0 < gpu_fraction < 1:
        torch.cuda.set_per_process_memory_fraction(
            float(gpu_fraction), torch_device.index or 0)
        log(f"[gpu] {torch_device} capped at {gpu_fraction:.0%}")

    cache = load_feature_cache(feature_cache)
    labels = load_labels(cache, dataset_path)
    shard_list = shards_for(runs_root, split, run_pattern, seed_list(seeds))
    log(f"shards = {len(shard_list)}，阳性率 = {labels.mean():.4f}")

    args = SimpleNamespace(
        n_rows=n_rows, batch_size=batch_size, sample_rng=sample_rng,
        max_components=max_components, z_thresh=z_thresh,
        null_reps=null_reps, null_rng=null_rng, resid_alpha=resid_alpha,
    )

    t0 = time.time()
    rows: List[dict] = []
    null_rows: List[dict] = []

    for shard in shard_list:
        mats, y = capture_shard(shard, args, cache, torch_device, labels)
        p1 = float(y.mean())
        if "protein_pooled" not in mats:
            log(f"[skip] {shard['shard']}: 没有采集到表示")
            continue

        rec: Dict[str, object] = {"seed": int(shard["seed"]), "fold": int(shard["fold"]),
                                  "shard": shard["shard"], "n_rows": int(y.size), "p1": p1}
        rng = np.random.default_rng(args.null_rng + int(shard["seed"]))
        for name, X in mats.items():
            U, vs = fit_spectrum(X, args.max_components)
            res = scan_spectrum(U, vs, y, args.z_thresh, p1)
            d_eff = effective_rank(torch.from_numpy(X), center=True)["eff_rank"]
            rec.update({f"{name}.{k}": v for k, v in res.items()})
            rec[f"{name}.dim"] = int(X.shape[1])
            rec[f"{name}.eff_rank"] = float(d_eff)
            rec[f"{name}.disc_over_eff"] = (res["d_disc"] / d_eff) if d_eff > 0 else float("nan")
            rec[f"{name}.bit_per_effdim"] = (
                res["bit_total_from_components"] / d_eff if d_eff > 0 else float("nan"))

            if args.null_reps <= 0:
                continue
            # Permutation null: reuse the (y-independent) SVD, recompute AUC only.
            nulls = []
            for b in range(args.null_reps):
                yp = y[rng.permutation(y.size)]
                nr = scan_spectrum(U, vs, yp, args.z_thresh, float(yp.mean()))
                nulls.append(nr)
                null_rows.append({"seed": int(shard["seed"]), "fold": int(shard["fold"]),
                                  "shard": shard["shard"], "rep": b,
                                  "representation": name,
                                  "d_disc": nr["d_disc"], "n_sig": nr["n_sig"],
                                  "d_disc_soft": nr["d_disc_soft"],
                                  "bit_total_from_components": nr["bit_total_from_components"],
                                  "top_component_auc_insample": nr["top_component_auc_insample"]})
            nd = pd.DataFrame(nulls)
            nm = float(nd["d_disc"].mean())
            ns = float(nd["d_disc"].std(ddof=0))
            rec[f"{name}.d_disc_null_mean"] = nm
            rec[f"{name}.d_disc_null_p95"] = float(np.percentile(nd["d_disc"], 95))
            rec[f"{name}.d_disc_excess"] = res["d_disc"] - nm
            rec[f"{name}.d_disc_z"] = (res["d_disc"] - nm) / ns if ns > 0 else float("nan")
            rec[f"{name}.d_disc_soft_null_mean"] = float(nd["d_disc_soft"].mean())
            rec[f"{name}.d_disc_soft_null_p95"] = float(
                np.percentile(nd["d_disc_soft"].dropna(), 95)) if nd["d_disc_soft"].notna().any() else float("nan")
            rec[f"{name}.n_sig_null_mean"] = float(nd["n_sig"].mean())
            rec[f"{name}.n_sig_null_p95"] = float(np.percentile(nd["n_sig"], 95))
            rec[f"{name}.n_sig_excess"] = res["n_sig"] - rec[f"{name}.n_sig_null_mean"]
            ta_nm = float(nd["top_component_auc_insample"].mean())
            rec[f"{name}.top_auc_null_mean"] = ta_nm
            rec[f"{name}.top_auc_excess"] = res["top_component_auc_insample"] - ta_nm
            rec[f"{name}.bit_null_mean"] = float(nd["bit_total_from_components"].mean())
            rec[f"{name}.bit_excess"] = (res["bit_total_from_components"]
                                          - rec[f"{name}.bit_null_mean"])

        # Conditional effective dimension: protein_pooled given ligand_pooled
        if "protein_pooled" in mats and "ligand_pooled" in mats:
            for k, v in residual_eff_rank(mats["protein_pooled"], mats["ligand_pooled"],
                                          args.resid_alpha).items():
                rec[f"protein_given_ligand.{k}"] = v
            for k, v in residual_eff_rank(mats["ligand_pooled"], mats["protein_pooled"],
                                          args.resid_alpha).items():
                rec[f"ligand_given_protein.{k}"] = v
        rows.append(rec)
        log(f"[done] {shard['shard']}")

    log(f"全部完成，用时 {time.time() - t0:.1f}s")
    if not rows:
        raise SystemExit("没有采集到任何表示")

    df = pd.DataFrame(rows)
    df.to_csv(out_path / "discriminative_per_shard.csv", index=False)

    # Summary
    summary_rows: List[dict] = []
    for name in TARGETS:
        cols = [c for c in df.columns if c.startswith(f"{name}.")]
        if not cols:
            continue
        row = {"representation": name}
        for c in cols:
            short = c.split(".", 1)[1]
            row[f"{short}_mean"] = float(df[c].mean())
            row[f"{short}_std"] = float(df[c].std())
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_path / "discriminative_summary.csv", index=False)

    null_df = pd.DataFrame(null_rows) if null_rows else pd.DataFrame()
    if len(null_df):
        null_df.to_csv(out_path / "null_distribution.csv", index=False)

    payload: Dict[str, object] = {
        "config": {
            "split": split, "runs_root": runs_root,
            "n_rows_per_shard": n_rows, "shards": len(shard_list),
            "max_components": max_components, "z_thresh": z_thresh,
            "note": "d_disc 与 bit 都是 I(Z;Y) 的 binormal 代理；主方向是无监督 PCA",
        },
        "summary": summary.to_dict(orient="records"),
    }
    if len(null_df):
        payload["null"] = (
            null_df.groupby("representation")
            .agg(d_disc_mean=("d_disc", "mean"),
                 d_disc_p95=("d_disc", lambda s: float(np.percentile(s, 95))),
                 n_sig_mean=("n_sig", "mean"),
                 n_sig_p95=("n_sig", lambda s: float(np.percentile(s, 95))))
            .reset_index().to_dict(orient="records"))
    write_json(out_path / schema.SUMMARY_FILENAME, payload)
    schema.write_manifest(
        out_path,
        schema.build_manifest(
            "discriminative_rank",
            probe="discriminative_rank",
            config={
                "n_rows_per_shard": n_rows, "batch_size": batch_size,
                "max_components": max_components, "z_thresh": z_thresh,
                "null_reps": null_reps, "null_rng": null_rng,
                "resid_alpha": resid_alpha, "sample_rng": sample_rng,
                "seeds": seed_list(seeds), "smoke": bool(smoke),
            },
            command=command,
            inputs={
                "runs_root": runs_root, "split": split,
                "feature_cache": feature_cache, "dataset_path": dataset_path,
            },
        ),
    )

    lines = [
        "# 判别有效秩",
        "",
        f"> 由 `tools/discriminative_rank.py` 生成。split = `{split}`，"
        f"shards = {len(shard_list)}，每 shard 采样 {n_rows} 行，"
        f"z 阈值 {z_thresh}，最多 {max_components} 个主方向。",
        "> 主方向是无监督 PCA；每条主方向单独做一维判别。",
        "",
        "| 表示 | dim | d_eff（方差） | d_disc（阈值） | d_disc_soft（无阈值） | d_disc/d_eff | n_sig | bit 合计 | bit/eff-dim |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"| `{r['representation']}` | {int(r['dim_mean'])} | "
            f"{r['eff_rank_mean']:.1f} | {r['d_disc_mean']:.1f}±{r['d_disc_std']:.1f} | "
            f"{r['d_disc_soft_mean']:.1f} | "
            f"{r['disc_over_eff_mean']:.3f} | {r['n_sig_mean']:.1f} | "
            f"{r['bit_total_from_components_mean']:.4f} | "
            f"{r['bit_per_effdim_mean']:.5f} |")

    if "protein_given_ligand.resid_eff_rank" in df:
        lines += [
            "",
            "## 条件有效维",
            "",
            "用一侧的 pooled 表示岭回归另一侧，看残差还剩多少自由度。",
            "",
            "| 量 | 均值 ± SD | 含义 |",
            "|---|---|---|",
            f"| `protein_given_ligand.resid_eff_rank` | "
            f"{df['protein_given_ligand.resid_eff_rank'].mean():.1f} ± "
            f"{df['protein_given_ligand.resid_eff_rank'].std():.1f} | "
            f"回归掉配体侧后，蛋白侧剩余的有效维 |",
            f"| `protein_given_ligand.r2_cv` | "
            f"{df['protein_given_ligand.r2_cv'].mean():.3f} ± "
            f"{df['protein_given_ligand.r2_cv'].std():.3f} | "
            f"**行级交叉验证**的 R²（可引用） |",
            f"| `protein_given_ligand.r2_insample` | "
            f"{df['protein_given_ligand.r2_insample'].mean():.3f} ± "
            f"{df['protein_given_ligand.r2_insample'].std():.3f} | "
            f"样本内 R²（过参数化时会接近 1，**不可引用**） |",
            f"| `ligand_given_protein.resid_eff_rank` | "
            f"{df['ligand_given_protein.resid_eff_rank'].mean():.1f} ± "
            f"{df['ligand_given_protein.resid_eff_rank'].std():.1f} | "
            f"回归掉蛋白侧后，配体侧剩余的有效维 |",
            f"| `ligand_given_protein.r2_cv` | "
            f"{df['ligand_given_protein.r2_cv'].mean():.3f} ± "
            f"{df['ligand_given_protein.r2_cv'].std():.3f} | 同行级 CV R² |",
        ]

    if len(null_df):
        lines += [
            "",
            "## 零假设对比（每个 shard 行置换 y，复用同一 SVD）",
            "",
            "这一张才是**可引用**的表。上面那张是未校正的观测值。",
            "",
            "| 表示 | d_disc 观测 | d_disc null | null p95 | z | d_disc_soft 观测 | d_disc_soft null p95 | n_sig 观测 | n_sig null | 最强AUC 观测 | 最强AUC null |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for _, r in summary.iterrows():
            n = r["representation"]
            if "d_disc_null_mean_mean" not in summary.columns or not np.isfinite(
                    r.get("d_disc_null_mean_mean", np.nan)):
                continue
            lines.append(
                f"| `{n}` | {r['d_disc_mean']:.2f} | "
                f"{r['d_disc_null_mean_mean']:.2f} | "
                f"{r['d_disc_null_p95_mean']:.2f} | "
                f"{r['d_disc_z_mean']:.2f} | "
                f"{r['d_disc_soft_mean']:.2f} | "
                f"{r['d_disc_soft_null_p95_mean']:.2f} | "
                f"{r['n_sig_mean']:.1f} | {r['n_sig_null_mean_mean']:.1f} | "
                f"{r['top_component_auc_insample_mean']:.3f} | "
                f"{r['top_auc_null_mean_mean']:.3f} |")
        lines += [
            "",
            "**只有 `z ≥ 2` 且 `n_sig 观测 > null p95` 时，``n_sig`` 才可引用。**",
            "若 `z < 2`，连 `d_disc` 也只能读作「与噪声不可区分」。",
        ]

    lines += [
        "",
        "## 读这个表的红线",
        "",
        "- `d_disc` 依赖 `--max_components`：主方向按方差降序，尾部方向方差极小、",
        "  AUC 由噪声主导。**换上限会改变 d_disc**，报告里必须写明上限。",
        "- `top_component_auc_insample` 与 `bit_total_from_components` 都是**样本内**量：",
        "  方向选择本身用到了 y（在 K 个方向里挑最强），所以有**系统性的乐观偏差**。",
        "  K 越大偏差越大。只能读它们减掉 null 之后的差（`*_excess`）。",
        "- `bit_total_from_components` 是**逐方向独立**的 bit 之和，方向上不正交于标签，",
        "  所以它**不是** `I(Z;Y)`。它通常**高于** `layerwise_information.py` 的 ridge 读数，",
        "  高出的部分就是选择偏差，**不得**当作「逐层表低估了信息」。",
        "- `n_sig` 在 `K` 个方向上用 `|z| ≥ 2` 筛选，纯噪声期望就会给出 `0.05K` 个。",
        "  所以**没有 null 对比的 `n_sig` 毫无意义**。",
        "- `d_disc` 小或低于 null **不等于没有信息**：它只说明信息**不集中在少",
        "  数主方向上**（弥散型）。区分这两种情形靠 `d_disc_soft` 与",
        "  `bit_excess`：若 `d_disc_soft` 显著大于 `d_disc_soft null p95`，则信息是",
        "  以「很多弱方向」形式存在的，此时任何「有效秩很小」的叙述都是错的。",
        "- **反过来的陷阱**：`d_disc_soft` 是**归一化**参与比，纯噪声方向上也能",
        "  给出大值。所以 `d_disc_soft` **大不代表有信息**，它**不能单独引用**；",
        "  必须连同 `bit_excess` 一起读（后者才是「确实有信号」的证据）。",
        "- 二分类下 LDA 只有 1 维，所以这里刻意用 PCA + 一维判别，**不是** LDA。",
        "",
    ]
    (out_path / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    print()
    print(summary.to_string(index=False))
    print(f"\n写出 → {out_path}")
    return payload


__all__ = [
    "DEFAULT_DATASET",
    "DEFAULT_FEATURE_CACHE",
    "DEFAULT_RUNS_ROOT",
    "DEFAULT_SPLIT",
    "TARGETS",
    "capture_shard",
    "component_scan",
    "fast_auc",
    "fit_spectrum",
    "hanley_se",
    "residual_eff_rank",
    "run",
    "scan_spectrum",
    "seed_list",
]
