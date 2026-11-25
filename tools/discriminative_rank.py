#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""判别有效秩：标签信息分布在**几个主方向**上？

WHY THIS EXISTS
---------------
`effective_rank.py` 的 77.7/256 是**方差谱**的参与比 —— 它对标签完全无感。
"77.7 维里有几维真的在决定 y" 这个问题，现有工具一个也回答不了。
本脚本补这一格（`reports/INTERPRETABILITY_FRAMEWORK.md` §3.2(a)）。

两件事必须分开：

    d_eff   方差谱的参与比          "表示铺开在多少个方向上"
    d_disc  标签信息谱的参与比      "预测 y 的信息铺开在多少个方向上"

若 ``d_disc ≪ d_eff``，说明绝大多数有效方差方向与任务是**正交**的 —— 这才是
"容量过剩"这个词在证据层面的正确用法。

DEFINITION
----------
对中心化后的 ``X (n, d)`` 做 SVD，得成分得分 ``t_i = X v_i``（第 i 个主方向）。
每个成分单独对 y 做一维判别，得到 ``AUC_i``；用 Hanley–McNeil 标准误把它折算成
z 值，再对 AUC 做偏倚校正（James–Stein 式收缩）

    z_i          = (AUC_i − 0.5) / SE_i
    AUC_i^shrunk = 0.5 + (AUC_i − 0.5)(1 − 1/z_i²)     (|z_i| > 1)
    bit_i        = mi_binormal(AUC_i^shrunk, p1)

只保留 ``|z_i| ≥ z_thresh`` 的成分（默认 2.0），在其上归一化

    π_i = bit_i / Σ_j bit_j
    d_disc = exp( −Σ_i π_i log π_i )

读数：信息集中在 1 个方向 ⇒ ``d_disc ≈ 1``；均匀摊在 k 个方向 ⇒ ``≈ k``。

三条附带的量
------------
* ``top_component_auc`` / ``top_component_var_share``：最强单一方向有多强、
  它占多少方差。这是"能不能只用一个方向就拿到大部分信息"的直接回答。
* ``bit_total``：所有显著成分的 bit 之和，和 `layerwise_information.py` 的全
  表示读数可交叉核对（后者用全部方向做 ridge，应该略高）。
* ``resid_eff_rank``：**条件有效维**。把蛋白侧表示对配体侧表示做最小二乘，
  取残差矩阵的 eff_rank。回答"给定配体后，蛋白表示还剩多少自由度"。
  只对成对的 pooled 表示计算。

零假设
------
``--null_reps B`` > 0 时，在一个代表 shard 上对 y 做 B 次行置换，重跑全部成分扫描，
得到 ``d_disc`` / ``n_sig`` 的 null 分布。**没有这一步，``n_sig`` 就不是一个
可引用的数字**（任何谱都总会有几个方向偶然"显著"）。

口径与红线
----------
* 只用 fold 的 val 行；行级随机分折（与 `layerwise_information.py` 一致）。
* 全是 ``I(Z;Y)`` 的 binormal **代理**，不是真互信息。
* 主方向是无监督的（PCA），不是 LDA。二分类下 LDA 只有 1 维，没有意义。
* 成分数上限 ``--max_components``（默认 200）：主方向是降序的，后面的方向
  方差极小、AUC 噪声主导。

USAGE
-----
    python tools/discriminative_rank.py --smoke
    python tools/discriminative_rank.py --seeds 1 --n_rows 512 --out_dir tmp/dr
    python tools/discriminative_rank.py --out_dir reports/discriminative_rank

OUTPUTS
-------
``<out_dir>/discriminative_per_shard.csv``
``<out_dir>/discriminative_summary.csv``
``<out_dir>/null_distribution.csv``      （仅 --null_reps > 0）
``<out_dir>/SUMMARY.json``
``<out_dir>/REPORT.md``
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _instr_common as C  # noqa: E402
from attention_extraction import log  # noqa: E402


# ---------------------------------------------------------------------------
# 一维判别
# ---------------------------------------------------------------------------
def fast_auc(y: np.ndarray, score: np.ndarray) -> float:
    """秩公式 AUROC（平均秩处理 ties），比 sklearn 快两个数量级。"""
    n1 = int(y.sum())
    n0 = int(y.size - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    from scipy.stats import rankdata

    ranks = rankdata(score)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def hanley_se(auc: float, n1: int, n0: int) -> float:
    """Hanley & McNeil (1982) AUROC 标准误。"""
    if not np.isfinite(auc) or n1 < 1 or n0 < 1:
        return float("nan")
    q1 = auc / (2.0 - auc)
    q2 = 2.0 * auc * auc / (1.0 + auc)
    var = (auc * (1 - auc) + (n1 - 1) * (q1 - auc * auc)
           + (n0 - 1) * (q2 - auc * auc)) / (n1 * n0)
    return float(np.sqrt(max(var, 1e-12)))


def fit_spectrum(X: np.ndarray, max_components: int) -> Tuple[np.ndarray, np.ndarray]:
    """中心化后 SVD，返回主方向得分矩阵 U[:, :k] 与各方向方差占比。"""
    Xc = X.astype(np.float64)
    Xc -= Xc.mean(axis=0, keepdims=True)
    U, s, _ = np.linalg.svd(Xc, full_matrices=False)
    k = min(max_components, s.size)
    U = U[:, :k]
    ss = s[:k] ** 2
    return U, ss / ss.sum()


def scan_spectrum(U: np.ndarray, var_share: np.ndarray, y: np.ndarray,
                  z_thresh: float, p1: float) -> Dict[str, object]:
    """给定了主方向得分，对 y 逐方向做一维判别，返回信息谱的参与比。

    与 ``fit_spectrum`` 拆开是为了让置换零假设**复用** SVD —— SVD 与 y 无关，
    20 次置换只需重算 AUC，成本几乎为零。
    """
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
        # 主方向的符号是任意的，把 AUC<0.5 折到 >0.5 一侧
        a = max(auc, 1.0 - auc)
        z = (a - 0.5) / se
        zs[i] = z
        if z <= 1.0:
            continue
        a_shrunk = 0.5 + (a - 0.5) * (1.0 - 1.0 / (z * z))
        a_shrunk = float(np.clip(a_shrunk, 0.5, 1 - 1e-6))
        bits[i] = max(C.safe_mi_binormal(a_shrunk, p1), 0.0)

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

    # 无阈值版本：用「减去一个 SE²」的无偏信号能量作权重。
    # 阈值版（d_disc）在信息**弥散**于很多小方向时会退化为 0，那是「不集中」
    # 不是「没信息」。两个量并排才能分开这两种情形。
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
        # 注意：这是**样本内**最强方向，方向选择本身用了 y ⇒ 有乐观偏差。
        # 可读的量是它减掉置换零假设之后的部分。
        "top_component_auc_insample": float(max(aucs[best], 1 - aucs[best])) if k else float("nan"),
        "top_component_var_share": float(var_share[best]) if k else float("nan"),
        "var_share_top10": float(var_share[:10].sum()) if k else float("nan"),
    }


def component_scan(X: np.ndarray, y: np.ndarray, max_components: int,
                   z_thresh: float, p1: float) -> Dict[str, object]:
    """一次性扫描（无零假设）——保留作便捷入口。"""
    return scan_spectrum(*fit_spectrum(X, max_components), y, z_thresh, p1)


def residual_eff_rank(Xp: np.ndarray, Xl: np.ndarray, alpha: float = 1.0,
                      n_folds: int = 5, seed: int = 0) -> Dict[str, float]:
    """把 Xp 对 Xl 做**岭**回归后的残差 eff_rank，以及样本内 / 交叉验证 R²。

    必须用岭而不是普通最小二乘：``n_rows`` 可能小于 256，普通最小二乘会
    完全插值（残差恒为 0，R² 恒为 1），那是假象不是发现。行级 CV 的 R² 才是
    可引用的量。
    """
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
    eff = C.effective_rank(torch.from_numpy(R.astype(np.float32)), center=True)["eff_rank"]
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
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="判别有效秩：标签信息分布在几个主方向上",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--runs_root", default=C.DEFAULT_RUNS_ROOT)
    p.add_argument("--split", default=C.DEFAULT_SPLIT)
    p.add_argument("--run_pattern", default=None)
    p.add_argument("--feature_cache", default=C.DEFAULT_FEATURE_CACHE)
    p.add_argument("--dataset_path", default=C.DEFAULT_DATASET)
    p.add_argument("--out_dir", default="reports/discriminative_rank")
    p.add_argument("--seeds", default="1,2,3,4,5")
    p.add_argument("--n_rows", type=int, default=1536)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--max_components", type=int, default=200)
    p.add_argument("--z_thresh", type=float, default=2.0)
    p.add_argument("--null_reps", type=int, default=20,
                   help=">0 时在每个 shard 上做行置换零假设（强烈建议保留）")
    p.add_argument("--null_rng", type=int, default=0)
    p.add_argument("--resid_alpha", type=float, default=1.0,
                   help="条件有效维的岭正则强度")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--gpu_fraction", type=float, default=0.35)
    p.add_argument("--sample_rng", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    return p


# ---------------------------------------------------------------------------
# 采集
# ---------------------------------------------------------------------------
TARGETS = ("protein_pooled", "ligand_pooled", "combined")


def capture_shard(shard: dict, args, cache, device,
                  labels: np.ndarray) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """取一个 shard 的 val 行表示（只取 TARGETS + 两个 input 作参照）。"""
    model, hidden = C.load_shard_model(shard, cache, device)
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
        for rows in C.batch_slices(val_rows, args.batch_size):
            P, L, pm, lm = C.get_batch(cache, rows, device)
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
# 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    args = build_parser().parse_args()
    if args.smoke:
        args.n_rows = min(args.n_rows, 192)
        args.seeds = "1"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = C.resolve_device(args.gpu, args.device, args.gpu_fraction)
    cache = C.get_feature_cache(args.feature_cache)
    labels = C.load_labels(cache, args.dataset_path)
    shards = C.shards_for(args.runs_root, args.split, args.run_pattern,
                          C.seed_list(args.seeds))
    log(f"shards = {len(shards)}，阳性率 = {labels.mean():.4f}")

    t0 = time.time()
    rows: List[dict] = []
    null_rows: List[dict] = []

    for shard in shards:
        mats, y = capture_shard(shard, args, cache, device, labels)
        p1 = float(y.mean())
        if "protein_pooled" not in mats:
            log(f"[skip] {shard['shard']}: 没有采集到表示")
            continue

        rec = {"seed": int(shard["seed"]), "fold": int(shard["fold"]),
               "shard": shard["shard"], "n_rows": int(y.size), "p1": p1}
        rng = np.random.default_rng(args.null_rng + int(shard["seed"]))
        for name, X in mats.items():
            U, vs = fit_spectrum(X, args.max_components)
            res = scan_spectrum(U, vs, y, args.z_thresh, p1)
            d_eff = C.effective_rank(torch.from_numpy(X), center=True)["eff_rank"]
            rec.update({f"{name}.{k}": v for k, v in res.items()})
            rec[f"{name}.dim"] = int(X.shape[1])
            rec[f"{name}.eff_rank"] = float(d_eff)
            rec[f"{name}.disc_over_eff"] = (res["d_disc"] / d_eff) if d_eff > 0 else float("nan")
            rec[f"{name}.bit_per_effdim"] = (
                res["bit_total_from_components"] / d_eff if d_eff > 0 else float("nan"))

            if args.null_reps <= 0:
                continue
            # 置换零假设：复用同一个 SVD（它与 y 无关），只重算 AUC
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

        # 条件有效维：protein_pooled 对 ligand_pooled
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
    df.to_csv(out_dir / "discriminative_per_shard.csv", index=False)

    # 汇总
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
    summary.to_csv(out_dir / "discriminative_summary.csv", index=False)

    null_df = pd.DataFrame(null_rows) if null_rows else pd.DataFrame()
    if len(null_df):
        null_df.to_csv(out_dir / "null_distribution.csv", index=False)

    payload: Dict[str, object] = {
        "config": {
            "split": args.split, "runs_root": args.runs_root,
            "n_rows_per_shard": args.n_rows, "shards": len(shards),
            "max_components": args.max_components, "z_thresh": args.z_thresh,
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
    C.write_json(out_dir / "SUMMARY.json", payload)

    lines = [
        "# 判别有效秩",
        "",
        f"> 由 `tools/discriminative_rank.py` 生成。split = `{args.split}`，"
        f"shards = {len(shards)}，每 shard 采样 {args.n_rows} 行，"
        f"z 阈值 {args.z_thresh}，最多 {args.max_components} 个主方向。",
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
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    print()
    print(summary.to_string(index=False))
    print(f"\n写出 → {out_dir}")


if __name__ == "__main__":
    main()
