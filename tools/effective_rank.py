#!/usr/bin/env python
"""读出层有效秩（effective rank）测量 —— 纯零成本分析，不涉及任何重训练。

目的
----
回答“hidden_dim=256 的读出向量是否存在严重维度冗余/塌缩”，即模型是否用了远小于
名义容量的自由度来表达蛋白-配体关系。若有效秩远小于 256，说明容量过剩；若有效秩
已接近 256，说明瓶颈在别处（数据量 / 归纳偏置），而不是容量。

**本脚本只分析已有的 25 个 checkpoint（5 seed × 5 fold, hidden_dim=256）。**
hidden_dim ∈ {64, 128} 的容量扫描需要重新训练，属于另一项（见 plans/P3），不在此处。

方法
----
在分类头输入端挂钩子（``model.classifier`` 的 forward_pre_hook），拿到
``combined = [protein_pooled ; ligand_pooled]``（各 256 维），对 fold 的 val 子集
（默认 2048 行）做 SVD，用 Roy & Vetterli (2007) 的谱熵定义：

    p_i = s_i / Σ_j s_j
    eff_rank = exp( -Σ_i p_i log p_i )

同时给出：
  * ``eff_rank_centered``：先减均值再算（反映**表征坍缩**，报告主口径）
  * ``eff_rank_raw``：不减均值（含均值方向，会偏高）
  * ``rank90 / rank95``：累计方差解释到 90% / 95% 所需的维数
  * 平均两两余弦 ``mean_pairwise_cosine``：各向异性/坍缩的直接指标
  * 原始输入特征（ProtT5 1024 维、ChemBERTa 384 维）做掩码均值后的同口径数值，
    作为“模型是否在压缩输入”的参照

输出（与遮挡归因完全隔离）
----
    reports/effective_rank/effrank_per_model.csv
    reports/effective_rank/SUMMARY.json
    reports/effective_rank/effrank_distribution.png
    reports/effective_rank/REPORT.md

用法
----
    python tools/effective_rank.py --gpu 0
    python tools/effective_rank.py --gpu 0 --n_rows 512 --smoke
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import attention_extraction as AE  # noqa: E402
from models import ProteinLigandInteractionModel  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 有效秩
# ---------------------------------------------------------------------------
def effective_rank(x: torch.Tensor, center: bool = True) -> Dict[str, float]:
    """对 (n, d) 表征矩阵计算谱熵有效秩与若干秩指标。

    注意：有效秩的上界是 ``min(n - 1, d)``（中心化后）。因此 ``n_rows`` 必须
    显著大于 ``d``，否则测到的是样本量而不是模型容量。本脚本默认 2048，
    远大于 hidden_dim=256，结论可靠。
    """
    x = x.to(torch.float32)
    if center:
        x = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)                      # 降序奇异值
    s = s[s > 0]
    if s.numel() == 0:
        return {"eff_rank": float("nan"), "rank90": 0, "rank95": 0, "n_sv": 0}
    p = s / s.sum()
    entropy = -(p * torch.log(p)).sum()
    eff = float(torch.exp(entropy))
    var = s * s
    cum = torch.cumsum(var, dim=0) / var.sum()
    rank90 = int(torch.searchsorted(cum, torch.tensor(0.90)) + 1)
    rank95 = int(torch.searchsorted(cum, torch.tensor(0.95)) + 1)
    return {"eff_rank": eff, "rank90": rank90, "rank95": rank95, "n_sv": int(s.numel())}


def mean_pairwise_cosine(x: torch.Tensor, n_pairs: int = 20_000,
                         generator: torch.Generator | None = None) -> float:
    """平均两两余弦（各向异性指标）。

    采用**随机抽样成对**而不是构造 n×n Gram 矩阵：n=2048 时 Gram 需要
    2048²×8 B ≈ 33 MB，看似可行，但随机对抽样是无偏的、内存恒定，且完全
    避开 BLAS 矩阵乘（本机 BLAS dot 有约 100 倍异常慢速）。
    """
    x = x.to(torch.float32)
    n = x.shape[0]
    if n < 2:
        return float("nan")
    x = x / x.norm(dim=1, keepdim=True).clamp(min=1e-12)
    idx = torch.randint(0, n, (n_pairs, 2), generator=generator, device=x.device)
    keep = idx[:, 0] != idx[:, 1]
    idx = idx[keep]
    if idx.shape[0] == 0:
        return float("nan")
    # 逐元素乘 + sum(dim=1)，不用 mm/matmul
    sim = (x[idx[:, 0]] * x[idx[:, 1]]).sum(dim=1)
    return float(sim.mean())


def masked_mean_np(feat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(n, L, D) + (n, L) -> (n, D)：只在有效位置上求平均（纯 numpy 广播）。"""
    w = mask[..., None].astype(np.float32)
    denom = np.clip(w.sum(axis=1), 1.0, None)
    return (feat * w).sum(axis=1) / denom


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="读出层有效秩测量（零成本，不重训）")
    ap.add_argument("--runs_root", default="runs_poolfix")
    ap.add_argument("--split", default="sequence")
    ap.add_argument("--feature_cache_path", default="data/Origin_data_features.npz")
    ap.add_argument("--out_dir", default="reports/effective_rank")
    ap.add_argument("--n_rows", type=int, default=2048, help="每个 fold 抽取的 val 行数")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--sample_rng", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.n_rows = min(args.n_rows, 256)

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    log(f"device = {device}")

    runs: Dict[int, str] = {}
    for cand in sorted(glob.glob(os.path.join(args.runs_root, f"{args.split}_cv_seed*_*"))):
        if not os.path.isdir(cand) or not os.path.isfile(os.path.join(cand, "folds.json")):
            continue
        seed = int(os.path.basename(cand).split("seed")[1].split("_")[0])
        runs[seed] = cand          # 排序后覆盖 => 取每个 seed 最新的 run
    if not runs:
        raise FileNotFoundError(f"在 {args.runs_root} 下没找到 {args.split}_cv_seed* 运行目录")
    log(f"seeds = {sorted(runs)}")

    cache = AE.load_feature_cache(args.feature_cache_path)
    pf, lf = cache["protein"], cache["ligand"]
    pma, lma = cache["protein_mask"], cache["ligand_mask"]
    pind, lind = cache["protein_indices"], cache["ligand_indices"]

    rng = np.random.default_rng(args.sample_rng)
    rows_out: List[dict] = []

    for seed in sorted(runs):
        run_dir = runs[seed]
        with open(os.path.join(run_dir, "metrics.json"), "r", encoding="utf-8") as f:
            metrics = json.load(f)
        hparams = dict(metrics.get("model_hparams") or {})
        if not hparams:
            hparams = dict(AE.build_arch_config(metrics.get("config", {})))
            hparams["protein_embed_dim"] = pf.shape[-1]
            hparams["ligand_embed_dim"] = lf.shape[-1]
        hidden_dim = int(hparams["hidden_dim"])
        with open(os.path.join(run_dir, "folds.json"), "r", encoding="utf-8") as f:
            folds = json.load(f)

        for key, body in folds.items():
            fid = int(key.split("_")[-1])
            val = np.asarray(body["val"], dtype=np.int64)
            take = val if len(val) <= args.n_rows else rng.choice(val, size=args.n_rows,
                                                                 replace=False)
            take = np.sort(take)

            model = ProteinLigandInteractionModel(**hparams).to(device)
            state = torch.load(os.path.join(run_dir, f"fold_{fid}.pt"), map_location=device)
            if isinstance(state, dict) and "model_state_dict" in state:
                state = state["model_state_dict"]
            model.load_state_dict(state)
            model.eval()

            chunk = {}
            handle = model.classifier.register_forward_pre_hook(
                lambda mod, inp: chunk.__setitem__("combined", inp[0].detach()))

            combined, prot_mean, lig_mean = [], [], []
            with torch.no_grad():
                for s in range(0, len(take), args.batch_size):
                    b = take[s:s + args.batch_size]
                    P = torch.as_tensor(pf[pind[b]], dtype=torch.float32, device=device)
                    L = torch.as_tensor(lf[lind[b]], dtype=torch.float32, device=device)
                    pm = torch.as_tensor(pma[pind[b]], dtype=torch.bool, device=device)
                    lm = torch.as_tensor(lma[lind[b]], dtype=torch.bool, device=device)
                    model(P, L, pm, lm)
                    combined.append(chunk["combined"].cpu())
                    # 输入侧的参照：掩码均值
                    prot_mean.append(masked_mean_np(pf[pind[b]], pma[pind[b]]))
                    lig_mean.append(masked_mean_np(lf[lind[b]], lma[lind[b]]))
            handle.remove()
            del model
            torch.cuda.empty_cache()

            C = torch.cat(combined, dim=0)
            Pp, Ll_ = C[:, :hidden_dim], C[:, hidden_dim:]
            Pr = torch.as_tensor(np.concatenate(prot_mean), dtype=torch.float32)
            Lr = torch.as_tensor(np.concatenate(lig_mean), dtype=torch.float32)

            for name, mat, ambient in [
                ("protein_pooled", Pp, hidden_dim),
                ("ligand_pooled", Ll_, hidden_dim),
                ("combined", C, 2 * hidden_dim),
                ("input_protein_masked_mean", Pr, Pr.shape[1]),
                ("input_ligand_masked_mean", Lr, Lr.shape[1]),
            ]:
                er_c = effective_rank(mat, center=True)
                er_r = effective_rank(mat, center=False)
                rows_out.append({
                    "seed": seed, "fold": fid, "run_dir": os.path.basename(run_dir),
                    "hidden_dim": hidden_dim, "representation": name,
                    "ambient_dim": int(ambient), "n_rows": int(mat.shape[0]),
                    "eff_rank_centered": er_c["eff_rank"],
                    "eff_rank_raw": er_r["eff_rank"],
                    "rank90": er_c["rank90"], "rank95": er_c["rank95"],
                    "eff_rank_ratio": er_c["eff_rank"] / ambient,
                    "mean_pairwise_cosine": mean_pairwise_cosine(mat),
                })
            log(f"seed {seed} fold {fid}: protein eff_rank "
                f"{rows_out[-5]['eff_rank_centered']:.1f}/{hidden_dim}, "
                f"ligand {rows_out[-4]['eff_rank_centered']:.1f}/{hidden_dim}, "
                f"combined {rows_out[-3]['eff_rank_centered']:.1f}/{2*hidden_dim}, "
                f"input_protein {rows_out[-2]['eff_rank_centered']:.1f}/{Pr.shape[1]}")

    df = pd.DataFrame(rows_out)
    df.to_csv(os.path.join(args.out_dir, "effrank_per_model.csv"), index=False)

    agg = df.groupby("representation").agg(
        ambient_dim=("ambient_dim", "first"),
        eff_rank_centered_mean=("eff_rank_centered", "mean"),
        eff_rank_centered_std=("eff_rank_centered", "std"),
        eff_rank_raw_mean=("eff_rank_raw", "mean"),
        rank90_mean=("rank90", "mean"),
        rank95_mean=("rank95", "mean"),
        eff_rank_ratio_mean=("eff_rank_ratio", "mean"),
        mean_pairwise_cosine=("mean_pairwise_cosine", "mean"),
        n_models=("seed", "size"),
    ).reset_index()

    summary = {
        "config": {
            "runs_root": args.runs_root, "split": args.split,
            "n_rows_per_fold": args.n_rows, "hidden_dim": int(df["hidden_dim"].iloc[0]),
            "eff_rank_upper_bound": f"min(n_rows-1, ambient_dim) = {min(args.n_rows - 1, int(df['ambient_dim'].max()))}",
            "note": "仅分析已有 hidden_dim=256 模型；容量扫描(hd=64/128)需重训，未执行",
        },
        "per_representation": agg.to_dict(orient="records"),
        "verdict": {},
    }
    def get(rep, col):
        v = agg.loc[agg["representation"] == rep, col]
        return float(v.iloc[0]) if len(v) else float("nan")

    hd = summary["config"]["hidden_dim"]
    pr_eff = get("protein_pooled", "eff_rank_centered_mean")
    li_eff = get("ligand_pooled", "eff_rank_centered_mean")
    in_p = get("input_protein_masked_mean", "eff_rank_centered_mean")
    in_l = get("input_ligand_masked_mean", "eff_rank_centered_mean")
    summary["verdict"] = {
        "protein_pooled_eff_rank": pr_eff, "hidden_dim": hd,
        "protein_pooled_utilisation": pr_eff / hd,
        "ligand_pooled_eff_rank": li_eff,
        "ligand_pooled_utilisation": li_eff / hd,
        "input_protein_eff_rank": in_p, "input_ligand_eff_rank": in_l,
        "interpretation": (
            "有效秩接近 hidden_dim ⇒ 读出向量容量被基本用满，不存在严重维度坍缩；"
            "有效秩远小于 hidden_dim ⇒ 存在显著冗余，容量不是瓶颈。"
        ),
    }
    with open(os.path.join(args.out_dir, "SUMMARY.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if not args.smoke:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            reps = agg["representation"].tolist()
            fig, ax = plt.subplots(figsize=(7.6, 4.6))
            ax.barh(reps, agg["eff_rank_centered_mean"], xerr=agg["eff_rank_centered_std"],
                    color="tab:blue", alpha=0.8)
            for i, (r, a) in enumerate(zip(agg["eff_rank_centered_mean"], agg["ambient_dim"])):
                ax.text(r + 3, i, f"{r:.1f}/{a}", va="center", fontsize=8)
            ax.set_xlabel("Effective rank (spectral entropy, Roy & Vetterli 2007)")
            ax.set_title("Effective rank of readout representations (mean +- std over 25 checkpoints)")
            ax.grid(axis="x", alpha=0.3)
            fig.tight_layout()
            fig.savefig(os.path.join(args.out_dir, "effrank_distribution.png"), dpi=160)
            plt.close(fig)
            log("已出图")
        except Exception as exc:  # pragma: no cover
            log(f"[warn] 绘图失败: {exc}")

    log("完成")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
