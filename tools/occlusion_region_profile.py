#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""遮挡归因的区域级一致性检验（只读，不重算遮挡）。

背景
----
``tools/occlusion_attribution.py`` 已经写出 ``occlusion_profiles.npz``，其中
``delta_mean[k, s, :]`` 是第 ``k`` 个样本用第 ``s`` 个 seed 的检查点算出的逐残基
遮挡效应谱（前 ``prot_len[k]`` 位有效）。

残基级跨 seed 一致性 r=0.067 很小，但"小"本身不能直接推出"模型没有区域级信号"。
``reports/attn_3splits_s5f5_lastlayer-headmean`` 里的注意力分析给出过一个关键先例：
例：蛋白自注意力残基级 r=0.261，改用 50 残基窗口平均后升到 r=0.501。

**该先例在统计上不成立**，见 ``tools/regional_statistics.py`` 的模块注释：0.501
来自 ceil 分块（末尾部分块被 C 端热点主导）且没有同尺度零假设。用 floor 分块 +
循环平移零假设重算后，自注意力在 w=50 的 r 只有约 0.22，且低于零假设 p95；真正
显著且稳健的尺度是 5~20 残基。因此本脚本给出的"区域级一致性"结论必须与
``reports/attention_scales/summary.json`` 中的修正曲线一起解读，不要单独引用
w=50 的数字。

本脚本对遮挡谱做同一件事：
  1. 在每个样本的有效长度内做长度为 w 的**滑动窗口平均**（步长 w），
     再算跨 seed 的 Pearson r；
  2. 用**循环平移零假设**给出同尺度下的噪声底（保留谱的边际分布与自相关）；
  3. 用 top-5% 残基集合的跨 seed Jaccard 衡量"位置一致性"（纯排序指标）；
  4. 与注意力报告的窗口数字并排输出，方便直接对照。

只依赖 numpy / pandas，不使用 ``@`` 或 ``np.dot``（本机 BLAS 有 ~100x 的
病理性减速，见同项目既有笔记）。

用法::

    python tools/occlusion_region_profile.py \
        --profiles reports/occlusion_attribution/occlusion_profiles.npz \
        --out_dir  reports/occlusion_attribution/region_level
"""

from __future__ import annotations

import argparse
import json
import os
from itertools import combinations

import numpy as np

WINDOWS = (1, 5, 10, 20, 50)
TOP_FRAC = 0.05
N_NULL_DRAWS = 20


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# 数值工具（全部避开 BLAS）
# ---------------------------------------------------------------------------
def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    """单个一维向量的 Pearson r，元素级乘积 + sum，不调用 ``@``。"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2:
        return float("nan")
    am = a - a.mean()
    bm = b - b.mean()
    den = np.sqrt((am * am).sum() * (bm * bm).sum())
    if den <= 1e-12:
        return float("nan")
    return float((am * bm).sum() / den)


def window_mean(x: np.ndarray, w: int) -> np.ndarray:
    """把长度 L 的谱切成不重叠的 w 长窗口并取均值；末尾不足 w 的丢弃。

    ``w == 1`` 时原样返回，保证与残基级结果可比。
    """
    if w <= 1:
        return x
    L = x.size
    n = L // w
    if n == 0:
        return x
    seg = x[: n * w].reshape(n, w)
    return seg.mean(axis=1)


def circular_shift(x: np.ndarray, k: int) -> np.ndarray:
    """循环平移。用于零假设：破坏跨 seed 的峰位对齐，但保留边际分布。

    这里刻意不用随机置换——窗口平均后仍有自相关，置换会破坏它，
    使零假设过窄、p 值虚高。
    """
    return np.roll(x, k)


def top_frac_mask(x: np.ndarray, frac: float = TOP_FRAC) -> np.ndarray:
    """取绝对值最大的 ``frac`` 比例的残基，返回布尔掩码。"""
    n = max(1, int(round(x.size * frac)))
    order = np.argsort(-np.abs(x))
    m = np.zeros(x.size, dtype=bool)
    m[order[:n]] = True
    return m


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else float("nan")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="遮挡谱的区域级跨 seed 一致性")
    ap.add_argument("--profiles", default="reports/occlusion_attribution/occlusion_profiles.npz")
    ap.add_argument("--out_dir", default="reports/occlusion_attribution/region_level")
    ap.add_argument("--n_null_draws", type=int, default=N_NULL_DRAWS)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    z = np.load(args.profiles, allow_pickle=True)
    delta = z["delta_mean"]              # (n_sample, n_seed, max_len)
    prot_len = z["prot_len"].astype(int)
    seeds = [int(s) for s in z["seeds"]]
    n_sample, n_seed = delta.shape[0], delta.shape[1]
    pairs = list(combinations(range(n_seed), 2))
    log(f"[region] {n_sample} 样本 x {n_seed} seed，{len(pairs)} 个 seed 对，窗口 {WINDOWS}")

    rng = np.random.default_rng(args.seed)

    # 每个窗口尺度一份结果
    res_r = {w: np.full((n_sample, len(pairs)), np.nan) for w in WINDOWS}
    res_null = {w: np.full((args.n_null_draws, n_sample), np.nan) for w in WINDOWS}
    res_jac = np.full((n_sample, len(pairs)), np.nan)

    for k in range(n_sample):
        L = int(prot_len[k])
        prof = delta[k, :, :L]
        if not np.isfinite(prof).all():
            continue

        # --- 观测：各窗口尺度下的跨 seed r，以及 top-5% 集合的 Jaccard ---
        for w in WINDOWS:
            wp = [window_mean(prof[s], w) for s in range(n_seed)]
            for p_i, (a, b) in enumerate(pairs):
                res_r[w][k, p_i] = safe_pearson(wp[a], wp[b])

        masks = [top_frac_mask(prof[s]) for s in range(n_seed)]
        for p_i, (a, b) in enumerate(pairs):
            res_jac[k, p_i] = jaccard(masks[a], masks[b])

        # --- 零假设：每个 seed 的谱独立循环平移后，在每个窗口尺度上重算 ---
        # 平移量对同一 rep 内所有窗口共用，保证各尺度看到的是同一组平移谱。
        for rep in range(args.n_null_draws):
            shifted = [circular_shift(prof[s], int(rng.integers(1, L))) for s in range(n_seed)]
            for w in WINDOWS:
                wp = [window_mean(shifted[s], w) for s in range(n_seed)]
                res_null[w][rep, k] = float(
                    np.nanmean([safe_pearson(wp[a], wp[b]) for a, b in pairs])
                )

    # 汇总
    summary = {
        "config": {
            "profiles": args.profiles,
            "n_sample": int(n_sample),
            "n_seed": int(n_seed),
            "windows": list(WINDOWS),
            "top_frac": TOP_FRAC,
            "n_null_draws": args.n_null_draws,
            "null_model": "circular_shift",
        },
        "by_window": [],
    }

    jac_all = res_jac.ravel()
    jac_all = jac_all[np.isfinite(jac_all)]

    # 观测与零假设必须用**同一个统计量**：都把 10 个 seed 对平均成每样本一个数。
    # 直接拿"逐对 r"去比"对平均后的 null p95"是错的（后者方差小得多）。
    obs_mean = {w: np.nanmean(res_r[w], axis=1) for w in WINDOWS}          # (n_sample,)

    # 零假设分位数必须在 (draw, sample) 上**拉平**后取，才能与"每样本一个数"的
    # 观测同尺度。旧实现先 nanmean(axis=0) 把每样本的 n_draws 个零值平均成一个数，
    # 再跨样本取 p95 —— 零分布被压窄约 sqrt(n_draws)≈4.5 倍，于是 SNR 系统性虚高。
    # 数值验证见 tools/regional_statistics.py 的 --selftest。
    null_flat = {w: np.asarray(res_null[w]).ravel() for w in WINDOWS}
    null_flat = {w: v[np.isfinite(v)] for w, v in null_flat.items()}

    print()
    header = (f"{'window':>7} {'r_mean':>8} {'r_median':>9} {'r_p10':>8} {'r_p90':>8} "
              f"{'null_mean':>10} {'null_p95':>9} {'SNR':>7} {'超自身p95':>11}")
    print(header)
    print("-" * len(header))
    for w in WINDOWS:
        om = obs_mean[w]
        om = om[np.isfinite(om)]
        nm = null_flat[w]
        null_p95 = float(np.percentile(nm, 95)) if nm.size else float("nan")
        # 逐样本自身的 null p95：把该样本在所有 draw 上的 null 值取 p95
        own = np.nanpercentile(res_null[w], 95, axis=0)
        frac_own = float(np.nanmean(obs_mean[w] > own))
        row = {
            "window": int(w),
            "r_mean": float(np.mean(om)),
            "r_median": float(np.median(om)),
            "r_p10": float(np.percentile(om, 10)),
            "r_p90": float(np.percentile(om, 90)),
            "frac_samples_r_gt_0.5": float(np.mean(om > 0.5)),
            "n_sample": int(om.size),
            "null_r_mean": float(np.mean(nm)),
            "null_r_p95": null_p95,
            "snr_over_null_p95": float(np.mean(om) / null_p95) if null_p95 > 0 else float("inf"),
            "frac_samples_above_own_null_p95": frac_own,
        }
        print(f"{w:>7} {row['r_mean']:>8.3f} {row['r_median']:>9.3f} {row['r_p10']:>8.3f} "
              f"{row['r_p90']:>8.3f} {row['null_r_mean']:>10.3f} {null_p95:>9.3f} "
              f"{row['snr_over_null_p95']:>7.2f} {frac_own:>11.1%}")
        summary["by_window"].append(row)

    summary["top5pct_overlap"] = {
        "jaccard_mean": float(np.mean(jac_all)),
        "jaccard_median": float(np.median(jac_all)),
        "note": "top-5% 残基集合的跨 seed Jaccard；随机期望约 0.05/(2-0.05)=0.0256",
    }
    null_w = WINDOWS[-1]
    # 逐样本明细，便于后续分层
    detail = {
        "sample_idx": z["sample_idx"],
        "labels": z["labels"],
        "prot_len": prot_len,
        "jaccard_top5pct": np.nanmean(res_jac, axis=1),
    }
    for w in WINDOWS:
        detail[f"r_window{w}"] = obs_mean[w]
    np.savez_compressed(os.path.join(args.out_dir, "region_consistency.npz"), **detail)

    # ---- 对照注意力报告的既有数字（同 split=sequence）----
    # 注意：``extracted_attention_poolfix`` 时代算出的 ``window50_r`` 用的是 ceil
    # 分块（保留末尾部分块），在 w=50 时被 C 端热点块主导，属**已废弃口径**。
    # 若 ``reports/attention_scales/summary.json`` 存在，优先用其 floor + 循环平移
    # 零假设的修正值；否则回退到旧值并明确标注。
    reference = {
        "source": "legacy_ceil_blocks",
        "protein_self_residue_r": 0.2608,
        "protein_self_window50_r": 0.5010,
        "ligand_cross_residue_r_sequence_split": 0.0767,
        "ligand_cross_window10_r": 0.1481,
        "ligand_cross_window50_r": 0.2006,
    }
    scaled = os.path.join("reports", "attention_scales", "summary.json")
    if os.path.isfile(scaled):
        try:
            with open(scaled, encoding="utf-8") as fh:
                att = json.load(fh)["kinds"]
            reference = {
                "source": "attention_scales/floor+circular_shift",
                "protein_self_residue_r": att["protein_self"]["floor"]["1"]["obs_mean"],
                "protein_self_window50_r": att["protein_self"]["floor"]["50"]["obs_mean"],
                "ligand_cross_residue_r": att["ligand_cross_positive"]["floor"]["1"]["obs_mean"],
                "ligand_cross_window10_r": att["ligand_cross_positive"]["floor"]["10"]["obs_mean"],
                "ligand_cross_window50_r": att["ligand_cross_positive"]["floor"]["50"]["obs_mean"],
            }
        except (KeyError, ValueError, TypeError) as exc:  # pragma: no cover
            log(f"[warn] 读取 {scaled} 失败，回退旧参考值: {exc}")
    summary["attention_reference"] = reference
    with open(os.path.join(args.out_dir, "region_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print()
    for w in WINDOWS:
        row = next(r for r in summary["by_window"] if r["window"] == w)
        print("window %2d: r=%.3f  null_p95=%.3f  SNR=%.2fx  逐样本超自身 p95 = %.1f%%"
              % (w, row["r_mean"], row["null_r_p95"], row["snr_over_null_p95"],
                 row["frac_samples_above_own_null_p95"] * 100))
    print("top-5%% 残基集合跨 seed Jaccard: mean %.3f (随机期望 ≈ 0.026)"
          % summary["top5pct_overlap"]["jaccard_mean"])
    print("注意力参考 [%s]: 自注意力 残基 %.3f -> 窗50 %.3f"
          % (reference["source"], reference["protein_self_residue_r"],
             reference["protein_self_window50_r"]))

    # ---- 出图：遮挡 vs 注意力在同一横轴上的对照（图内文字用英文，避免 CJK 缺字）----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rows = summary["by_window"]
        ws = [r["window"] for r in rows]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

        ax = axes[0]
        ax.plot(ws, [r["r_mean"] for r in rows], "o-", color="#1f77b4",
                label="occlusion (cross-seed r)")
        ax.fill_between(ws, 0, [r["null_r_p95"] for r in rows], color="#1f77b4",
                        alpha=0.20, label="occlusion null p95")
        ax.plot([1, 50], [reference["protein_self_residue_r"],
                          reference["protein_self_window50_r"]],
                "s--", color="#d62728",
                label="protein self-attention (residue -> 50-window)")
        ax.set_xscale("log")
        ax.set_xlabel("window size (residues)")
        ax.set_ylabel("cross-seed Pearson r")
        ax.set_title("Same quantity, two probes")
        ax.legend(fontsize=7.5, loc="upper left")
        ax.grid(alpha=0.25)

        ax = axes[1]
        ax.plot(ws, [r["snr_over_null_p95"] for r in rows], "o-", color="#2ca02c")
        ax.axhline(1.0, ls=":", color="k", lw=1, label="SNR = 1")
        ax.set_xscale("log")
        ax.set_xlabel("window size (residues)")
        ax.set_ylabel("r / null p95")
        ax.set_title("Occlusion SNR decays with coarsening")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "region_consistency.png"), dpi=160)
        plt.close(fig)
        print("已出图:", os.path.join(args.out_dir, "region_consistency.png"))
    except Exception as exc:  # 绘图失败不影响数字产出
        print(f"[warn] 绘图跳过: {exc}")

    print("输出:", args.out_dir)


if __name__ == "__main__":
    main()
