#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""区域级一致性/富集分析的可复用统计核心。

设计动机
--------
``tools/attention_reproducibility.py`` 与 ``tools/occlusion_region_profile.py``
各自实现了窗口平均与零假设，但存在三个口径缺陷，导致 ``r@50`` 被系统性高估：

1. **分块方式**：``box_smooth``/原窗口函数用 ``ceil(L/w)``，保留末尾不足一块的
   部分块。注意力在 C 端 10% 区段占约 20% 质量，这个尾块因此携带远超其长度
   占比的权重，在 ``w=50``（L≈317 → 7 块）时足以主导整个相关系数。
   本模块同时提供 ``floor`` 与 ``ceil`` 两种模式，用于显式量化该偏差。

2. **零假设汇总口径**：原实现先对 ``n_draws`` 取平均再跨样本取分位，把零分布
   宽度压缩了约 ``sqrt(n_draws)`` 倍，于是任何观测都显得"远超零假设"。
   正确做法是把 ``(draw, sample)`` 拉平后取分位，与"逐样本统计量"同尺度。
   见 :func:`summarize_scan`。

3. **置换零假设对自相关谱无效**：窗口平均后相邻块高度相关，位置置换会破坏
   该自相关，使零分布过窄。本模块统一用**循环平移**（保留边际分布与自相关）。

4. **集成一致性的算术陷阱（最重要）**：把 k 个 seed 的谱取平均后，两半之间的
   相关必然高于单 seed 两两相关——这是噪声平均的算术结果，不是"信号变强"。
   在经典测量模型 ``profile_s = truth + noise_s``（noise 独立）下，k 折平均的
   split-half 相关**完全由单 seed 信度 ρ 决定**：
   ``r_k = k*rho / (1 + (k-1)*rho)``（Spearman–Brown）。
   因此必须报告"观测 consensus r"与"SB 预测值"的对比；只有超出 SB 预测才说明
   存在非独立结构。见 :func:`spearman_brown` 与 :func:`consensus_diagnostics`。

数值约定
--------
本机 numpy BLAS 有约 100x 的病理性减速，所有相关/cosine 一律用逐元素乘加实现，
**不得**出现 ``@`` 或 ``np.dot``。

用法::

    # 单变量自检
    python tools/regional_statistics.py --selftest

    # 对已抽取的注意力做多尺度扫描（cross + self）
    python tools/regional_statistics.py \
        --prefix extracted_attention_poolfix \
        --out_dir reports/attention_scales
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from itertools import combinations

import numpy as np

# 默认扫描尺度。1 = 残基级；10~20 ≈ 一个跨膜螺旋；50 ≈ 单个结构域下限。
DEFAULT_WINDOWS = (1, 2, 5, 10, 20, 50)
DEFAULT_N_DRAWS = 20
DEFAULT_NB_PRIOR = 20


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# 无 BLAS 的相关系数工具
# ---------------------------------------------------------------------------
def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson r，逐元素乘积求和，不使用 ``@`` / ``np.dot``。"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 3 or a.size != b.size:
        return float("nan")
    am = a - a.mean()
    bm = b - b.mean()
    den = math.sqrt(float((am * am).sum()) * float((bm * bm).sum()))
    if den <= 1e-12:
        return float("nan")
    return float((am * bm).sum()) / den


def rankdata(x: np.ndarray) -> np.ndarray:
    """平均秩（处理并列），仅用于 Spearman。"""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=np.float64)
    ranks[order] = np.arange(x.size, dtype=np.float64)
    sx = x[order]
    i = 0
    while i < sx.size:
        j = i
        while j + 1 < sx.size and sx[j + 1] == sx[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return pearson(rankdata(a), rankdata(b))


# ---------------------------------------------------------------------------
# 尺度变换
# ---------------------------------------------------------------------------
def block_mean(x: np.ndarray, w: int, mode: str = "floor") -> np.ndarray:
    """把长度 L 的谱切成 w 长**不重叠**块并取均值。

    ``mode='floor'`` 丢弃末尾不足 w 的残留（每块等权，推荐用于统计推断）。
    ``mode='ceil'``  保留残留部分块（旧实现口径，会放大端部热点，仅用于展示偏差）。
    """
    x = np.asarray(x, dtype=np.float64)
    w = int(w)
    if w <= 1 or x.size <= w:
        return x.copy()
    if mode == "floor":
        n = x.size // w
        return x[: n * w].reshape(n, w).mean(axis=1)
    if mode == "ceil":
        nb = int(math.ceil(x.size / float(w)))
        # 用 cumsum 求块均值，避免逐块 python 循环
        cs = np.concatenate(([0.0], np.cumsum(x)))
        edges = np.minimum(np.arange(nb + 1) * w, x.size)
        return (cs[edges[1:]] - cs[edges[:-1]]) / np.maximum(edges[1:] - edges[:-1], 1)
    raise ValueError(f"unknown block mode {mode!r}")


def circular_shift(x: np.ndarray, k: int) -> np.ndarray:
    """循环平移。零假设用：破坏跨 seed 峰位对齐，保留边际分布与自相关。

    刻意不用随机置换——窗口平均后仍有自相关，置换会破坏它使零分布过窄。
    """
    return np.roll(np.asarray(x, dtype=np.float64), int(k))


def relative_position_hist(x: np.ndarray, nb: int = DEFAULT_NB_PRIOR) -> np.ndarray:
    """把长度 L 的谱映射到 nb 个等宽**相对位置** bin 的质量分布（和为 1）。

    用于把"位置先验"从蛋白特异信号里分离出来：所有蛋白长度不同，只有在相对
    坐标下才能跨蛋白平均出"模型天生偏好序列哪个部位"。
    """
    x = np.asarray(x, dtype=np.float64)
    L = x.size
    if L < 1:
        return np.zeros(nb, dtype=np.float64)
    idx = np.minimum((np.arange(L) * nb) // L, nb - 1)
    out = np.bincount(idx, weights=x, minlength=nb).astype(np.float64)
    total = out.sum()
    return out / total if total > 0 else out


# ---------------------------------------------------------------------------
# 零假设汇总（口径修正的核心）
# ---------------------------------------------------------------------------
def summarize_scan(obs: np.ndarray, null: np.ndarray) -> dict:
    """汇总一次尺度扫描。

    参数
    ----
    obs : (n_sample,) 逐样本**观测**统计量
    null : (n_draw, n_sample) 逐样本**零假设**统计量

    关键：观测是"每样本一个数"，所以零假设也必须按"每样本一个数"的单位比较。
    这里给出两个口径：

    * ``null_pooled_p95`` / ``snr``：把 (draw, sample) 全部拉平后取 p95。
      问的是"一个典型样本的观测值是否超过零分布的上尾"。
    * ``frac_above_own_p95``：逐样本各自取 p95 再比较。
      更保守，是**推荐**的显著性判据。

    **不要**先对 draw 取平均再跨样本取分位——那会把零分布压窄 sqrt(n_draw) 倍。
    """
    obs = np.asarray(obs, dtype=np.float64)
    null = np.asarray(null, dtype=np.float64)
    o = obs[np.isfinite(obs)]
    flat = null[np.isfinite(null)]
    if o.size == 0 or flat.size == 0:
        return {"n_sample": 0}

    own = np.nanpercentile(null, 95, axis=0)
    above = np.isfinite(obs) & np.isfinite(own) & (obs > own)
    pooled_p95 = float(np.percentile(flat, 95))
    return {
        "n_sample": int(o.size),
        "obs_mean": float(o.mean()),
        "obs_median": float(np.median(o)),
        "obs_p10": float(np.percentile(o, 10)),
        "obs_p90": float(np.percentile(o, 90)),
        "null_mean": float(flat.mean()),
        "null_pooled_p95": pooled_p95,
        "null_pooled_p99": float(np.percentile(flat, 99)),
        "snr_over_null_p95": float(o.mean() / pooled_p95) if pooled_p95 > 1e-12 else float("nan"),
        "frac_above_own_p95": float(np.mean(above)) if obs.size else float("nan"),
        "n_above_own_p95": int(above.sum()),
    }


def scale_scan(
    profiles: dict,
    windows=DEFAULT_WINDOWS,
    n_draws: int = DEFAULT_N_DRAWS,
    mode: str = "floor",
    seed: int = 0,
    stat: str = "pearson",
) -> dict:
    """跨 seed 一致性的多尺度扫描。

    ``profiles``: ``{pid: {seed: (L,) array}}``，同一 pid 下各 seed 长度须一致。

    对每个尺度，``obs[pid]`` = 该蛋白在全部 seed 对上 r 的平均（与零假设同口径：
    零假设也对全部 seed 对取平均）。返回 ``{w: {'obs':(n,), 'null':(ndraw,n)}}``。
    """
    fn = pearson if stat == "pearson" else spearman
    pids = [p for p in sorted(profiles) if len(profiles[p]) >= 2]
    usable = []
    for pid in pids:
        lens = {np.asarray(v).size for v in profiles[pid].values()}
        if len(lens) == 1 and lens.pop() >= 2:
            usable.append(pid)
    if not usable:
        raise SystemExit("no usable proteins (need >=2 seeds with equal length)")

    rng = np.random.default_rng(seed)
    out = {}
    for w in windows:
        obs = np.full(len(usable), np.nan)
        null = np.full((n_draws, len(usable)), np.nan)
        for k, pid in enumerate(usable):
            prof = profiles[pid]
            seeds = sorted(prof)
            L = np.asarray(prof[seeds[0]]).size
            pairs = list(combinations(range(len(seeds)), 2))
            blocks = [block_mean(prof[s], w, mode) for s in seeds]
            obs[k] = float(np.mean([fn(blocks[a], blocks[b]) for a, b in pairs]))
            for d in range(n_draws):
                shifted = [circular_shift(prof[s], int(rng.integers(1, L))) for s in seeds]
                sb = [block_mean(x, w, mode) for x in shifted]
                null[d, k] = float(np.mean([fn(sb[a], sb[b]) for a, b in pairs]))
        out[int(w)] = {"obs": obs, "null": null}
    return out


# ---------------------------------------------------------------------------
# 位置先验分解
# ---------------------------------------------------------------------------
def position_prior_control(profiles: dict, nb: int = DEFAULT_NB_PRIOR) -> dict:
    """把跨 seed 一致性拆成"位置先验"与"蛋白特异信号"两部分。

    步骤：
      1. 每个谱映射到 ``nb`` 个相对位置 bin 的质量分布（消除长度差异）；
      2. 对每个 seed，在全部蛋白上取平均 → 该 seed 的**位置先验**；
      3. 比较先验自身跨 seed 的一致性（说明模型是否都偏好同一部位）；
      4. 逐蛋白相关在"原谱"与"减去本 seed 先验后"两种表示下分别是多少。

    ``prior_r`` 高而 ``residual_r`` 大幅下降 ⇒ 相当一部分"可复现性"其实来自
    与具体蛋白无关的位置偏好。
    """
    pids = []
    seed_sets = {}
    for pid in sorted(profiles):
        s = sorted(profiles[pid])
        if len(s) < 2:
            continue
        pids.append(pid)
        seed_sets[pid] = s
    if not pids:
        raise SystemExit("no usable proteins for prior control")

    hist = {pid: {s: relative_position_hist(profiles[pid][s], nb) for s in seed_sets[pid]}
            for pid in pids}

    # 每个 seed 的位置先验（只在同时拥有该 seed 的蛋白上平均）
    all_seeds = sorted({s for pid in pids for s in seed_sets[pid]})
    prior = {}
    for s in all_seeds:
        rows = [hist[pid][s] for pid in pids if s in hist[pid]]
        if rows:
            prior[s] = np.mean(rows, axis=0)

    prior_pairs = [pearson(prior[a], prior[b])
                   for a, b in combinations(all_seeds, 2) if a in prior and b in prior]
    raw, res = [], []
    for pid in pids:
        seeds = seed_sets[pid]
        for a, b in combinations(seeds, 2):
            raw.append(pearson(hist[pid][a], hist[pid][b]))
            if a in prior and b in prior:
                res.append(pearson(hist[pid][a] - prior[a], hist[pid][b] - prior[b]))
    raw_m = float(np.nanmean(raw))
    res_m = float(np.nanmean(res))
    return {
        "n_bins": int(nb),
        "n_protein": int(len(pids)),
        "prior_r": float(np.nanmean(prior_pairs)),
        "raw_r": raw_m,
        "residual_r": res_m,
        "drop_fraction": float(1.0 - res_m / raw_m) if abs(raw_m) > 1e-12 else float("nan"),
        "prior_profiles": {int(s): [float(v) for v in prior[s]] for s in prior},
    }


# ---------------------------------------------------------------------------
# 集成（consensus）一致性 + Spearman–Brown 校正
# ---------------------------------------------------------------------------
def spearman_brown(rho: float, k: float) -> float:
    """由单次测量信度 rho 预测 k 次平均后的信度。"""
    denom = 1.0 + (k - 1.0) * rho
    if abs(denom) < 1e-12:
        return float("nan")
    return k * rho / denom


def consensus_diagnostics(profiles: dict, windows=DEFAULT_WINDOWS, mode: str = "floor") -> dict:
    """2v2 与 2v3 split-half consensus，并与 Spearman–Brown 预测对比。

    为什么必须做 SB 对比：把 k 个 seed 平均后，两半之间的相关**必然**高于单 seed
    两两相关——这是噪声平均的算术结果。若不与 SB 预测对照，很容易把 ``r`` 的机械
    上升误读为"集成本质上更一致"。

    2v2 是对称划分（两边各 2 个 seed），可与"单 seed vs 单 seed"在同一信度尺度上
    用 SB 换算，因此作为主判据；2v3 因两边噪声水平不同，只作参考。
    """
    pids = []
    for pid in sorted(profiles):
        if len(profiles[pid]) == 5:
            pids.append(pid)
    if not pids:
        raise SystemExit("consensus diagnostics need proteins with exactly 5 seeds")

    out = {}
    for w in windows:
        single, half22, half23 = [], [], []
        for pid in pids:
            prof = profiles[pid]
            seeds = sorted(prof)
            blocks = {s: block_mean(prof[s], w, mode) for s in seeds}
            # 单 seed 两两
            for a, b in combinations(seeds, 2):
                single.append(pearson(blocks[a], blocks[b]))
            # 2v2：选 4 个 seed 再二分（10 选 1 × 3 种二分）
            for quad in combinations(range(5), 4):
                q = [seeds[i] for i in quad]
                splits = [
                    ((q[0], q[1]), (q[2], q[3])),
                    ((q[0], q[2]), (q[1], q[3])),
                    ((q[0], q[3]), (q[1], q[2])),
                ]
                for A, B in splits:
                    ca = np.mean([blocks[s] for s in A], axis=0)
                    cb = np.mean([blocks[s] for s in B], axis=0)
                    half22.append(pearson(ca, cb))
            # 2v3：全部 C(5,2)=10 种二分
            for A in combinations(seeds, 2):
                B = tuple(s for s in seeds if s not in A)
                ca = np.mean([blocks[s] for s in A], axis=0)
                cb = np.mean([blocks[s] for s in B], axis=0)
                half23.append(pearson(ca, cb))

        s_mean = float(np.nanmean(single))
        h22 = float(np.nanmean(half22))
        h23 = float(np.nanmean(half23))
        # 2v2 的每半是 2 个 seed 的平均 → SB 预测用 k=2
        sb22 = spearman_brown(s_mean, 2.0)
        # 2v3 的一侧是 2、另一侧是 3，有效 k 用几何平均 sqrt(2*3)
        sb23 = spearman_brown(s_mean, math.sqrt(2.0 * 3.0))
        out[int(w)] = {
            "single_seed_r": s_mean,
            "consensus_split_2v2": h22,
            "consensus_split_2v3": h23,
            "spearman_brown_pred_2v2": sb22,
            "spearman_brown_pred_2v3": sb23,
            "excess_2v2": h22 - sb22,
            "excess_2v3": h23 - sb23,
            "n_protein": int(len(pids)),
        }
    return out


# ---------------------------------------------------------------------------
# 读取已抽取的注意力 shard
# ---------------------------------------------------------------------------
def load_attention(prefix: str, kind: str) -> dict:
    """``{pid: {seed: (L,) profile}}``；兼容单层 (row,1,L) 与多层 (row,layers,L)。"""
    paths = sorted(glob.glob(os.path.join(prefix, kind, "*.npz")))
    if not paths:
        raise SystemExit(f"no shards under {prefix}/{kind}")
    acc = {}
    for path in paths:
        z = np.load(path, allow_pickle=True)
        meta = json.loads(str(z["meta_json"]))
        seed = int(meta["seed"])
        attn = z["attn"]
        for r, pid in enumerate(z["protein_idx"]):
            L = int(z["length"][r])
            if L < 2:
                continue
            row = np.asarray(attn[r], dtype=np.float64)   # (layers, L) or (L,)
            if row.ndim == 1:
                vec = row[:L]
            else:
                vec = row.mean(axis=0)[:L] if row.shape[0] > 1 else row[0][:L]
            acc.setdefault(int(pid), {})[seed] = vec
    return acc


def load_attention_layers(prefix: str, kind: str) -> dict:
    """``{pid: {seed: (n_layers, L) profile}}``，用于层相加分析。"""
    paths = sorted(glob.glob(os.path.join(prefix, kind, "*.npz")))
    if not paths:
        raise SystemExit(f"no shards under {prefix}/{kind}")
    acc = {}
    for path in paths:
        z = np.load(path, allow_pickle=True)
        meta = json.loads(str(z["meta_json"]))
        seed = int(meta["seed"])
        attn = z["attn"]
        for r, pid in enumerate(z["protein_idx"]):
            L = int(z["length"][r])
            if L < 2:
                continue
            row = np.asarray(attn[r], dtype=np.float64)
            if row.ndim == 1:
                row = row[None, :]
            acc.setdefault(int(pid), {})[seed] = row[:, :L]
    return acc


# ---------------------------------------------------------------------------
# 自检
# ---------------------------------------------------------------------------
def selftest() -> None:
    rng = np.random.default_rng(0)
    log("[selftest] pearson 与 numpy 对照")
    a = rng.normal(size=200)
    b = a * 0.5 + rng.normal(size=200) * 0.5
    ref = float(np.corrcoef(a, b)[0, 1])
    got = pearson(a, b)
    assert abs(got - ref) < 1e-10, (got, ref)
    log(f"  pearson ok ({got:.6f})")

    log("[selftest] block_mean floor/ceil 权重")
    x = np.arange(10, dtype=np.float64)
    assert block_mean(x, 5, "floor").size == 2
    assert block_mean(x, 5, "ceil").size == 2
    x = np.arange(11, dtype=np.float64)
    f = block_mean(x, 5, "floor")
    c = block_mean(x, 5, "ceil")
    assert f.size == 2 and c.size == 3, (f.size, c.size)
    log(f"  floor={f.size} 块, ceil={c.size} 块 (ceil 多一个部分块)")

    log("[selftest] 零假设汇总口径")
    obs = np.full(500, 0.10)
    null = rng.normal(0.0, 0.02, size=(20, 500))
    s = summarize_scan(obs, null)
    # 正确口径：拉平后 p95 ≈ 0.033；错误口径（先对 draw 平均）≈ 0.006
    log(f"  pooled p95 = {s['null_pooled_p95']:.4f} (应 ≈ 0.033)")
    log(f"  逐样本显著率 = {s['frac_above_own_p95']:.3f} (应 ≈ 1.000)")
    wrong = np.percentile(null.mean(axis=0), 95)
    log(f"  错误口径（先平均 draw）p95 = {wrong:.4f} -> 低估 {s['null_pooled_p95']/wrong:.1f}x")
    assert s["null_pooled_p95"] > 3 * wrong, "口径修正未生效"

    log("[selftest] circular_shift 保序保和")
    v = rng.random(50)
    sh = circular_shift(v, 7)
    assert abs(v.sum() - sh.sum()) < 1e-9
    assert abs(spearman(v, sh) - spearman(v, np.roll(v, 7))) < 1e-9
    log("  ok")

    log("[selftest] Spearman–Brown 与经验值一致")
    # 构造 truth + noise，验证 split-half 相关 ≈ SB(单对相关)
    n, L = 400, 120
    for rho_target in (0.2, 0.5):
        noise_sd = math.sqrt((1 - rho_target) / rho_target)
        truth = rng.normal(size=L)
        obs1, obs2, obs3, obs4 = [], [], [], []
        single, half = [], []
        for _ in range(n):
            p = [truth + rng.normal(size=L) * noise_sd for _ in range(4)]
            single.append(pearson(p[0], p[1]))
            half.append(pearson((p[0] + p[1]) / 2, (p[2] + p[3]) / 2))
        s_m, h_m = np.nanmean(single), np.nanmean(half)
        pred = spearman_brown(s_m, 2.0)
        log(f"  rho={rho_target}: 单对 {s_m:.3f} → 实测二分 {h_m:.3f}, SB 预测 {pred:.3f} "
            f"(误差 {abs(h_m-pred):.3f})")
        assert abs(h_m - pred) < 0.05, "SB 预测偏离过大"

    log("[selftest] 缺失/常数列不产生 NaN 泄漏")
    assert not np.isfinite(pearson(np.ones(10), np.arange(10.0)))
    assert not np.isfinite(pearson(np.arange(5.0), np.arange(6.0)))
    log("  ok")
    log("[selftest] 全部通过")


# ---------------------------------------------------------------------------
# CLI：对注意力做多尺度 + 先验 + 集成
# ---------------------------------------------------------------------------
def _fmt_scan(scan: dict, title: str) -> list:
    lines = [f"\n### {title}", "",
             "| window | n_blk~ | r_mean | r_median | null_p95 | SNR | 蛋白显著率 |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for w in sorted(scan):
        s = summarize_scan(scan[w]["obs"], scan[w]["null"])
        if not s.get("n_sample"):
            continue
        lines.append(
            f"| {w} | {max(1, 316 // max(w, 1))} | {s['obs_mean']:.4f} | {s['obs_median']:.4f} | "
            f"{s['null_pooled_p95']:.4f} | {s['snr_over_null_p95']:.2f}× | "
            f"{s['frac_above_own_p95']:.1%} |"
        )
    return lines


def make_figure(summary: dict, out_path: str) -> None:
    """论文核心图：r–尺度曲线 + 同尺度零假设带 + ceil 对照。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kinds = summary.get("kinds", {})
    if not kinds:
        return
    titles = {"ligand_cross_positive": "ligand -> protein cross-attention",
              "protein_self": "protein self-attention"}
    fig, axes = plt.subplots(1, len(kinds), figsize=(5.6 * len(kinds), 4.4), squeeze=False)
    for ax, (kind, entry) in zip(axes[0], kinds.items()):
        ws = sorted(int(w) for w in entry["floor"])
        xs = np.arange(len(ws))
        f_obs = [entry["floor"][str(w)]["obs_mean"] for w in ws]
        f_p95 = [entry["floor"][str(w)]["null_pooled_p95"] for w in ws]
        c_obs = [entry["ceil"][str(w)]["obs_mean"] for w in ws]
        ax.fill_between(xs, 0, f_p95, color="#bbbbbb", alpha=0.75,
                        label="circular-shift null (pooled p95)")
        ax.plot(xs, f_obs, "o-", color="#1f77b4", lw=2,
                label="observed r (floor blocks)")
        ax.plot(xs, c_obs, "s--", color="#d62728", lw=1.4, ms=5,
                label="observed r (ceil blocks, legacy)")
        for i, w in enumerate(ws):
            ax.annotate(f"{entry['floor'][str(w)]['frac_above_own_p95']*100:.0f}%",
                        (xs[i], f_obs[i]), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=7, color="#1f77b4")
        ax.set_xticks(xs)
        ax.set_xticklabels([str(w) for w in ws])
        ax.set_xlabel("averaging window (residues)")
        ax.set_ylabel("cross-seed Pearson r")
        ax.set_title(f"{titles.get(kind, kind)}\nn={entry['n_protein']} proteins")
        ax.axhline(0, color="k", lw=0.6)
        ax.legend(fontsize=7, loc="upper left")
        ax.grid(alpha=0.25)
    fig.suptitle("Reproducibility peaks at 5-20 residues, not at 50; "
                 "ceil blocks inflate r at coarse scales", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    log(f"[figure] -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="区域级统计核心 / 注意力多尺度分析")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--prefix", default="extracted_attention_poolfix")
    ap.add_argument("--prefix_layerall", default="extracted_attention_poolfix_layerall")
    ap.add_argument("--out_dir", default="reports/attention_scales")
    ap.add_argument("--n_draws", type=int, default=DEFAULT_N_DRAWS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip_layer_sum", action="store_true")
    ap.add_argument("--only_layer", action="store_true",
                    help="只重算层相加部分，复用已有 summary.json 的 kinds 结果")
    ap.add_argument("--figure", action="store_true", help="额外输出核心图 png")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    os.makedirs(args.out_dir, exist_ok=True)
    windows = list(DEFAULT_WINDOWS)
    summary = {"config": {"prefix": args.prefix, "windows": windows,
                          "n_draws": args.n_draws, "seed": args.seed,
                          "null_model": "circular_shift"}, "kinds": {}}
    md = ["# 区域级一致性：尺度、零假设与位置先验", ""]

    prev_summary = os.path.join(args.out_dir, "summary.json")
    prev_md = os.path.join(args.out_dir, "tables.md")
    if args.only_layer and os.path.isfile(prev_summary):
        with open(prev_summary, encoding="utf-8") as fh:
            summary = json.load(fh)
        if os.path.isfile(prev_md):
            with open(prev_md, encoding="utf-8") as fh:
                md = fh.read().split("\n")
            # 丢掉上次生成的层相加段落，避免重复追加
            for i, line in enumerate(md):
                if line.startswith("## 层相加"):
                    md = md[:i]
                    break
            while md and md[-1] == "":
                md.pop()
        log(f"[only_layer] 复用已有 {prev_summary}")

    for kind in (() if args.only_layer else ("ligand_cross_positive", "protein_self")):
        log(f"[scan] {kind} ...")
        prof = load_attention(args.prefix, kind)
        log(f"  {len(prof)} proteins")

        floor = scale_scan(prof, windows, args.n_draws, mode="floor", seed=args.seed)
        ceil_ = scale_scan(prof, windows, args.n_draws, mode="ceil", seed=args.seed)
        prior = position_prior_control(prof, DEFAULT_NB_PRIOR)
        cons = consensus_diagnostics(prof, windows, mode="floor")

        entry = {"n_protein": len(prof), "prior": prior, "consensus": cons,
                 "floor": {}, "ceil": {}}
        for w in windows:
            entry["floor"][w] = summarize_scan(floor[w]["obs"], floor[w]["null"])
            entry["ceil"][w] = summarize_scan(ceil_[w]["obs"], ceil_[w]["null"])
        summary["kinds"][kind] = entry

        md += [f"\n## {kind}（{len(prof)} 蛋白）", ""]
        md += _fmt_scan(floor, f"{kind} — 等权分块（floor，推荐）")
        md += [""]
        md += _fmt_scan(ceil_, f"{kind} — 保留尾块（ceil，旧口径）")
        md += ["", "**floor vs ceil 偏差**", "",
               "| window | r(floor) | r(ceil) | 相对虚高 |", "|---:|---:|---:|---:|"]
        for w in windows:
            f_ = entry["floor"][w]["obs_mean"]
            c_ = entry["ceil"][w]["obs_mean"]
            md.append(f"| {w} | {f_:.4f} | {c_:.4f} | {(c_/f_-1)*100:+.1f}% |" if abs(f_) > 1e-9 else f"| {w} | {f_:.4f} | {c_:.4f} | — |")

        md += ["", "**位置先验分解**", "",
               f"- 位置先验自身跨 seed r = **{prior['prior_r']:+.4f}**（{prior['n_bins']} 个相对位置 bin）",
               f"- 逐蛋白相对谱 r = {prior['raw_r']:+.4f}",
               f"- 扣除先验后 r = **{prior['residual_r']:+.4f}**（降幅 {prior['drop_fraction']:.1%}）", ""]

        md += ["**集成（consensus）与 Spearman–Brown**", "",
               "| window | 单seed r | 2v2 | SB预测(2v2) | 超出 | 2v3 | SB预测(2v3) | 超出 |",
               "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for w in windows:
            c = cons[w]
            md.append(
                f"| {w} | {c['single_seed_r']:.4f} | {c['consensus_split_2v2']:.4f} | "
                f"{c['spearman_brown_pred_2v2']:.4f} | {c['excess_2v2']:+.4f} | "
                f"{c['consensus_split_2v3']:.4f} | {c['spearman_brown_pred_2v3']:.4f} | "
                f"{c['excess_2v3']:+.4f} |"
            )
        md += [""]
        log(f"  done ({kind})")

    # 层相加（若已抽取）
    layer_dir = os.path.join(args.prefix_layerall, "ligand_cross_positive")
    if not args.skip_layer_sum and os.path.isdir(layer_dir):
        log("[layer_sum] 层相加分析 ...")
        layers = load_attention_layers(args.prefix_layerall, "ligand_cross_positive")
        n_layers = min(min(v[s].shape[0] for s in v) for v in layers.values())
        log(f"  {len(layers)} proteins, {n_layers} layers")
        variants = {}
        for name in [f"layer{i}" for i in range(n_layers)] + (["sum"] if n_layers >= 2 else []) \
                + (["mean"] if n_layers >= 2 else []):
            variants[name] = {}
        for pid, by_seed in layers.items():
            for s, arr in by_seed.items():
                for i in range(n_layers):
                    variants[f"layer{i}"].setdefault(pid, {})[s] = arr[i]
                if n_layers >= 2:
                    variants["sum"].setdefault(pid, {})[s] = arr.sum(axis=0)
                    variants["mean"].setdefault(pid, {})[s] = arr.mean(axis=0)
        lsum = {}
        for name, prof in variants.items():
            scan = scale_scan(prof, windows, args.n_draws, mode="floor", seed=args.seed)
            lsum[name] = {w: summarize_scan(scan[w]["obs"], scan[w]["null"]) for w in windows}
        summary["layer_sum"] = lsum

        md += ["\n## 层相加（ligand_cross，floor + 循环平移零假设）", "",
               "两层各自沿蛋白 token 求和为 1，因此 `sum` 总质量 2、`mean` 总质量 1；"
               "Pearson r 对正比例缩放不变，所以 **sum 与 mean 的 r 完全相同**，"
               "两者不是独立证据。", "",
               "| 变体 | " + " | ".join(f"r@{w}" for w in windows) + " |",
               "|---|" + "---:|" * len(windows)]
        for name, rows in lsum.items():
            md.append(f"| {name} | " + " | ".join(f"{rows[w]['obs_mean']:.4f}" for w in windows) + " |")

        md += ["", "| window | null_p95(单层) | " + " | ".join(f"{n} 显著率" for n in lsum) + " |",
               "|---:|---:|" + "---:|" * len(lsum)]
        for w in windows:
            md.append(f"| {w} | {lsum[f'layer0'][w]['null_pooled_p95']:.4f} | "
                      + " | ".join(f"{lsum[n][w]['frac_above_own_p95']:.1%}" for n in lsum) + " |")

        if n_layers >= 2:
            # 关键对照：把两层相加等价于"平均两次测量"，若两次测量的误差独立，
            # 则新信度完全由单次信度经 Spearman–Brown 决定。超出才说明互补信息。
            md += ["", "**层相加是否超出 Spearman–Brown 预测**", "",
                   "以单层信度的均值作为 ρ，SB(ρ, k=2) 即\"两次独立误差测量取平均\"的预测值。"
                   "超出为正才说明两层携带**互补**信息；接近 0 则只是精度提升。", "",
                   "| window | 单层 ρ 均值 | 实测 sum r | SB 预测 | 超出 |",
                   "|---:|---:|---:|---:|---:|"]
            layer_sb = {}
            for w in windows:
                rho = float(np.mean([lsum[f"layer{i}"][w]["obs_mean"] for i in range(n_layers)]))
                pred = spearman_brown(rho, float(n_layers))
                obs_sum = lsum["sum"][w]["obs_mean"] if "sum" in lsum else lsum["mean"][w]["obs_mean"]
                layer_sb[int(w)] = {"rho_mean": rho, "obs_sum_r": obs_sum,
                                    "sb_pred": pred, "excess": obs_sum - pred}
                md.append(f"| {w} | {rho:.4f} | {obs_sum:.4f} | {pred:.4f} | {obs_sum-pred:+.4f} |")
            summary["layer_sum_sb"] = layer_sb
        md += [""]

    with open(os.path.join(args.out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    with open(os.path.join(args.out_dir, "tables.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    if args.figure or not args.only_layer:
        try:
            make_figure(summary, os.path.join(args.out_dir, "scale_curve.png"))
        except Exception as exc:  # pragma: no cover - 绘图不影响主结果
            log(f"[warn] 绘图失败: {exc}")
    log(f"\n[done] -> {args.out_dir}/summary.json, tables.md")


if __name__ == "__main__":
    main()
