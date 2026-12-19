# -*- coding: utf-8 -*-
"""Window-scale transforms and circular-shift null summaries.

These numerical helpers were originally defined in
``tools/regional_statistics.py`` and are shared by the regional scan,
cross-metric convergence and future attention reliability probes. They are
kept here so ``crossvoi.probes`` does not depend on legacy CLI modules while
the old tools keep working unchanged.
"""

from __future__ import annotations

import math

import numpy as np

# 默认扫描尺度。1 = 残基级；10~20 ≈ 一个跨膜螺旋；50 ≈ 单个结构域下限。
DEFAULT_WINDOWS = (1, 2, 5, 10, 20, 50)
DEFAULT_N_DRAWS = 20
DEFAULT_NB_PRIOR = 20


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
