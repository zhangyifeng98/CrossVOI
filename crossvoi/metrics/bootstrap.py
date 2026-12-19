# -*- coding: utf-8 -*-
"""Bootstrap confidence intervals for probe statistics."""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np


def bootstrap_ci(values, stat: Callable[[np.ndarray], float] = np.mean,
                 n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> Tuple[float, float, float]:
    """Percentile bootstrap CI for ``stat`` over ``values``.

    Returns ``(point, low, high)`` where ``(low, high)`` is the central
    ``1 - alpha`` interval.
    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot = np.array([stat(arr[row]) for row in idx], dtype=float)
    point = float(stat(arr))
    low = float(np.percentile(boot, 100.0 * alpha / 2.0))
    high = float(np.percentile(boot, 100.0 * (1.0 - alpha / 2.0)))
    return point, low, high


def paired_bootstrap_diff(a, b, stat: Callable[[np.ndarray], float] = np.mean,
                          n_boot: int = 2000, alpha: float = 0.05,
                          seed: int = 0) -> dict:
    """Paired bootstrap of ``stat(a) - stat(b)`` on aligned samples.

    Resamples the *pairs* (same indices for ``a`` and ``b``), which is the
    correct null when both measurements come from the same proteins/rows.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired samples must have the same shape, got {a.shape} vs {b.shape}")
    n = a.size
    if n == 0:
        return {"diff": float("nan"), "low": float("nan"), "high": float("nan"),
                "p_two_sided": float("nan")}
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=float)
    observed = float(stat(a) - stat(b))
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = stat(a[idx]) - stat(b[idx])
    low = float(np.percentile(diffs, 100.0 * alpha / 2.0))
    high = float(np.percentile(diffs, 100.0 * (1.0 - alpha / 2.0)))
    # Two-sided bootstrap p-value around 0.
    p = 2.0 * min(float((diffs <= 0).mean()), float((diffs >= 0).mean()))
    return {"diff": observed, "low": low, "high": high,
            "p_two_sided": min(1.0, max(0.0, p))}


def paired_bootstrap_stat(a, b, stat: Callable[[np.ndarray, np.ndarray], float],
                          n_boot: int = 2000, alpha: float = 0.05,
                          seed: int = 0) -> Tuple[float, float, float]:
    """Paired bootstrap for a two-sample statistic (e.g. paired AUC difference)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired samples must have the same shape, got {a.shape} vs {b.shape}")
    n = a.size
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[i] = stat(a[idx], b[idx])
    return (float(stat(a, b)),
            float(np.percentile(boot, 100.0 * alpha / 2.0)),
            float(np.percentile(boot, 100.0 * (1.0 - alpha / 2.0))))
