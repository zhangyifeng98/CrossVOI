# -*- coding: utf-8 -*-
"""Permutation nulls and smoothing helpers for profile-based probes."""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np


def box_smooth(vec: np.ndarray, width: int) -> np.ndarray:
    """Centered moving average with edge handling (same width -> same length)."""
    vec = np.asarray(vec, dtype=float)
    width = max(1, int(width))
    if width <= 1 or vec.size == 0:
        return vec.copy()
    kernel = np.ones(width, dtype=float) / width
    pad = width // 2
    padded = np.pad(vec, (pad, width - 1 - pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def shuffle_profile(profile: np.ndarray,
                    rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Position-shuffled copy of a profile (destroys positional signal)."""
    profile = np.asarray(profile, dtype=float)
    rng = np.random.default_rng(0) if rng is None else rng
    return rng.permutation(profile)


def permutation_pvalue(observed: float, null_values,
                       alternative: str = "greater") -> float:
    """Smoothed permutation p-value ``(1 + #{null >= obs}) / (1 + n_null)``."""
    null = np.asarray(null_values, dtype=float)
    null = null[np.isfinite(null)]
    if not np.isfinite(observed) or null.size == 0:
        return float("nan")
    if alternative == "less":
        count = int((null <= observed).sum())
    elif alternative == "two-sided":
        count = int((np.abs(null) >= abs(observed)).sum())
    else:
        count = int((null >= observed).sum())
    return float((1 + count) / (1 + null.size))


def null_distribution(stat_fn: Callable[[np.random.Generator], float],
                      n_reps: int = 200, seed: int = 0) -> np.ndarray:
    """Evaluate ``stat_fn(rng)`` ``n_reps`` times under one seeded RNG stream."""
    rng = np.random.default_rng(seed)
    return np.array([float(stat_fn(rng)) for _ in range(int(n_reps))], dtype=float)
