# -*- coding: utf-8 -*-
"""Descriptive statistics and profile-shape metrics shared by probes."""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson r without BLAS.

    This host has a pathological BLAS (``np.dot`` on large vectors is ~100x
    slower than elementwise ops), so the correlation is computed from explicit
    elementwise products. Vectors here are a few hundred elements long.
    """
    if x.size != y.size or x.size < 2:
        return float("nan")
    a = x - x.mean()
    b = y - y.mean()
    denominator = np.sqrt(float((a * a).sum()) * float((b * b).sum()))
    if denominator <= 0:
        return float("nan")
    return float((a * b).sum() / denominator)


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson r via numpy (used by the reproducibility diagnostics)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 2 or y.size < 2 or x.size != y.size:
        return float("nan")
    sx = x.std()
    sy = y.std()
    if sx <= 0 or sy <= 0:
        return float("nan")
    return float(((x - x.mean()) * (y - y.mean())).mean() / (sx * sy))


def describe(values) -> Dict[str, float]:
    """mean / median / min / max / p10 / p90 over the finite entries."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "p10": float(np.percentile(arr, 10)),
        "p90": float(np.percentile(arr, 90)),
    }


def normalised_entropy(profile: np.ndarray) -> float:
    """Shannon entropy divided by ``log(length)`` (1.0 = uniform)."""
    if profile.size < 2:
        return float("nan")
    positive = profile[profile > 0]
    if positive.size == 0:
        return float("nan")
    entropy = -float((positive * np.log(positive)).sum())
    return entropy / float(np.log(profile.size))


def gini_coefficient(profile: np.ndarray) -> float:
    """Gini coefficient (0 = uniform, 1 = all mass on one residue)."""
    if profile.size < 2:
        return float("nan")
    ordered = np.sort(profile)
    count = ordered.size
    cumulative = np.cumsum(ordered)
    total = float(cumulative[-1])
    if total <= 0:
        return float("nan")
    index = np.arange(1, count + 1, dtype=np.float64)
    return float((2.0 * float((index * ordered).sum())) / (count * total) - (count + 1.0) / count)


def centre_of_mass(profile: np.ndarray) -> float:
    """Mean residue position weighted by the profile (1-based)."""
    total = float(profile.sum())
    if total <= 0:
        return float("nan")
    positions = np.arange(1, profile.size + 1, dtype=np.float64)
    return float((positions * profile).sum() / total)


def top_indices(profile: np.ndarray, k: int) -> List[int]:
    """1-based indices of the k highest values (ties broken by index)."""
    if profile.size == 0:
        return []
    k = min(int(k), profile.size)
    selected = np.argpartition(-profile, k - 1)[:k]
    selected = selected[np.argsort(-profile[selected])]
    return [int(index) + 1 for index in selected]


def auc_of(y: np.ndarray, score: np.ndarray) -> float:
    """AUROC; returns NaN for a single class or too few samples."""
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y).astype(np.int64)
    score = np.asarray(score, dtype=np.float64)
    keep = np.isfinite(score)
    if keep.sum() < 2 or y[keep].min() == y[keep].max():
        return float("nan")
    return float(roc_auc_score(y[keep], score[keep]))


def classification_metrics(labels, probs,
                           threshold: float = 0.5) -> Dict[str, float]:
    """Binary classification metrics, same definitions as ``train.compute_metrics``.

    Thresholded metrics use ``probs >= threshold``; the two AUCs are ``0.0``
    when only one class is present (matching the training pipeline).
    """
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    labels = np.asarray(labels)
    probs = np.asarray(probs)
    pred_bin = (probs >= float(threshold)).astype(int)
    two_classes = len(np.unique(labels)) > 1
    return {
        "accuracy": float(accuracy_score(labels, pred_bin)),
        "precision": float(precision_score(labels, pred_bin, zero_division=0)),
        "recall": float(recall_score(labels, pred_bin, zero_division=0)),
        "f1": float(f1_score(labels, pred_bin, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probs)) if two_classes else 0.0,
        "pr_auc": float(average_precision_score(labels, probs)) if two_classes else 0.0,
    }
