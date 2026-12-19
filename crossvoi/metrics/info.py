# -*- coding: utf-8 -*-
"""Information-theoretic estimators.

Kept numerically identical to the definitions used in the paper reports
(binary entropy, binormal MI, binned MI with Miller-Madow correction). Do not
fork a second definition: earlier analyses drifted because two versions of the
binned estimator coexisted.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.stats import norm

N_BINS = 20
GRID = 20001


def h_bin(p):
    """Binary entropy in bits."""
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def mi_binormal(auc: float, p1: float) -> float:
    """``I(S; Y)`` in bit/sample under the equal-variance binormal model."""
    d = norm.ppf(auc) * np.sqrt(2.0)
    s = np.linspace(d - 9.0, 9.0, GRID)
    f1 = norm.pdf(s - d)
    f0 = norm.pdf(s)
    post = p1 * f1 / (p1 * f1 + (1.0 - p1) * f0)
    hcond = np.trapz(h_bin(post) * (p1 * f1 + (1.0 - p1) * f0), s)
    return float(h_bin(p1) - hcond)


def safe_mi_binormal(auc: float, p1: float) -> float:
    """``mi_binormal`` clipped to the (0, 1) AUROC interior; NaN propagates."""
    if not np.isfinite(auc):
        return float("nan")
    return float(mi_binormal(float(np.clip(auc, 1e-6, 1 - 1e-6)), float(p1)))


def fano_pe(h_cond: float) -> float:
    """Binary Fano bound: ``H(Y|S) <= H_b(P_e)`` => ``P_e >= H_b^{-1}(H(Y|S))``."""
    from scipy.optimize import brentq

    h_cond = float(np.clip(h_cond, 0.0, 1.0 - 1e-12))
    if h_cond <= 0:
        return 0.0
    return float(brentq(lambda x: float(h_bin(x)) - h_cond, 1e-9, 0.5))


def mi_binned(y: np.ndarray, s: np.ndarray, k: int = N_BINS) -> Tuple[float, float]:
    """Empirical binned mutual information with Miller-Madow correction."""
    y = np.asarray(y)
    s = np.asarray(s)
    edges = np.unique(np.quantile(s, np.linspace(0, 1, k + 1)))[1:-1]
    b = np.digitize(s, edges)
    hy = float(h_bin(y.mean()))
    hc = 0.0
    for v in np.unique(b):
        m = b == v
        hc += m.mean() * float(h_bin(y[m].mean()))
    nb = max(2, len(edges) + 1)
    mm = (nb - 1) / (2 * len(y) * np.log(2))
    return hy - hc, hy - hc + mm


def auc_rank(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUC with tie handling (no sklearn dependency)."""
    y = np.asarray(y)
    s = np.asarray(s)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sum_ranks = np.bincount(inv, weights=ranks)
    ranks = (sum_ranks / cnt)[inv]
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ---------------------------------------------------------------------------
# Cross-validation folds + ridge probe (out-of-fold scores)
# ---------------------------------------------------------------------------
def kfold_indices(y: np.ndarray, n_folds: int, seed: int) -> List[np.ndarray]:
    """Row-level random k-fold splits."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(y.size)
    return [np.sort(part) for part in np.array_split(order, n_folds)]


def group_kfold_indices(groups: np.ndarray, n_folds: int, seed: int) -> List[np.ndarray]:
    """Grouped k-fold splits: a group never appears on both sides."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    uniq = uniq[rng.permutation(uniq.size)]
    buckets: List[List[np.ndarray]] = [[] for _ in range(n_folds)]
    sizes = np.zeros(n_folds, dtype=np.int64)
    for g in uniq:
        target = int(np.argmin(sizes))
        rows = np.flatnonzero(groups == g)
        buckets[target].append(rows)
        sizes[target] += rows.size
    return [np.sort(np.concatenate(b)) if b else np.asarray([], dtype=np.int64)
            for b in buckets]


def ridge_oof_scores(X: np.ndarray, y: np.ndarray, n_folds: int = 5,
                     alpha: float = 10.0, seed: int = 0,
                     groups: Optional[np.ndarray] = None) -> np.ndarray:
    """Closed-form ridge on 0/1 targets; returns out-of-fold scores.

    ``groups=None`` uses row-level random folds (measures "is the label
    readable from the representation"), which can overestimate AUROC because
    the same protein/ligand appears in train and test. Pass ``groups`` to
    measure generalisation to unseen proteins/ligands.
    """
    y = np.asarray(y).astype(np.int64)
    if groups is None:
        folds = kfold_indices(y, n_folds, seed)
    else:
        folds = group_kfold_indices(np.asarray(groups), n_folds, seed)
    scores = np.full(y.size, np.nan, dtype=np.float64)
    for i, test in enumerate(folds):
        train = np.concatenate([f for j, f in enumerate(folds) if j != i])
        if test.size == 0 or train.size == 0 or y[train].min() == y[train].max():
            continue
        Xtr = X[train].astype(np.float64)
        mu = Xtr.mean(axis=0)
        sd = Xtr.std(axis=0) + 1e-8
        Xtr = (Xtr - mu) / sd
        Xte = (X[test].astype(np.float64) - mu) / sd
        gram = Xtr.T @ Xtr
        gram += alpha * np.eye(gram.shape[0])
        cross = Xtr.T @ y[train].astype(np.float64)
        w = np.linalg.solve(gram, cross)
        scores[test] = Xte @ w
    return scores
