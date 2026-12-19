# -*- coding: utf-8 -*-
"""Effective-rank and anisotropy metrics (single implementation for all probes)."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch


def effective_rank(x: torch.Tensor, center: bool = True) -> Dict[str, float]:
    """Spectral-entropy effective rank (Roy & Vetterli 2007) plus rank90/rank95.

    ``eff_rank = exp(-sum_i p_i log p_i)`` with ``p_i = s_i / sum_j s_j`` over the
    singular values of ``x``. After centering, the upper bound is
    ``min(n - 1, d)``, so ``n_rows`` must be clearly larger than ``d`` for the
    number to measure capacity rather than sample size.
    """
    x = x.to(torch.float32)
    if center:
        x = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)  # descending singular values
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
    """Mean pairwise cosine similarity on random pairs (anisotropy indicator).

    Random pair sampling keeps memory constant and avoids BLAS matmul on large
    vectors (this repository runs on a host where BLAS ``np.dot`` is abnormally
    slow on long vectors).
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
    sim = (x[idx[:, 0]] * x[idx[:, 1]]).sum(dim=1)
    return float(sim.mean())


def masked_mean_np(feat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """``(n, L, D) + (n, L) -> (n, D)`` masked mean (numpy broadcast)."""
    w = mask[..., None].astype(np.float32)
    denom = np.clip(w.sum(axis=1), 1.0, None)
    return (feat * w).sum(axis=1) / denom
