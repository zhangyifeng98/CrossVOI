# -*- coding: utf-8 -*-
"""Minimal self-tests for the crossvoi core / metrics layer.

Run directly (``python tests/test_core.py``) or via pytest. Uses synthetic data
and the toy example cache; requires neither GPU nor trained checkpoints.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from crossvoi.core import adapter as A
from crossvoi.core import artifacts, data
from crossvoi.metrics import bootstrap, info, nulls, rank, stats


def test_feature_cache_toy():
    cache = data.load_feature_cache(str(PROJECT_ROOT / "examples/toy/toy_features.npz"))
    assert cache["protein"].ndim == 3
    assert cache["protein_mask"].dtype == bool
    labels = data.load_labels(cache, str(PROJECT_ROOT / "examples/toy/toy_dataset.csv"))
    assert labels.shape[0] == cache["protein_indices"].shape[0]
    assert set(np.unique(labels)) <= {0, 1}


def test_pooling_and_true_length():
    x = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]]])
    mask = torch.tensor([[True, True, False]])
    pooled = A.pool(x, mask)
    assert torch.allclose(pooled, torch.tensor([[2.0, 2.0]]))
    assert A.true_length(np.array([True, True, False, False])) == 2
    np_pooled = A.pool_np(np.array([[[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]]]),
                          np.array([[True, True, False]]))
    assert np.allclose(np_pooled, np.array([[2.0, 2.0]]))


def test_effective_rank():
    torch.manual_seed(0)
    x = torch.randn(400, 8)
    out = rank.effective_rank(x, center=True)
    assert 1.0 < out["eff_rank"] <= 8.0 + 1e-6
    assert out["rank90"] <= out["n_sv"]
    cos = rank.mean_pairwise_cosine(torch.randn(50, 4), n_pairs=500,
                                    generator=torch.Generator().manual_seed(0))
    assert np.isfinite(cos)


def test_info_and_stats():
    y = np.array([0, 0, 1, 1, 0, 1, 1, 0])
    s = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.7, 0.6, 0.4])
    assert info.auc_rank(y, s) == 1.0
    small, corrected = info.mi_binned(y, s, k=4)
    assert corrected >= small
    assert np.isfinite(info.mi_binormal(0.9, 0.5))
    assert np.isfinite(info.h_bin(0.5)) and abs(float(info.h_bin(0.5)) - 1.0) < 1e-9
    assert stats.safe_pearson(s, s) > 0.99
    assert stats.pearson(s, s) > 0.99
    profile = np.array([0.1, 0.2, 0.7])
    assert 0.0 <= stats.normalised_entropy(profile) <= 1.0
    assert 0.0 <= stats.gini_coefficient(profile) <= 1.0
    assert stats.top_indices(profile, 2) == [3, 2]
    assert abs(stats.centre_of_mass(profile) - (1 * 0.1 + 2 * 0.2 + 3 * 0.7)) < 1e-9


def test_ridge_and_bootstrap_and_nulls():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4))
    y = (X[:, 0] > 0).astype(int)
    scores = info.ridge_oof_scores(X, y, n_folds=3, alpha=1.0, seed=0)
    assert np.isfinite(scores).all()
    groups = rng.integers(0, 10, size=60)
    scores_g = info.ridge_oof_scores(X, y, n_folds=3, alpha=1.0, seed=0, groups=groups)
    assert np.isfinite(scores_g).all()
    point, low, high = bootstrap.bootstrap_ci(np.arange(10.0), seed=0)
    assert low <= point <= high
    diff = bootstrap.paired_bootstrap_diff(np.arange(10.0) + 1.0, np.arange(10.0), seed=0)
    assert abs(diff["diff"] - 1.0) < 1e-9
    smoothed = nulls.box_smooth(np.array([1.0, 1.0, 1.0, 1.0]), 3)
    assert np.allclose(smoothed, 1.0)
    assert nulls.permutation_pvalue(1.0, [0.1, 0.2, 0.3]) == 1.0 / 4.0


def test_adapter_readout_and_batches():
    cache = data.load_feature_cache(str(PROJECT_ROOT / "examples/toy/toy_features.npz"))
    protein_dim = cache["protein"].shape[-1]
    ligand_dim = cache["ligand"].shape[-1]
    from models import ProteinLigandInteractionModel

    model = ProteinLigandInteractionModel(
        protein_embed_dim=protein_dim, ligand_embed_dim=ligand_dim,
        hidden_dim=16, protein_self_attn_layers=1, ligand_self_attn_layers=1,
        cross_attn_layers=1, num_heads=2, fc_hidden_dims=[16], dropout_rate=0.0,
        max_protein_len=64, max_ligand_len=64,
    ).eval()
    adapter = A.ModelAdapter(model, hidden_dim=16)
    rows = np.arange(4)
    collected = []
    with adapter.readout_capture() as holder:
        with torch.no_grad():
            for _, P, L, pm, lm in adapter.iter_batches(cache, rows, batch_size=2):
                adapter.forward(P, L, pm, lm)
                collected.append(holder["combined"].clone())
    combined = torch.cat(collected, dim=0)
    assert combined.shape == (4, 32)
    prot_mean, lig_mean = adapter.input_masked_means(cache, rows)
    assert prot_mean.shape == (4, protein_dim)
    assert lig_mean.shape == (4, ligand_dim)


def test_artifacts_roundtrip(tmp_path=None):
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        target = artifacts.write_manifest(tmp, {"x": np.array([1, 2]), "y": 1.5})
        payload = artifacts.read_json(target)
        assert payload == {"x": [1, 2], "y": 1.5}


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"[ok] {name}")
    print("ALL TESTS PASSED")
