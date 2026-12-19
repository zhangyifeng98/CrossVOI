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
    from crossvoi.core.model import build_model

    arch = {
        "hidden_dim": 16, "protein_self_attn_layers": 1,
        "ligand_self_attn_layers": 1, "cross_attn_layers": 1,
        "num_heads": 2, "fc_hidden_dims": [16], "dropout_rate": 0.0,
        "max_protein_len": 64, "max_ligand_len": 64,
    }
    model = build_model(arch, protein_dim, ligand_dim).eval()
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


def test_p3_library_helpers():
    from crossvoi.core import hf_checkpoint
    from crossvoi.core import publish_checkpoints as pub
    from crossvoi.metrics import scales
    from crossvoi.probes import regional

    # hf_checkpoint spec/layout helpers
    assert hf_checkpoint.parse_hf_spec("hf://owner/repo/run1") == ("owner/repo", "run1")
    assert hf_checkpoint.parse_hf_spec("hf://owner/repo#run2") == ("owner/repo", "run2")
    assert hf_checkpoint.repo_slug("owner/repo") == "owner__repo"
    assert hf_checkpoint._discover_layout(
        ["runs/a/fold_1.pt", "runs/b/best_model.pt", "fold_2.pt"]
    ) == (["a", "b"], True)

    # publish_checkpoints metadata helpers
    hparams = {key: pub.ARCH_DEFAULTS[key] for key in pub.ARCH_KEYS}
    config_json = pub.build_config_json(
        "run_toy",
        {"config": {"protein_model": "esm2", "ligand_model": "morgan",
                    "threshold": 0.5, "seed": 1, "split_strategy": "idx",
                    "idx_split_dir": "splits/seqsim_t07_seed1"}},
        hparams,
        ["fold_1.pt"],
    )
    assert config_json["format"] == "crossvoi-checkpoint-v1"
    assert config_json["split"]["split_dir"] == "splits/seqsim_t07_seed1"
    minimal = pub.build_minimal_metrics("run_toy", config_json)
    assert minimal["run_name"] == "run_toy"
    card = pub.build_model_card(
        "owner/repo",
        [{"run_name": "run_toy", "config_json": config_json,
          "metrics": {"final_metrics": {"roc_auc": 0.8}}}],
        include_metrics=True,
    )
    assert "run_toy" in card and "ROC AUC" in card and "Split" in card

    # fold_checkpoints sorting and stage_run metadata flags
    import json
    import tempfile
    from crossvoi.core.model import ProteinLigandInteractionModel

    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "random_cv_seed1_demo"
        stage_dir = Path(tmp) / "staging"
        run_dir.mkdir(parents=True)
        arch = {
            "hidden_dim": 8, "protein_self_attn_layers": 1,
            "ligand_self_attn_layers": 1, "cross_attn_layers": 1,
            "num_heads": 2, "fc_hidden_dims": [16], "dropout_rate": 0.0,
            "max_protein_len": 32, "max_ligand_len": 16,
        }
        model = ProteinLigandInteractionModel(
            protein_embed_dim=4, ligand_embed_dim=3, pooling="masked_mean", **arch
        )
        for fold in (2, 1):
            torch.save(model.state_dict(), run_dir / f"fold_{fold}.pt")
        (run_dir / "folds.json").write_text(json.dumps({
            "fold_1": {"train": [0], "val": [1]},
            "fold_2": {"train": [1], "val": [0]},
        }), encoding="utf-8")
        (run_dir / "oof_preds.csv").write_text(
            "fold,idx,label,prob\n1,0,1,0.9\n", encoding="utf-8")
        (run_dir / "fold_metrics.csv").write_text("fold,roc_auc\n1,0.8\n", encoding="utf-8")
        (run_dir / "metrics.json").write_text(json.dumps({
            "run_name": run_dir.name,
            "config": {"split_strategy": "random", "seed": 1, "n_splits": 2,
                       "threshold": 0.5, "protein_model": "esm2",
                       "ligand_model": "morgan", **arch},
            "model_hparams": {**arch, "protein_embed_dim": 4,
                              "ligand_embed_dim": 3, "pooling": "masked_mean"},
            "final_metrics": {"roc_auc": 0.8},
        }), encoding="utf-8")
        assert [p.name for p in hf_checkpoint.fold_checkpoints(run_dir)] == [
            "fold_1.pt", "fold_2.pt"]
        no_meta = pub.stage_run(
            run_dir, stage_dir / "a", include_folds_json=False, include_predictions=False)
        assert not no_meta["has_folds_json"] and not no_meta["has_predictions"]
        with_meta = pub.stage_run(
            run_dir, stage_dir / "b", include_folds_json=True, include_predictions=True)
        staged = stage_dir / "b" / "runs" / run_dir.name
        assert with_meta["has_folds_json"] and with_meta["has_predictions"]
        assert (staged / "folds.json").is_file()
        assert (staged / "oof_preds.csv").is_file()
        assert (staged / "fold_metrics.csv").is_file()
        assert with_meta["config_json"]["split"]["seed"] == 1

        # resolve_checkpoint: run-name precedence and conflict detection
        original_fetch = hf_checkpoint.fetch_run
        calls = {}

        def _fake_fetch(repo_id, run_name=None, **kwargs):
            calls["repo_id"] = repo_id
            calls["run_name"] = run_name
            return run_dir

        hf_checkpoint.fetch_run = _fake_fetch
        try:
            hf_checkpoint.resolve_checkpoint("hf://owner/repo", run_dir="run_a")
            assert calls == {"repo_id": "owner/repo", "run_name": "run_a"}
            hf_checkpoint.resolve_checkpoint("hf://owner/repo/run_a", run_dir="run_a")
            assert calls == {"repo_id": "owner/repo", "run_name": "run_a"}
            try:
                hf_checkpoint.resolve_checkpoint("hf://owner/repo/run_a", run_dir="run_b")
                raise AssertionError("expected ValueError for conflicting run names")
            except ValueError:
                pass
        finally:
            hf_checkpoint.fetch_run = original_fetch

    # regional statistics helpers
    rng = np.random.default_rng(1)
    profiles = {}
    for pid in range(4):
        L = 80 + pid * 5
        base = rng.normal(size=L)
        profiles[pid] = {seed: base + 0.2 * rng.normal(size=L) for seed in range(1, 6)}
    hist = regional.relative_position_hist(np.arange(10.0), nb=4)
    assert hist.shape == (4,) and abs(hist.sum() - 1.0) < 1e-12
    assert regional.spearman_brown(0.5, 2.0) > 0.5
    scan = regional.scale_scan(profiles, windows=(5, 10), n_draws=2, mode="floor", seed=0)
    assert set(scan) == {5, 10}
    assert regional.position_prior_control(profiles, nb=5)["n_protein"] == 4
    cons = regional.consensus_diagnostics(profiles, windows=(5,), mode="floor")
    assert 5 in cons
    assert "spearman_brown_pred_2v2" in cons[5]
    assert scales.block_mean(np.arange(10.0), 5, "floor").size == 2


def test_artifacts_roundtrip(tmp_path=None):
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        target = artifacts.write_manifest(tmp, {"x": np.array([1, 2]), "y": 1.5})
        payload = artifacts.read_json(target)
        assert payload == {"x": [1, 2], "y": 1.5}


def test_library_and_tool_imports():
    """Structural checks: library imports without cwd/tools, tools expose main."""
    import subprocess

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["MPLBACKEND"] = "Agg"
    project = str(PROJECT_ROOT)
    tests_dir = str(PROJECT_ROOT / "tests")

    lib_code = (
        "import importlib, pathlib\n"
        f"root = pathlib.Path({project!r}) / 'crossvoi'\n"
        "bad, mods = [], []\n"
        "for p in sorted(root.rglob('*.py')):\n"
        "    mod = '.'.join(p.relative_to(root.parent).with_suffix('').parts)\n"
        "    if p.name == '__init__.py':\n"
        "        mod = mod.rsplit('.', 1)[0]\n"
        "    mods.append(mod)\n"
        "for m in mods:\n"
        "    try:\n"
        "        importlib.import_module(m)\n"
        "    except Exception as exc:\n"
        "        bad.append((m, type(exc).__name__, str(exc)))\n"
        "assert not bad, bad\n"
        "print(len(mods))\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", lib_code], cwd=tests_dir,
        env={**env, "PYTHONPATH": project}, capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stderr
    assert int(res.stdout.strip()) >= 50

    tool_code = (
        "import importlib, pathlib\n"
        f"tools = pathlib.Path({project!r}) / 'tools'\n"
        "bad = []\n"
        "names = [p.stem for p in sorted(tools.glob('*.py')) "
        "if not p.name.startswith('_')]\n"
        "for n in names:\n"
        "    try:\n"
        "        m = importlib.import_module(n)\n"
        "        if not callable(getattr(m, 'main', None)):\n"
        "            bad.append((n, 'missing main'))\n"
        "    except Exception as exc:\n"
        "        bad.append((n, type(exc).__name__, str(exc)))\n"
        "assert not bad, bad\n"
        "print(len(names))\n"
    )
    tool_path = project + os.pathsep + str(PROJECT_ROOT / "tools")
    res = subprocess.run(
        [sys.executable, "-c", tool_code], cwd=tests_dir,
        env={**env, "PYTHONPATH": tool_path}, capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stderr
    assert int(res.stdout.strip()) >= 30


def test_single_seed_edge_cases():
    """Single-seed runs must not crash aggregation or the reproducibility report."""
    import tempfile

    from crossvoi.probes import attention as attention_probe
    from crossvoi.probes import reproducibility as repro_probe

    profile = np.array([0.2, 0.3, 0.5], dtype=np.float64)
    per_protein = {
        0: {1: {"profile": profile, "length": 3, "name": "P0",
                "sequence": "ACD", "n_voc": 2}},
    }
    summary, agreement, _, _, mean_profiles = attention_probe.summarise(
        per_protein, min_seeds=1, top_k=(5,)
    )
    assert len(summary) == 1 and 0 in mean_profiles
    assert list(agreement.columns) == [
        "protein_idx", "name", "seed_a", "seed_b", "pearson_r"
    ]
    assert agreement.empty

    payload = {
        "input_dir": "shards",
        "n_shards": 1,
        "n_partial": 0,
        "n_proteins": 1,
        "seed_counts": {1: 1},
        "levels": {
            "split_half_mean": None,
            "same_seed_fold_mean": None,
            "across_seed_mean": None,
            "null_mean": None,
        },
        "split_half_ligands": None,
        "same_seed_different_fold": None,
        "across_seed": {
            "observed": {"n": 0},
            "null": {"n": 0},
            "fraction_above_null_p99": None,
            "windowed": {},
        },
        "verdict": "single-seed smoke test",
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "reproducibility.md")
        repro_probe.write_report(path, payload)
        text = Path(path).read_text(encoding="utf-8")
    assert "n/a" in text and "single-seed smoke test" in text


def test_toy_demo_script_help():
    import subprocess

    script = PROJECT_ROOT / "examples/toy/run_demo.py"
    res = subprocess.run(
        [sys.executable, str(script), "--help"], cwd=str(PROJECT_ROOT),
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stderr
    assert "extract -> metrics -> report" in res.stdout


def test_no_legacy_imports_in_library():
    """Inside ``crossvoi`` only the two bridge modules may touch root modules."""
    import re

    pattern = re.compile(
        r"^\s*(?:from|import)\s+"
        r"(models|utils|train|predict|attention_extraction|"
        r"extract_multi_attention|data2feature|search_threshold)\b"
    )
    allowed = {Path("crossvoi/core/model.py"), Path("crossvoi/core/encoders.py")}
    offenders = []
    for path in sorted((PROJECT_ROOT / "crossvoi").rglob("*.py")):
        rel = path.relative_to(PROJECT_ROOT)
        if rel in allowed:
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.match(line):
                offenders.append(f"{rel}:{lineno}: {line.strip()}")
    assert not offenders, offenders


def test_classification_metrics_matches_train():
    """The shared metric helper reproduces ``train.compute_metrics`` exactly."""
    from train import compute_metrics as train_metrics

    labels = np.array([0, 0, 1, 1, 1, 0, 1, 0])
    probs = np.array([0.1, 0.4, 0.8, 0.6, 0.9, 0.2, 0.55, 0.3])
    for threshold in (0.5, 0.7):
        expected = train_metrics(labels, probs, threshold=threshold)
        actual = stats.classification_metrics(labels, probs, threshold=threshold)
        assert set(expected) == set(actual)
        for key in expected:
            assert abs(expected[key] - actual[key]) < 1e-12, (key, expected, actual)
    single = stats.classification_metrics(np.array([1, 1, 1]),
                                          np.array([0.2, 0.6, 0.9]))
    single_ref = train_metrics(np.array([1, 1, 1]), np.array([0.2, 0.6, 0.9]))
    assert single["roc_auc"] == single_ref["roc_auc"] == 0.0
    assert single["pr_auc"] == single_ref["pr_auc"] == 0.0


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"[ok] {name}")
    print("ALL TESTS PASSED")
