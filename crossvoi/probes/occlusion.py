# -*- coding: utf-8 -*-
"""Residue-level occlusion attribution (``occlusion_profile`` kernel).

Migrated from ``tools/occlusion_attribution.py`` (P3). The numerical
behaviour, sampling, output filenames and report fields are unchanged; the
probe now lives in the ``crossvoi`` package, writes a small
``SUMMARY.json`` conforming to the ``occlusion_profile`` schema and records
its provenance in ``run_meta.json``.

Background
----------
Attention analysis showed very low cross-seed per-residue consistency
(``ligand_cross`` r ≈ +0.118). Two explanations are possible: (a) the task
has no stable residue-level signal, or (b) the signal exists but the readout
misses it. This probe gives an attention-independent criterion via occlusion:
replace residue ``i`` with the mean of all valid residue features, re-run the
forward pass and record ``Δlogit_i``. If the Δ profile agrees across seeds
(r > 0.5), residue-level signal exists and attention failed to learn it.

Key implementation choices
--------------------------
1) Stack the ``L`` occlusion variants of a sample into one batch (one forward
   pass per chunk) instead of per-residue forwards.
2) Truncate to the true length (verified identical to padded forward within
   float32 precision).
3) Never use numpy ``@`` / ``np.dot`` (pathological BLAS speed on some hosts).
4) Confirm each sample is in the val split of its (seed, fold) before using
   it, so attribution is never computed on training rows.

Outputs (written to ``--out_dir``)
----------------------------------
    sample_index.csv              reproducible sampling manifest
    profiles/seed{s}_fold{k}.npz  per-shard Δ profiles
    occlusion_profiles.npz        pooled (n_sample, n_seed, maxL) profiles
    per_sample_consistency.csv    sample-level consistency / concentration
    per_or_consistency.csv        per-OR aggregates
    consistency_by_npos.png       consistency vs OR data richness (skipped in smoke)
    effect_size_summary.json      legacy effect-size / null / verdict payload
    SUMMARY.json                  schema-stamped payload (``occlusion_profile``)
    run_meta.json                 provenance manifest
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from crossvoi.core import schema
from crossvoi.core.artifacts import ensure_dir, write_json
from crossvoi.core.data import load_feature_cache
from crossvoi.core.model import ProteinLigandInteractionModel, build_arch_config, resolve_device

# Attention-analysis anchors, kept for comparison in the report.
ATTENTION_CROSS_R = 0.1181
ATTENTION_NULL_P99 = 0.1331
ATTENTION_SELF_R = 0.2764
ATTENTION_SAME_CKPT_SPLIT_HALF = 0.998

MAX_PROTEIN_LEN = 400

DEFAULT_RUNS_ROOT = "runs_poolfix"
DEFAULT_SPLIT = "sequence"
DEFAULT_DATASET = "data/Origin_data.csv"
DEFAULT_FEATURE_CACHE = "data/Origin_data_features.npz"
DEFAULT_OUT_DIR = "reports/occlusion_attribution"


# ---------------------------------------------------------------------------
# Small helpers (deliberately avoid numpy BLAS dot)
# ---------------------------------------------------------------------------
def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise Pearson implemented element-wise (supports (n, L) inputs)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    am = a - a.mean(axis=1, keepdims=True)
    bm = b - b.mean(axis=1, keepdims=True)
    num = (am * bm).sum(axis=1)
    den = np.sqrt((am * am).sum(axis=1) * (bm * bm).sum(axis=1))
    out = np.zeros_like(num)
    ok = den > 1e-12
    out[ok] = num[ok] / den[ok]
    return out


def _rankdata(x: np.ndarray) -> np.ndarray:
    """1D average ranks (ties averaged), pure numpy."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1, dtype=np.float64)
    sx = x[order]
    i = 0
    n = len(x)
    while i < n:
        j = i
        while j + 1 < n and sx[j + 1] == sx[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    return float(_safe_pearson(_rankdata(a)[None, :], _rankdata(b)[None, :])[0])


def _gini(x: np.ndarray) -> float:
    """Gini coefficient (non-negative input). 0 = uniform, →1 = concentrated."""
    v = np.sort(np.asarray(x, dtype=np.float64))
    n = len(v)
    s = v.sum()
    if n == 0 or s <= 1e-12:
        return float("nan")
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * (idx * v).sum()) / (n * s) - (n + 1.0) / n)


def _top_share(x: np.ndarray, frac: float = 0.05) -> float:
    v = np.sort(np.asarray(x, dtype=np.float64))[::-1]
    s = v.sum()
    if s <= 1e-12:
        return float("nan")
    k = max(1, int(round(len(v) * frac)))
    return float(v[:k].sum() / s)


def _circular_shift(x: np.ndarray, shift: int) -> np.ndarray:
    if shift % len(x) == 0:
        shift = 1
    return np.roll(x, shift)


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p) - np.log1p(-p)


def progress(done: int, total: int, t0: float, prefix: str = "") -> None:
    frac = done / max(1, total)
    width = 28
    filled = int(width * frac)
    bar = "#" * filled + "-" * (width - filled)
    el = time.time() - t0
    eta = el / max(1e-9, frac) - el
    sys.stdout.write(f"\r{prefix}[{bar}] {done}/{total} {frac*100:5.1f}%  "
                     f"{el:6.1f}s  eta {eta:6.1f}s ")
    sys.stdout.flush()
    if done >= total:
        sys.stdout.write("\n")


def _pad_stack(items: Sequence[np.ndarray], width: int) -> np.ndarray:
    """Stack variable-length 1D profiles into (n, width), zero-padded."""
    out = np.zeros((len(items), width), dtype=np.float32)
    for i, v in enumerate(items):
        v = np.asarray(v, dtype=np.float32)
        m = min(len(v), width)
        out[i, :m] = v[:m]
    return out


def consistency_block(profiles: np.ndarray, lengths: np.ndarray,
                      seed_pairs: Sequence[Tuple[int, int]], n_draws: int,
                      rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cross-seed per-sample consistency and circular-shift null.

    Returns ``(obs, null, gini_null)`` where ``obs`` is ``(n_sample,)``,
    ``null`` is ``(n_draws, n_sample)`` and ``gini_null`` is
    ``(n_draws, n_sample)``. Circular shifts (not permutations) are used for
    the null so that per-profile marginal distributions and autocorrelation
    are preserved while peak alignment across seeds is broken (Gini is
    permutation invariant, so permutations would be a useless null).
    """
    n = profiles.shape[0]
    n_seed = profiles.shape[1]
    obs = np.full(n, np.nan)
    null = np.full((n_draws, n), np.nan)
    gini_null = np.full((n_draws, n), np.nan)
    for k in range(n):
        L = int(lengths[k])
        p = profiles[k, :, :L]
        if L < 3 or not np.isfinite(p).all():
            continue
        obs[k] = float(np.nanmean([_safe_pearson(p[a][None, :], p[b][None, :])[0]
                                   for a, b in seed_pairs]))
        for rep in range(n_draws):
            shifted = np.stack([_circular_shift(p[s], int(rng.integers(1, L)))
                                for s in range(n_seed)])
            null[rep, k] = float(np.nanmean([
                _safe_pearson(shifted[a][None, :], shifted[b][None, :])[0]
                for a, b in seed_pairs]))
            gini_null[rep, k] = _gini(np.abs(shifted).mean(axis=0))
    return obs, null, gini_null


# ---------------------------------------------------------------------------
# Run discovery / fold ownership
# ---------------------------------------------------------------------------
def discover_runs(runs_root: str, split: str, seeds: Optional[Sequence[int]]) -> Dict[int, str]:
    """Find the newest run directory for each seed.

    ``runs_root`` may be a local directory or an ``hf://<owner>/<repo>`` spec.
    """
    if isinstance(runs_root, str) and runs_root.startswith("hf://"):
        from crossvoi.core import hf_checkpoint
        runs_root = str(hf_checkpoint.resolve_runs_root(runs_root))
    runs: Dict[int, str] = {}
    for seed in (seeds if seeds else range(1, 100)):
        cands = sorted(glob.glob(os.path.join(runs_root, f"{split}_cv_seed{seed}_*")))
        cands = [c for c in cands if os.path.isdir(c) and os.path.isfile(os.path.join(c, "folds.json"))]
        if cands:
            runs[int(seed)] = cands[-1]
    if not runs:
        raise FileNotFoundError(f"在 {runs_root} 下没找到任何 {split}_cv_seed* 运行目录")
    return runs


def build_fold_maps(runs: Dict[int, str]) -> Tuple[Dict[int, Dict[int, int]], Dict[int, List[int]]]:
    """Return (seed -> {row_idx: fold_id}) and (seed -> available fold ids)."""
    maps: Dict[int, Dict[int, int]] = {}
    folds_per_seed: Dict[int, List[int]] = {}
    for seed, run_dir in runs.items():
        with open(os.path.join(run_dir, "folds.json"), "r", encoding="utf-8") as f:
            payload = json.load(f)
        mapping: Dict[int, int] = {}
        fold_ids: List[int] = []
        for key, body in payload.items():
            fid = int(key.split("_")[-1])
            fold_ids.append(fid)
            for idx in body["val"]:
                mapping[int(idx)] = fid
        maps[seed] = mapping
        folds_per_seed[seed] = sorted(fold_ids)
    return maps, folds_per_seed


# ---------------------------------------------------------------------------
# Occlusion core
# ---------------------------------------------------------------------------
def occlude_residues(model, prot: torch.Tensor, lig: torch.Tensor,
                     prot_len: int, lig_len: int, mode: str,
                     chunk: int) -> np.ndarray:
    """Return a length-``prot_len`` Δlogit array relative to the original forward."""
    device = prot.device
    base = prot[0, :prot_len]                       # (L, D)
    lig_cut = lig[:, :lig_len]                      # (1, S, D2)
    pm_full = torch.ones(prot_len, dtype=torch.bool, device=device)
    lm_full = torch.ones(lig_len, dtype=torch.bool, device=device)

    if mode == "mean":
        repl = base.mean(dim=0)                     # (D,)
    elif mode == "zero":
        repl = torch.zeros(base.shape[-1], dtype=base.dtype, device=device)
    else:
        raise ValueError(f"未知的遮挡模式: {mode}")

    with torch.no_grad():
        p0 = model(prot[:, :prot_len], lig_cut, pm_full[None, :], lm_full[None, :])
        logit0 = float(_logit(p0.flatten().cpu().numpy())[0])

    deltas = np.empty(prot_len, dtype=np.float64)
    lig_rep = lig_cut.expand(prot_len, -1, -1)      # view, no copy
    for start in range(0, prot_len, chunk):
        end = min(start + chunk, prot_len)
        block = base.unsqueeze(0).repeat(end - start, 1, 1)   # (b, L, D)
        rows = torch.arange(end - start, device=device)
        block[rows, rows + start, :] = repl
        with torch.no_grad():
            out = model(block, lig_rep[start:end],
                        pm_full[None, :].expand(end - start, -1),
                        lm_full[None, :].expand(end - start, -1))
        deltas[start:end] = _logit(out.flatten().cpu().numpy())
    return deltas - logit0


def occlude_ligand(model, prot: torch.Tensor, lig: torch.Tensor,
                   prot_len: int, lig_len: int, chunk: int) -> np.ndarray:
    """Ligand-side positive control: per-token mean replacement, returns Δlogit."""
    device = prot.device
    base = lig[0, :lig_len]
    p_cut = prot[:, :prot_len]
    pm_full = torch.ones(prot_len, dtype=torch.bool, device=device)
    lm_full = torch.ones(lig_len, dtype=torch.bool, device=device)
    repl = base.mean(dim=0)

    with torch.no_grad():
        p0 = model(p_cut, lig[:, :lig_len], pm_full[None, :], lm_full[None, :])
        logit0 = float(_logit(p0.flatten().cpu().numpy())[0])

    deltas = np.empty(lig_len, dtype=np.float64)
    lig_rep = p_cut.expand(lig_len, -1, -1)
    for start in range(0, lig_len, chunk):
        end = min(start + chunk, lig_len)
        block = base.unsqueeze(0).repeat(end - start, 1, 1)
        rows = torch.arange(end - start, device=device)
        block[rows, rows + start, :] = repl
        with torch.no_grad():
            out = model(lig_rep[start:end], block,
                        pm_full[None, :].expand(end - start, -1),
                        lm_full[None, :].expand(end - start, -1))
        deltas[start:end] = _logit(out.flatten().cpu().numpy())
    return deltas - logit0


# ---------------------------------------------------------------------------
# Probe entry point
# ---------------------------------------------------------------------------
def run(runs_root: str,
        dataset_path: str,
        feature_cache_path: str,
        out_dir: str,
        split: str = DEFAULT_SPLIT,
        seeds: Optional[Sequence[int]] = None,
        n_pos: int = 500,
        n_neg: int = 500,
        n_robust: int = 200,
        n_ligand_ctrl: int = 200,
        n_null_draws: int = 20,
        chunk: int = 64,
        gpu: int = 0,
        sample_rng: int = 0,
        max_minutes: float = 0.0,
        skip_existing: bool = False,
        smoke: bool = False,
        command: Optional[str] = None) -> Dict[str, object]:
    """Run residue-level occlusion attribution and write schema outputs."""
    if smoke:
        n_pos, n_neg = min(n_pos, 20), min(n_neg, 20)
        n_robust, n_ligand_ctrl = 10, 10

    t_start = time.time()

    def time_left() -> bool:
        return max_minutes > 0 and (time.time() - t_start) / 60.0 > max_minutes

    out_path = ensure_dir(out_dir)
    out_dir = str(out_path)
    shard_dir = os.path.join(out_dir, "profiles")
    os.makedirs(shard_dir, exist_ok=True)

    device = resolve_device(gpu)
    log(f"device = {device}")

    # ---- 1. Labels ----
    import pandas as pd
    df = pd.read_csv(dataset_path)
    labels = df["Responsive"].to_numpy().astype(int)
    or_names = df["OR"].astype(str).to_numpy()
    n_rows = len(labels)
    log(f"数据集 {dataset_path}: {n_rows} 行，阳性 {int(labels.sum())}")

    # ---- 2. runs / fold ownership ----
    runs = discover_runs(runs_root, split, seeds)
    seeds = sorted(runs.keys())
    log(f"seeds = {seeds}")
    fold_maps, folds_per_seed = build_fold_maps(runs)
    coverage = set.intersection(*[set(m.keys()) for m in fold_maps.values()])
    log(f"所有 seed 都有 val 归属的行数 = {len(coverage)} / {n_rows}")

    # ---- 3. Sample selection (fixed RNG, archived) ----
    rng = np.random.default_rng(sample_rng)
    pos_pool = np.array([i for i in range(n_rows) if labels[i] == 1 and i in coverage])
    neg_pool = np.array([i for i in range(n_rows) if labels[i] == 0 and i in coverage])
    n_pos = min(n_pos, len(pos_pool))
    n_neg = min(n_neg, len(neg_pool))
    pick_pos = np.sort(rng.choice(pos_pool, size=n_pos, replace=False))
    pick_neg = np.sort(rng.choice(neg_pool, size=n_neg, replace=False))
    sample_idx = np.concatenate([pick_pos, pick_neg])
    rng.shuffle(sample_idx)
    n_sample = len(sample_idx)
    log(f"抽样: 阳性 {n_pos} + 阴性 {n_neg} = {n_sample}")

    robust_idx = np.sort(rng.choice(n_sample, size=min(n_robust, n_sample), replace=False))
    ligand_ctrl_idx = np.sort(rng.choice(n_sample, size=min(n_ligand_ctrl, n_sample), replace=False))

    sample_rows = []
    for pos_i, row in enumerate(sample_idx):
        sample_rows.append({
            "pos": pos_i,
            "idx": int(row),
            "label": int(labels[row]),
            "OR": or_names[row],
            **{f"fold_seed{s}": int(fold_maps[s][row]) for s in seeds},
        })
    pd.DataFrame(sample_rows).to_csv(os.path.join(out_dir, "sample_index.csv"), index=False)
    log("已写出 sample_index.csv")

    # ---- 4. Feature cache ----
    cache = load_feature_cache(feature_cache_path)
    pf, lf = cache["protein"], cache["ligand"]
    pma, lma = cache["protein_mask"], cache["ligand_mask"]
    pind, lind = cache["protein_indices"], cache["ligand_indices"]
    prot_lens = np.asarray([int(pma[pind[i]].sum()) for i in sample_idx])
    lig_lens = np.asarray([int(lma[lind[i]].sum()) for i in sample_idx])
    log(f"蛋白真实长度 {prot_lens.min()}~{prot_lens.max()} (mean {prot_lens.mean():.1f})，"
        f"配体 {lig_lens.min()}~{lig_lens.max()} (mean {lig_lens.mean():.1f})")

    max_L = int(prot_lens.max())
    max_S = int(lig_lens.max())
    # Main result: mean replacement; robustness: zero replacement; ligand control
    prof_mean = np.full((n_sample, len(seeds), max_L), np.nan, dtype=np.float32)
    prof_zero = np.full((n_sample, max_L), np.nan, dtype=np.float32)
    prof_lig = np.full((n_sample, len(seeds), max_S), np.nan, dtype=np.float32)

    # ---- 5. Per-seed / per-fold computation ----
    for s_i, seed in enumerate(seeds):
        run_dir = runs[seed]
        with open(os.path.join(run_dir, "metrics.json"), "r", encoding="utf-8") as f:
            metrics = json.load(f)
        hparams = dict(metrics.get("model_hparams") or {})
        if not hparams:
            hparams = dict(build_arch_config(metrics.get("config", {})))
            hparams["protein_embed_dim"] = pf.shape[-1]
            hparams["ligand_embed_dim"] = lf.shape[-1]
        log(f"seed {seed}: {run_dir}")
        log(f"  hparams = {hparams}")

        for fid in folds_per_seed[seed]:
            shard_path = os.path.join(shard_dir, f"seed{seed}_fold{fid}.npz")
            rows_here = [k for k, row in enumerate(sample_idx) if fold_maps[seed][int(row)] == fid]
            if not rows_here:
                continue
            if skip_existing and os.path.isfile(shard_path):
                log(f"  fold {fid}: 已存在，跳过计算但仍读回")
            else:
                ckpt = os.path.join(run_dir, f"fold_{fid}.pt")
                model = ProteinLigandInteractionModel(**hparams).to(device)
                state = torch.load(ckpt, map_location=device)
                if isinstance(state, dict) and "model_state_dict" in state:
                    state = state["model_state_dict"]
                model.load_state_dict(state)
                model.eval()

                robust_set = set(int(x) for x in robust_idx)
                ligand_set = set(int(x) for x in ligand_ctrl_idx)
                done_rows: List[int] = []
                deltas_mean: List[np.ndarray] = []
                deltas_zero: List[np.ndarray] = []
                deltas_lig: List[np.ndarray] = []
                t_fold = time.time()
                for cnt, k in enumerate(rows_here, 1):
                    if time_left():
                        log("\n[warn] 触发 --max_minutes，提前退出（已计算的 shard 已落盘）")
                        break
                    row = int(sample_idx[k])
                    prot = torch.as_tensor(pf[pind[row]][None], dtype=torch.float32, device=device)
                    lig = torch.as_tensor(lf[lind[row]][None], dtype=torch.float32, device=device)
                    Lp, Ll = int(prot_lens[k]), int(lig_lens[k])

                    d = occlude_residues(model, prot, lig, Lp, Ll, "mean", chunk)
                    prof_mean[k, s_i, :Lp] = d.astype(np.float32)
                    done_rows.append(int(k))
                    deltas_mean.append(d.astype(np.float32))

                    # Robustness: zero replacement (sampled subset only)
                    if k in robust_set:
                        dz = occlude_residues(model, prot, lig, Lp, Ll, "zero", chunk)
                        prof_zero[k, :Lp] = dz.astype(np.float32)
                        deltas_zero.append((int(k), dz.astype(np.float32)))
                    # Positive control: ligand occlusion (sampled subset only)
                    if k in ligand_set:
                        dl = occlude_ligand(model, prot, lig, Lp, Ll, chunk)
                        prof_lig[k, s_i, :Ll] = dl.astype(np.float32)
                        deltas_lig.append((int(k), dl.astype(np.float32)))

                    if cnt % 50 == 0 or cnt == len(rows_here):
                        progress(cnt, len(rows_here), t_fold, prefix=f"  seed{seed} fold{fid} ")

                np.savez_compressed(
                    shard_path,
                    rows=np.asarray(done_rows, dtype=np.int64),
                    delta_mean=_pad_stack(deltas_mean, max_L),
                    zero_rows=np.asarray([k for k, _ in deltas_zero], dtype=np.int64),
                    delta_zero=_pad_stack([v for _, v in deltas_zero], max_L),
                    lig_rows=np.asarray([k for k, _ in deltas_lig], dtype=np.int64),
                    delta_ligand=_pad_stack([v for _, v in deltas_lig], max_S),
                )
                del model
                torch.cuda.empty_cache()
                log(f"  fold {fid} 完成: {len(rows_here)} 样本, {(time.time()-t_fold)/60:.1f} min")

            # Read back (so skip_existing matches a fresh run)
            d = np.load(shard_path, allow_pickle=True)
            for r_i, k in enumerate(d["rows"]):
                k = int(k)
                Lp = int(prot_lens[k])
                prof_mean[k, s_i, :Lp] = d["delta_mean"][r_i][:Lp]
            if "zero_rows" in d.files:
                for r_i, k in enumerate(d["zero_rows"]):
                    k = int(k)
                    prof_zero[k, :int(prot_lens[k])] = d["delta_zero"][r_i][:int(prot_lens[k])]
            if "lig_rows" in d.files:
                for r_i, k in enumerate(d["lig_rows"]):
                    k = int(k)
                    prof_lig[k, s_i, :int(lig_lens[k])] = d["delta_ligand"][r_i][:int(lig_lens[k])]

        if time_left():
            break

    # ---- 6. Consistency ----
    log("计算一致性…")
    from itertools import combinations

    n_seed_real = len(seeds)
    seed_pairs = list(combinations(range(n_seed_real), 2))
    rng_null = np.random.default_rng(sample_rng + 10_000)

    r_pearson_mean, null_r, null_gini = consistency_block(
        prof_mean, prot_lens, seed_pairs, n_null_draws, rng_null)

    # Per-seed-pair Pearson / Spearman (for the report distribution)
    r_pearson = np.full((n_sample, len(seed_pairs)), np.nan)
    r_spearman = np.full((n_sample, len(seed_pairs)), np.nan)
    for k in range(n_sample):
        Lp = int(prot_lens[k])
        profs = prof_mean[k, :, :Lp]
        if not np.isfinite(profs).all():
            continue
        for p_i, (a, b) in enumerate(seed_pairs):
            r_pearson[k, p_i] = _safe_pearson(profs[a][None, :], profs[b][None, :])[0]
            r_spearman[k, p_i] = _safe_spearman(profs[a], profs[b])

    # Main statistics
    per_sample = []
    for k in range(n_sample):
        Lp = int(prot_lens[k])
        profs = prof_mean[k, :, :Lp]
        if not np.isfinite(profs).all():
            continue
        mean_prof = profs.mean(axis=0)
        abs_mean = np.abs(mean_prof)
        per_sample.append({
            "pos": k,
            "idx": int(sample_idx[k]),
            "OR": or_names[int(sample_idx[k])],
            "label": int(labels[int(sample_idx[k])]),
            "prot_len": Lp,
            "lig_len": int(lig_lens[k]),
            "r_pearson_mean": float(np.nanmean(r_pearson[k])),
            "r_spearman_mean": float(np.nanmean(r_spearman[k])),
            "null_r_mean": float(np.nanmean(null_r[:, k])),
            "null_r_p95": float(np.nanpercentile(null_r[:, k], 95)),
            "delta_median": float(np.median(abs_mean)),
            "delta_iqr": float(np.percentile(abs_mean, 75) - np.percentile(abs_mean, 25)),
            "delta_p95": float(np.percentile(abs_mean, 95)),
            "delta_max": float(abs_mean.max()),
            "gini": _gini(abs_mean),
            "null_gini_mean": float(np.nanmean(null_gini[:, k])),
            "top5_share": _top_share(abs_mean, 0.05),
            "n_single_residue_dominant": int((abs_mean > 0.5 * abs_mean.max()).sum()),
            "delta_std_across_seed": float(np.std(profs, axis=0).mean()),
            "delta_sign_consistency": float(np.mean(np.sign(profs) == np.sign(mean_prof)[None, :])),
        })
    df_sample = pd.DataFrame(per_sample)
    df_sample.to_csv(os.path.join(out_dir, "per_sample_consistency.csv"), index=False)

    # ---- 7. Per-OR summary ----
    n_pos_per_or = pd.Series(labels).groupby(pd.Series(or_names)).sum()
    n_rows_per_or = pd.Series(labels).groupby(pd.Series(or_names)).size()
    or_agg = df_sample.groupby("OR").agg(
        n_sample=("pos", "size"),
        r_pearson_mean=("r_pearson_mean", "mean"),
        r_spearman_mean=("r_spearman_mean", "mean"),
        null_r_mean=("null_r_mean", "mean"),
        gini_mean=("gini", "mean"),
        delta_median=("delta_median", "median"),
    ).reset_index()
    or_agg["n_pos_total"] = or_agg["OR"].map(n_pos_per_or).astype(int)
    or_agg["n_rows_total"] = or_agg["OR"].map(n_rows_per_or).astype(int)
    or_agg = or_agg.sort_values("n_pos_total", ascending=False)
    or_agg.to_csv(os.path.join(out_dir, "per_or_consistency.csv"), index=False)

    # ---- 8. Effect size and criterion ----
    # All stats below are taken from df_sample so they align row-by-row with the CSV.
    r_all = df_sample["r_pearson_mean"].to_numpy()
    r_pos = r_all[df_sample["label"].to_numpy() == 1]
    r_neg = r_all[df_sample["label"].to_numpy() == 0]
    null_all = df_sample["null_r_mean"].to_numpy()
    d_med = df_sample["delta_median"].to_numpy()
    gini_all = df_sample["gini"].to_numpy()
    gini_null = df_sample["null_gini_mean"].to_numpy()

    # Zero-replacement robustness: profile shape agreement within sample/seed
    zero_stats = {}
    cmp_rows = []
    for k in range(n_sample):
        if not np.isfinite(prof_zero[k]).any():
            continue
        Lp = int(prot_lens[k])
        a = np.abs(prof_mean[k, :, :Lp].mean(axis=0))
        b = np.abs(prof_zero[k, :Lp])
        cmp_rows.append({
            "pos": int(k),
            "spearman_zero_vs_mean": _safe_spearman(a, b),
            "pearson_zero_vs_mean": float(_safe_pearson(a[None, :], b[None, :])[0]),
            "median_abs_mean_repl": float(np.median(a)),
            "median_abs_zero_repl": float(np.median(b)),
        })
    if cmp_rows:
        dz = pd.DataFrame(cmp_rows)
        zero_stats = {
            "n": int(len(dz)),
            "spearman_zero_vs_mean_mean": float(dz["spearman_zero_vs_mean"].mean()),
            "spearman_zero_vs_mean_median": float(dz["spearman_zero_vs_mean"].median()),
            "pearson_zero_vs_mean_mean": float(dz["pearson_zero_vs_mean"].mean()),
            "median_abs_mean_repl": float(dz["median_abs_mean_repl"].median()),
            "median_abs_zero_repl": float(dz["median_abs_zero_repl"].median()),
            "frac_samples_spearman_gt_05": float((dz["spearman_zero_vs_mean"] > 0.5).mean()),
        }
        dz.to_csv(os.path.join(out_dir, "robustness_zero_vs_mean.csv"), index=False)

    # Ligand positive control: ligand signal is known (SMILES shuffle AUC 0.80 -> 0.65),
    # so low ligand consistency would mean the method/criterion itself is invalid.
    lig_stats = {}
    lig_mask = np.isfinite(prof_lig).any(axis=(1, 2))
    lig_rows_all = np.where(lig_mask)[0]
    if len(lig_rows_all) and n_seed_real > 1:
        # Ligand profiles have length ~18, so the Pearson null width ~1/sqrt(L)
        # differs from protein (~317); compare against the same null definition.
        lig_r_all, lig_null, _ = consistency_block(
            prof_lig, lig_lens, seed_pairs, n_null_draws, rng_null)
        lig_r = lig_r_all[np.isfinite(lig_r_all)]
        lig_null_flat = lig_null[np.isfinite(lig_null)]
        lig_stats = {
            "n": int(len(lig_r)),
            "r_pearson_mean": float(np.mean(lig_r)) if lig_r.size else float("nan"),
            "r_pearson_median": float(np.median(lig_r)) if lig_r.size else float("nan"),
            "null_r_mean": float(np.nanmean(lig_null)) if lig_null_flat.size else float("nan"),
            "null_r_p95": float(np.nanpercentile(lig_null, 95)) if lig_null_flat.size else float("nan"),
            "frac_above_null_p95": (float(np.mean(lig_r > np.nanpercentile(lig_null, 95)))
                                    if lig_r.size and lig_null_flat.size else float("nan")),
            "median_abs_delta": float(np.median(np.abs(prof_lig[np.isfinite(prof_lig)]))),
            "n_tokens_mean": float(lig_lens[lig_rows_all].mean()),
        }

    eff = {
        "config": {
            "runs_root": runs_root,
            "split": split,
            "seeds": seeds,
            "n_sample": int(n_sample),
            "n_pos": int(n_pos),
            "n_neg": int(n_neg),
            "occlusion_mode": "mean_of_valid_residues",
            "prot_len_mean": float(prot_lens.mean()),
            "pooling": "masked_mean",
        },
        "consistency": {
            "r_pearson_mean": float(np.nanmean(r_all)),
            "r_pearson_median": float(np.nanmedian(r_all)),
            "r_pearson_p10": float(np.nanpercentile(r_all, 10)),
            "r_pearson_p90": float(np.nanpercentile(r_all, 90)),
            "r_pearson_positives": float(np.nanmean(r_pos)) if len(r_pos) else None,
            "r_pearson_negatives": float(np.nanmean(r_neg)) if len(r_neg) else None,
            "r_spearman_mean": float(np.nanmean(df_sample["r_spearman_mean"])),
            "null_r_mean": float(np.nanmean(null_all)),
            "null_r_p95": float(np.nanpercentile(null_all, 95)),
            "frac_above_null_p95": float(np.mean(r_all > np.nanpercentile(null_all, 95))),
            "delta_sign_consistency_mean": float(np.nanmean(df_sample["delta_sign_consistency"])),
        },
        "effect_size": {
            "delta_median": float(np.nanmedian(d_med)),
            "delta_median_p25": float(np.nanpercentile(d_med, 25)),
            "delta_median_p75": float(np.nanpercentile(d_med, 75)),
            "delta_p95_across_residues": float(np.nanmedian(df_sample["delta_p95"])),
            "delta_max_across_residues": float(np.nanmedian(df_sample["delta_max"])),
            "frac_samples_delta_median_lt_005": float(np.mean(d_med < 0.05)),
        },
        "concentration": {
            "gini_mean": float(np.nanmean(gini_all)),
            "gini_null_mean": float(np.nanmean(gini_null)),
            "gini_excess": float(np.nanmean(gini_all) - np.nanmean(gini_null)),
            "top5_share_mean": float(np.nanmean(df_sample["top5_share"])),
            "top5_share_null": 0.05,
        },
        "robustness_zero_replacement": zero_stats,
        "positive_control_ligand": lig_stats,
        "anchors": {
            "attention_cross_r": ATTENTION_CROSS_R,
            "attention_null_p99": ATTENTION_NULL_P99,
            "attention_self_r": ATTENTION_SELF_R,
            "attention_same_checkpoint_split_half": ATTENTION_SAME_CKPT_SPLIT_HALF,
        },
    }

    # Pre-registered verdict
    r_mean = eff["consistency"]["r_pearson_mean"]
    r_null = eff["consistency"]["null_r_mean"]
    med_d = eff["effect_size"]["delta_median"]
    if r_mean > 0.5:
        verdict = "A"
        verdict_text = ("残基级信号**存在**且稳定（跨 seed r > 0.5）。注意力权重未能学到它，"
                        "瓶颈在读出方式 ⇒ 建议更换读出（top-k 池化 / 注意力加权求和）。")
    elif r_mean >= 0.2:
        verdict = "B"
        verdict_text = ("残基级信号**部分存在**（0.2 ≤ r ≤ 0.5）。信号粒度可能粗于单残基 "
                        "⇒ 建议转向区域级分析，并考察高一致残基的分布。")
    elif med_d < 0.05:
        verdict = "C"
        verdict_text = ("无一致的残基级信号，且单残基遮挡效应量很小（中位 |Δlogit| < 0.05）。"
                        "任务不存在单残基主导 ⇒ 全面转向区域级/配体级叙事。")
    else:
        verdict = "D"
        verdict_text = ("遮挡效应量不小（中位 |Δlogit| ≥ 0.05）但跨 seed 不一致 "
                        "⇒ 提示架构瓶颈或标签噪声，需结合辅助分析区分。")
    eff["verdict"] = {"code": verdict, "text": verdict_text,
                      "r_pearson_mean": r_mean, "null_r_mean": r_null,
                      "delta_median": med_d}

    write_json(out_path / "effect_size_summary.json", eff)
    summary = schema.stamp_summary(eff, "occlusion_profile")
    schema.validate_summary("occlusion_profile", summary)
    write_json(out_path / schema.SUMMARY_FILENAME, summary)

    # Pooled profiles
    np.savez_compressed(
        os.path.join(out_dir, "occlusion_profiles.npz"),
        delta_mean=prof_mean, delta_zero=prof_zero, delta_ligand=prof_lig,
        sample_idx=sample_idx.astype(np.int64), labels=labels[sample_idx].astype(np.int64),
        prot_len=prot_lens.astype(np.int32), lig_len=lig_lens.astype(np.int32),
        seeds=np.asarray(seeds, dtype=np.int64),
        or_names=np.asarray(or_names[sample_idx], dtype=object),
        meta_json=np.asarray([json.dumps(eff["config"], ensure_ascii=False)]),
    )
    log("已写出 occlusion_profiles.npz / per_sample_consistency.csv / per_or_consistency.csv")

    # ---- 9. Figures ----
    if not smoke:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            # Consistency vs number of positives for the OR
            fig, ax = plt.subplots(figsize=(6.4, 4.6))
            ax.scatter(or_agg["n_pos_total"], or_agg["r_pearson_mean"],
                       s=np.clip(or_agg["n_sample"] * 6, 12, 160),
                       alpha=0.7, edgecolor="k", linewidth=0.4)
            ax.axhline(ATTENTION_CROSS_R, color="tab:red", ls="--", lw=1.2,
                       label=f"attention cross r = {ATTENTION_CROSS_R:.3f}")
            ax.axhline(0.5, color="tab:green", ls=":", lw=1.2, label="criterion A threshold 0.5")
            ax.axhline(0.2, color="tab:orange", ls=":", lw=1.2, label="criterion B threshold 0.2")
            ax.set_xlabel("Total positives of the OR (data-richness proxy)")
            ax.set_ylabel("Occlusion profile cross-seed Pearson r")
            ax.set_title("Residue-level occlusion consistency vs OR data richness")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, "consistency_by_npos.png"), dpi=160)
            plt.close(fig)

            # Effect-size distribution vs null
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            axes[0].hist(r_all, bins=40, alpha=0.75, label="observed")
            axes[0].hist(null_all, bins=40, alpha=0.55, label="null (circular shift)")
            axes[0].axvline(ATTENTION_CROSS_R, color="tab:red", ls="--",
                            label=f"attention {ATTENTION_CROSS_R:.3f}")
            axes[0].set_xlabel("Per-sample cross-seed Pearson r")
            axes[0].set_ylabel("Number of samples")
            axes[0].legend(fontsize=8)
            axes[0].set_title("Occlusion consistency vs circular-shift null")
            axes[1].hist(d_med, bins=40, alpha=0.8, color="tab:purple")
            axes[1].axvline(0.05, color="k", ls=":", label="0.05")
            axes[1].set_xlabel("Per-sample median |delta logit|")
            axes[1].set_ylabel("Number of samples")
            axes[1].legend(fontsize=8)
            axes[1].set_title("Effect-size distribution")
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, "effect_size_distribution.png"), dpi=160)
            plt.close(fig)
            log("已出图")
        except Exception as exc:  # pragma: no cover
            log(f"[warn] 绘图失败: {exc}")

    schema.write_manifest(
        out_path,
        schema.build_manifest(
            "occlusion_profile",
            probe="occlusion_attribution",
            config={
                "seeds": seeds, "n_pos": int(n_pos), "n_neg": int(n_neg),
                "n_robust": int(n_robust), "n_ligand_ctrl": int(n_ligand_ctrl),
                "n_null_draws": int(n_null_draws), "chunk": int(chunk),
                "gpu": int(gpu), "sample_rng": int(sample_rng),
                "max_minutes": float(max_minutes),
                "skip_existing": bool(skip_existing), "smoke": bool(smoke),
            },
            command=command,
            inputs={
                "runs_root": runs_root, "split": split,
                "feature_cache_path": feature_cache_path,
                "dataset_path": dataset_path,
            },
        ),
    )
    schema.validate_tables("occlusion_profile", out_path)

    log(f"全部完成，用时 {(time.time()-t_start)/60:.1f} min")
    log(f"判据 = {verdict}：{verdict_text}")
    return summary


__all__ = [
    "ATTENTION_CROSS_R",
    "ATTENTION_NULL_P99",
    "ATTENTION_SAME_CKPT_SPLIT_HALF",
    "ATTENTION_SELF_R",
    "DEFAULT_DATASET",
    "DEFAULT_FEATURE_CACHE",
    "DEFAULT_OUT_DIR",
    "DEFAULT_RUNS_ROOT",
    "DEFAULT_SPLIT",
    "MAX_PROTEIN_LEN",
    "build_fold_maps",
    "consistency_block",
    "discover_runs",
    "log",
    "occlude_ligand",
    "occlude_residues",
    "progress",
    "run",
]
