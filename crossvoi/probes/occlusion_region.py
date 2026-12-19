# -*- coding: utf-8 -*-
"""Region-level consistency of occlusion profiles (read-only kernel).

Migrated from ``tools/occlusion_region_profile.py`` (P3). Reads the
``occlusion_profiles.npz`` written by ``crossvoi.probes.occlusion`` and
computes windowed cross-seed consistency with a circular-shift null, plus
top-5% Jaccard overlap.

Only numpy/pandas-free numerical code is used; all inner products are written
element-wise to avoid the pathological BLAS dot speed on some hosts.

Usage (via the CLI shell)::

    python tools/occlusion_region_profile.py \
        --profiles reports/occlusion_attribution/occlusion_profiles.npz \
        --out_dir  reports/occlusion_attribution/region_level
"""

from __future__ import annotations

import json
import os
from itertools import combinations
from typing import Optional

import numpy as np

from crossvoi.core import schema
from crossvoi.core.artifacts import ensure_dir, write_json

WINDOWS = (1, 5, 10, 20, 50)
TOP_FRAC = 0.05
N_NULL_DRAWS = 20

DEFAULT_PROFILES = "reports/occlusion_attribution/occlusion_profiles.npz"
DEFAULT_OUT_DIR = "reports/occlusion_attribution/region_level"


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Numerical helpers (all avoid BLAS)
# ---------------------------------------------------------------------------
def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson r for two 1-D vectors, element-wise product + sum."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2:
        return float("nan")
    am = a - a.mean()
    bm = b - b.mean()
    den = np.sqrt((am * am).sum() * (bm * bm).sum())
    if den <= 1e-12:
        return float("nan")
    return float((am * bm).sum() / den)


def window_mean(x: np.ndarray, w: int) -> np.ndarray:
    """Split a length-L profile into non-overlapping windows of size w and average.

    A trailing partial window is dropped; ``w == 1`` returns ``x`` unchanged so
    results are comparable with residue-level metrics.
    """
    if w <= 1:
        return x
    L = x.size
    n = L // w
    if n == 0:
        return x
    seg = x[: n * w].reshape(n, w)
    return seg.mean(axis=1)


def circular_shift(x: np.ndarray, k: int) -> np.ndarray:
    """Circular shift used for the null (preserves marginals/autocorrelation)."""
    return np.roll(x, k)


def top_frac_mask(x: np.ndarray, frac: float = TOP_FRAC) -> np.ndarray:
    """Boolean mask of the ``frac`` fraction of residues with largest |x|."""
    n = max(1, int(round(x.size * frac)))
    order = np.argsort(-np.abs(x))
    m = np.zeros(x.size, dtype=bool)
    m[order[:n]] = True
    return m


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else float("nan")


# ---------------------------------------------------------------------------
# Probe entry point
# ---------------------------------------------------------------------------
def run(profiles: str = DEFAULT_PROFILES,
        out_dir: str = DEFAULT_OUT_DIR,
        n_null_draws: int = N_NULL_DRAWS,
        seed: int = 0,
        command: Optional[str] = None) -> dict:
    """Compute region-level consistency from an occlusion profiles archive."""
    out_path = ensure_dir(out_dir)
    out_dir = str(out_path)

    z = np.load(profiles, allow_pickle=True)
    delta = z["delta_mean"]              # (n_sample, n_seed, max_len)
    prot_len = z["prot_len"].astype(int)
    seeds = [int(s) for s in z["seeds"]]
    n_sample, n_seed = delta.shape[0], delta.shape[1]
    pairs = list(combinations(range(n_seed), 2))
    log(f"[region] {n_sample} 样本 x {n_seed} seed，{len(pairs)} 个 seed 对，窗口 {WINDOWS}")

    rng = np.random.default_rng(seed)

    # One result per window scale
    res_r = {w: np.full((n_sample, len(pairs)), np.nan) for w in WINDOWS}
    res_null = {w: np.full((n_null_draws, n_sample), np.nan) for w in WINDOWS}
    res_jac = np.full((n_sample, len(pairs)), np.nan)

    for k in range(n_sample):
        L = int(prot_len[k])
        prof = delta[k, :, :L]
        if not np.isfinite(prof).all():
            continue

        # Observed: cross-seed r per window scale and top-5% Jaccard
        for w in WINDOWS:
            wp = [window_mean(prof[s], w) for s in range(n_seed)]
            for p_i, (a, b) in enumerate(pairs):
                res_r[w][k, p_i] = safe_pearson(wp[a], wp[b])

        masks = [top_frac_mask(prof[s]) for s in range(n_seed)]
        for p_i, (a, b) in enumerate(pairs):
            res_jac[k, p_i] = jaccard(masks[a], masks[b])

        # Null: independently circular-shift each seed's profile, recompute at
        # every window scale (same shifts shared across scales within a draw)
        for rep in range(n_null_draws):
            shifted = [circular_shift(prof[s], int(rng.integers(1, L))) for s in range(n_seed)]
            for w in WINDOWS:
                wp = [window_mean(shifted[s], w) for s in range(n_seed)]
                res_null[w][rep, k] = float(
                    np.nanmean([safe_pearson(wp[a], wp[b]) for a, b in pairs])
                )

    # Aggregate
    summary = {
        "config": {
            "profiles": profiles,
            "n_sample": int(n_sample),
            "n_seed": int(n_seed),
            "windows": list(WINDOWS),
            "top_frac": TOP_FRAC,
            "n_null_draws": n_null_draws,
            "null_model": "circular_shift",
        },
        "by_window": [],
    }

    jac_all = res_jac.ravel()
    jac_all = jac_all[np.isfinite(jac_all)]

    # Observed and null must use the same statistic: average the seed pairs to
    # one value per sample. Comparing per-pair r against the pair-averaged null
    # p95 is wrong (the latter has much lower variance).
    obs_mean = {w: np.nanmean(res_r[w], axis=1) for w in WINDOWS}          # (n_sample,)

    # Null quantiles must be flattened over (draw, sample) to match the
    # per-sample observed statistic. The old implementation first averaged the
    # draws per sample, narrowing the null ~sqrt(n_draws)≈4.5x and inflating SNR.
    null_flat = {w: np.asarray(res_null[w]).ravel() for w in WINDOWS}
    null_flat = {w: v[np.isfinite(v)] for w, v in null_flat.items()}

    print()
    header = (f"{'window':>7} {'r_mean':>8} {'r_median':>9} {'r_p10':>8} {'r_p90':>8} "
              f"{'null_mean':>10} {'null_p95':>9} {'SNR':>7} {'超自身p95':>11}")
    print(header)
    print("-" * len(header))
    for w in WINDOWS:
        om = obs_mean[w]
        om = om[np.isfinite(om)]
        nm = null_flat[w]
        null_p95 = float(np.percentile(nm, 95)) if nm.size else float("nan")
        # Per-sample own null p95: take p95 over draws for that sample
        own = np.nanpercentile(res_null[w], 95, axis=0)
        frac_own = float(np.nanmean(obs_mean[w] > own))
        row = {
            "window": int(w),
            "r_mean": float(np.mean(om)),
            "r_median": float(np.median(om)),
            "r_p10": float(np.percentile(om, 10)),
            "r_p90": float(np.percentile(om, 90)),
            "frac_samples_r_gt_0.5": float(np.mean(om > 0.5)),
            "n_sample": int(om.size),
            "null_r_mean": float(np.mean(nm)),
            "null_r_p95": null_p95,
            "snr_over_null_p95": float(np.mean(om) / null_p95) if null_p95 > 0 else float("inf"),
            "frac_samples_above_own_null_p95": frac_own,
        }
        print(f"{w:>7} {row['r_mean']:>8.3f} {row['r_median']:>9.3f} {row['r_p10']:>8.3f} "
              f"{row['r_p90']:>8.3f} {row['null_r_mean']:>10.3f} {null_p95:>9.3f} "
              f"{row['snr_over_null_p95']:>7.2f} {frac_own:>11.1%}")
        summary["by_window"].append(row)

    summary["top5pct_overlap"] = {
        "jaccard_mean": float(np.mean(jac_all)),
        "jaccard_median": float(np.median(jac_all)),
        "note": "top-5% 残基集合的跨 seed Jaccard；随机期望约 0.05/(2-0.05)=0.0256",
    }
    null_w = WINDOWS[-1]  # noqa: F841 - kept for parity with the legacy script
    # Per-sample detail for later stratification
    detail = {
        "sample_idx": z["sample_idx"],
        "labels": z["labels"],
        "prot_len": prot_len,
        "jaccard_top5pct": np.nanmean(res_jac, axis=1),
    }
    for w in WINDOWS:
        detail[f"r_window{w}"] = obs_mean[w]
    np.savez_compressed(os.path.join(out_dir, "region_consistency.npz"), **detail)

    # ---- Compare with existing attention-report numbers (same split=sequence) ----
    # ``window50_r`` from the ``extracted_attention_poolfix`` era used ceil
    # blocks (keeps a partial trailing block), dominated by a C-terminal hotspot
    # at w=50 -> deprecated convention. If attention_scales/summary.json exists,
    # prefer its floor + circular-shift corrected values; otherwise fall back to
    # the old numbers with an explicit source label.
    reference = {
        "source": "legacy_ceil_blocks",
        "protein_self_residue_r": 0.2608,
        "protein_self_window50_r": 0.5010,
        "ligand_cross_residue_r_sequence_split": 0.0767,
        "ligand_cross_window10_r": 0.1481,
        "ligand_cross_window50_r": 0.2006,
    }
    scaled = os.path.join("reports", "attention_scales", "summary.json")
    if os.path.isfile(scaled):
        try:
            with open(scaled, encoding="utf-8") as fh:
                att = json.load(fh)["kinds"]
            reference = {
                "source": "attention_scales/floor+circular_shift",
                "protein_self_residue_r": att["protein_self"]["floor"]["1"]["obs_mean"],
                "protein_self_window50_r": att["protein_self"]["floor"]["50"]["obs_mean"],
                "ligand_cross_residue_r": att["ligand_cross_positive"]["floor"]["1"]["obs_mean"],
                "ligand_cross_window10_r": att["ligand_cross_positive"]["floor"]["10"]["obs_mean"],
                "ligand_cross_window50_r": att["ligand_cross_positive"]["floor"]["50"]["obs_mean"],
            }
        except (KeyError, ValueError, TypeError) as exc:  # pragma: no cover
            log(f"[warn] 读取 {scaled} 失败，回退旧参考值: {exc}")
    summary["attention_reference"] = reference
    write_json(out_path / "region_summary.json", summary)

    print()
    for w in WINDOWS:
        row = next(r for r in summary["by_window"] if r["window"] == w)
        print("window %2d: r=%.3f  null_p95=%.3f  SNR=%.2fx  逐样本超自身 p95 = %.1f%%"
              % (w, row["r_mean"], row["null_r_p95"], row["snr_over_null_p95"],
                 row["frac_samples_above_own_null_p95"] * 100))
    print("top-5%% 残基集合跨 seed Jaccard: mean %.3f (随机期望 ≈ 0.026)"
          % summary["top5pct_overlap"]["jaccard_mean"])
    print("注意力参考 [%s]: 自注意力 残基 %.3f -> 窗50 %.3f"
          % (reference["source"], reference["protein_self_residue_r"],
             reference["protein_self_window50_r"]))

    # ---- Figure: occlusion vs attention on the same x axis (English labels) ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rows = summary["by_window"]
        ws = [r["window"] for r in rows]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

        ax = axes[0]
        ax.plot(ws, [r["r_mean"] for r in rows], "o-", color="#1f77b4",
                label="occlusion (cross-seed r)")
        ax.fill_between(ws, 0, [r["null_r_p95"] for r in rows], color="#1f77b4",
                        alpha=0.20, label="occlusion null p95")
        ax.plot([1, 50], [reference["protein_self_residue_r"],
                          reference["protein_self_window50_r"]],
                "s--", color="#d62728",
                label="protein self-attention (residue -> 50-window)")
        ax.set_xscale("log")
        ax.set_xlabel("window size (residues)")
        ax.set_ylabel("cross-seed Pearson r")
        ax.set_title("Same quantity, two probes")
        ax.legend(fontsize=7.5, loc="upper left")
        ax.grid(alpha=0.25)

        ax = axes[1]
        ax.plot(ws, [r["snr_over_null_p95"] for r in rows], "o-", color="#2ca02c")
        ax.axhline(1.0, ls=":", color="k", lw=1, label="SNR = 1")
        ax.set_xscale("log")
        ax.set_xlabel("window size (residues)")
        ax.set_ylabel("r / null p95")
        ax.set_title("Occlusion SNR decays with coarsening")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "region_consistency.png"), dpi=160)
        plt.close(fig)
        print("已出图:", os.path.join(out_dir, "region_consistency.png"))
    except Exception as exc:  # plotting failure must not affect numeric outputs
        print(f"[warn] 绘图跳过: {exc}")

    schema.write_manifest(
        out_path,
        schema.build_manifest(
            "occlusion_region",
            probe="occlusion_region_profile",
            config={
                "windows": list(WINDOWS), "top_frac": TOP_FRAC,
                "n_null_draws": int(n_null_draws), "seed": int(seed),
            },
            command=command,
            inputs={"profiles": profiles},
        ),
    )

    print("输出:", out_dir)
    return summary


__all__ = [
    "DEFAULT_OUT_DIR",
    "DEFAULT_PROFILES",
    "N_NULL_DRAWS",
    "TOP_FRAC",
    "WINDOWS",
    "circular_shift",
    "jaccard",
    "log",
    "run",
    "safe_pearson",
    "top_frac_mask",
    "window_mean",
]
