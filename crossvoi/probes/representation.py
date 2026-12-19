# -*- coding: utf-8 -*-
"""Readout-layer representation geometry: effective rank and anisotropy.

Answers "does the ``hidden_dim``-wide readout vector use its nominal capacity,
or is the representation collapsed onto a low-dimensional subspace?" by
hooking the classifier input ``combined = [protein_pooled ; ligand_pooled]``
on each fold's validation rows and computing SVD-based effective rank
(Roy & Vetterli 2007).

Outputs (in ``out_dir``)
------------------------
``effrank_per_model.csv``     one row per (seed, fold, representation)
``SUMMARY.json``              per-representation means and a verdict block
``effrank_distribution.png``  bar chart (skipped for ``smoke`` runs)
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from crossvoi.core import schema
from crossvoi.core.adapter import ModelAdapter
from crossvoi.core.artifacts import command_line, ensure_dir, write_json
from crossvoi.core.data import load_feature_cache
from crossvoi.core.model import (
    build_arch_config,
    discover_runs,
    load_run_config,
    log,
    resolve_device,
    shards_for,
)
from crossvoi.metrics.rank import effective_rank, masked_mean_np, mean_pairwise_cosine


def _log(msg: str) -> None:
    log(f"[{time.strftime('%H:%M:%S')}] {msg}")


def run(
    runs_root: str = "runs_poolfix",
    split: str = "sequence",
    feature_cache_path: str = "data/Origin_data_features.npz",
    out_dir: str = "reports/effective_rank",
    n_rows: int = 2048,
    batch_size: int = 128,
    gpu: int = 0,
    sample_rng: int = 0,
    smoke: bool = False,
    command: Optional[str] = None,
) -> Dict[str, object]:
    """Compute per-fold effective ranks for all CV checkpoints under ``runs_root``."""
    if smoke:
        n_rows = min(n_rows, 256)

    out_dir_path = ensure_dir(out_dir)
    device = resolve_device(gpu=gpu, device_arg=None)
    _log(f"device = {device}")

    cache = load_feature_cache(feature_cache_path)
    shards = shards_for(runs_root, split)
    seeds = sorted({int(shard["seed"]) for shard in shards})
    _log(f"seeds = {seeds}")

    rng = np.random.default_rng(sample_rng)
    rows_out: List[dict] = []

    for shard in shards:
        seed = int(shard["seed"])
        fid = int(shard["fold"])
        run_dir = shard["run_dir"]
        val = np.asarray(shard["val_rows"], dtype=np.int64)
        take = val if len(val) <= n_rows else rng.choice(val, size=n_rows, replace=False)
        take = np.sort(take)

        adapter = ModelAdapter.from_shard(shard, cache, device)
        hidden_dim = adapter.hidden_dim

        combined, prot_mean, lig_mean = [], [], []
        pind_all = cache["protein_indices"]
        lind_all = cache["ligand_indices"]
        with adapter.readout_capture() as holder:
            with torch.no_grad():
                for slice_rows, P, L, pm, lm in adapter.iter_batches(cache, take, batch_size):
                    adapter.forward(P, L, pm, lm)
                    combined.append(holder["combined"].cpu())
                    # Input-side reference: masked mean of raw features.
                    pind = pind_all[slice_rows]
                    lind = lind_all[slice_rows]
                    prot_mean.append(masked_mean_np(cache["protein"][pind],
                                                    cache["protein_mask"][pind]))
                    lig_mean.append(masked_mean_np(cache["ligand"][lind],
                                                   cache["ligand_mask"][lind]))
        del adapter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        C = torch.cat(combined, dim=0)
        Pp, Ll_ = C[:, :hidden_dim], C[:, hidden_dim:]
        Pr = torch.as_tensor(np.concatenate(prot_mean), dtype=torch.float32)
        Lr = torch.as_tensor(np.concatenate(lig_mean), dtype=torch.float32)

        for name, mat, ambient in [
            ("protein_pooled", Pp, hidden_dim),
            ("ligand_pooled", Ll_, hidden_dim),
            ("combined", C, 2 * hidden_dim),
            ("input_protein_masked_mean", Pr, Pr.shape[1]),
            ("input_ligand_masked_mean", Lr, Lr.shape[1]),
        ]:
            er_c = effective_rank(mat, center=True)
            er_r = effective_rank(mat, center=False)
            rows_out.append({
                "seed": seed, "fold": fid, "run_dir": str(run_dir).rstrip("/").split("/")[-1],
                "hidden_dim": hidden_dim, "representation": name,
                "ambient_dim": int(ambient), "n_rows": int(mat.shape[0]),
                "eff_rank_centered": er_c["eff_rank"],
                "eff_rank_raw": er_r["eff_rank"],
                "rank90": er_c["rank90"], "rank95": er_c["rank95"],
                "eff_rank_ratio": er_c["eff_rank"] / ambient,
                "mean_pairwise_cosine": mean_pairwise_cosine(mat),
            })
        _log(f"seed {seed} fold {fid}: protein eff_rank "
             f"{rows_out[-5]['eff_rank_centered']:.1f}/{hidden_dim}, "
             f"ligand {rows_out[-4]['eff_rank_centered']:.1f}/{hidden_dim}, "
             f"combined {rows_out[-3]['eff_rank_centered']:.1f}/{2*hidden_dim}, "
             f"input_protein {rows_out[-2]['eff_rank_centered']:.1f}/{Pr.shape[1]}")

    df = pd.DataFrame(rows_out)
    df.to_csv(out_dir_path / "effrank_per_model.csv", index=False)

    agg = df.groupby("representation").agg(
        ambient_dim=("ambient_dim", "first"),
        eff_rank_centered_mean=("eff_rank_centered", "mean"),
        eff_rank_centered_std=("eff_rank_centered", "std"),
        eff_rank_raw_mean=("eff_rank_raw", "mean"),
        rank90_mean=("rank90", "mean"),
        rank95_mean=("rank95", "mean"),
        eff_rank_ratio_mean=("eff_rank_ratio", "mean"),
        mean_pairwise_cosine=("mean_pairwise_cosine", "mean"),
        n_models=("seed", "size"),
    ).reset_index()

    summary = {
        "config": {
            "runs_root": runs_root, "split": split,
            "n_rows_per_fold": n_rows, "hidden_dim": int(df["hidden_dim"].iloc[0]),
            "eff_rank_upper_bound": f"min(n_rows-1, ambient_dim) = {min(n_rows - 1, int(df['ambient_dim'].max()))}",
            "note": "仅分析已有 hidden_dim=256 模型；容量扫描(hd=64/128)需重训，未执行",
        },
        "per_representation": agg.to_dict(orient="records"),
        "verdict": {},
    }

    def get(rep, col):
        v = agg.loc[agg["representation"] == rep, col]
        return float(v.iloc[0]) if len(v) else float("nan")

    hd = summary["config"]["hidden_dim"]
    pr_eff = get("protein_pooled", "eff_rank_centered_mean")
    li_eff = get("ligand_pooled", "eff_rank_centered_mean")
    in_p = get("input_protein_masked_mean", "eff_rank_centered_mean")
    in_l = get("input_ligand_masked_mean", "eff_rank_centered_mean")
    summary["verdict"] = {
        "protein_pooled_eff_rank": pr_eff, "hidden_dim": hd,
        "protein_pooled_utilisation": pr_eff / hd,
        "ligand_pooled_eff_rank": li_eff,
        "ligand_pooled_utilisation": li_eff / hd,
        "input_protein_eff_rank": in_p, "input_ligand_eff_rank": in_l,
        "interpretation": (
            "有效秩接近 hidden_dim ⇒ 读出向量容量被基本用满，不存在严重维度坍缩；"
            "有效秩远小于 hidden_dim ⇒ 存在显著冗余，容量不是瓶颈。"
        ),
    }
    summary = schema.stamp_summary(summary, "rank_summary")
    schema.validate_summary("rank_summary", summary)
    write_json(out_dir_path / schema.SUMMARY_FILENAME, summary)
    schema.write_manifest(
        out_dir_path,
        schema.build_manifest(
            "rank_summary",
            probe="effective_rank",
            config={
                "split": split, "n_rows_per_fold": n_rows,
                "batch_size": batch_size, "sample_rng": sample_rng,
                "hidden_dim": int(df["hidden_dim"].iloc[0]),
                "smoke": bool(smoke),
            },
            command=command,
            inputs={
                "runs_root": runs_root, "split": split,
                "feature_cache": feature_cache_path,
            },
        ),
    )
    schema.validate_tables("rank_summary", out_dir_path)

    if not smoke:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            reps = agg["representation"].tolist()
            fig, ax = plt.subplots(figsize=(7.6, 4.6))
            ax.barh(reps, agg["eff_rank_centered_mean"], xerr=agg["eff_rank_centered_std"],
                    color="tab:blue", alpha=0.8)
            for i, (r, a) in enumerate(zip(agg["eff_rank_centered_mean"], agg["ambient_dim"])):
                ax.text(r + 3, i, f"{r:.1f}/{a}", va="center", fontsize=8)
            ax.set_xlabel("Effective rank (spectral entropy, Roy & Vetterli 2007)")
            ax.set_title("Effective rank of readout representations (mean +- std over 25 checkpoints)")
            ax.grid(axis="x", alpha=0.3)
            fig.tight_layout()
            fig.savefig(out_dir_path / "effrank_distribution.png", dpi=160)
            plt.close(fig)
            _log("已出图")
        except Exception as exc:  # pragma: no cover
            _log(f"[warn] 绘图失败: {exc}")

    _log("完成")
    print(agg.to_string(index=False))
    return summary


# Backwards-compatible re-exports for scripts that imported the helpers from
# ``tools/effective_rank.py``.
__all__ = ["effective_rank", "mean_pairwise_cosine", "run"]
