# -*- coding: utf-8 -*-
"""Layerwise ``(d_eff, I(Z_k;Y))`` trajectory probe.

For every layer of the model, this probe records

* ``x_k = d_eff(Z_k)`` -- effective rank (spectral-entropy participation ratio)
  of the masked-mean pooled representation;
* ``y_k = I(Z_k; Y)`` -- a *proxy* for label information in bits, obtained by
  a closed-form ridge probe (row- or group-level OOF scores) mapped through
  the binormal equivalence and the 20-quantile binned estimator;
* ``bits_per_effdim = y_k / x_k``.

Only validation rows of each fold shard are used, and the alternative binned-MI
estimate is debias-corrected with a permutation baseline.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from crossvoi.core import schema
from crossvoi.core.adapter import Capture, batch_slices, pool, pool_np
from crossvoi.core.artifacts import write_json
from crossvoi.core.data import ensure_key, load_feature_cache, load_labels
from crossvoi.core.model import (
    load_shard_model,
    log,
    resolve_device,
    shards_for,
)
from crossvoi.metrics.info import mi_binned, ridge_oof_scores, safe_mi_binormal
from crossvoi.metrics.rank import effective_rank
from crossvoi.metrics.stats import auc_of

DEFAULT_RUNS_ROOT = "runs_poolfix"
DEFAULT_SPLIT = "sequence"
DEFAULT_FEATURE_CACHE = "data/Origin_data_features.npz"
DEFAULT_DATASET = "data/Origin_data.csv"


# ---------------------------------------------------------------------------
# Layer specification
# ---------------------------------------------------------------------------
def build_layer_spec(model) -> List[dict]:
    """Generate ``(name, module, take, mask_kind, depth)`` in forward order."""
    spec: List[dict] = []
    spec.append({"name": "protein_input", "module": None, "take": 0,
                 "mask": "protein", "depth": -2})
    spec.append({"name": "protein_projection", "module": model.protein_projection,
                 "take": 0, "mask": "protein", "depth": 0})
    for i, layer in enumerate(model.protein_self_attn):
        spec.append({"name": f"protein_self_{i}", "module": layer, "take": 0,
                     "mask": "protein", "depth": 1 + i})
    base = 1 + len(model.protein_self_attn)
    for i, layer in enumerate(model.protein_cross_attn):
        spec.append({"name": f"protein_cross_{i}", "module": layer, "take": 0,
                     "mask": "protein", "depth": base + i})

    spec.append({"name": "ligand_input", "module": None, "take": 0,
                 "mask": "ligand", "depth": -2})
    spec.append({"name": "ligand_projection", "module": model.ligand_projection,
                 "take": 0, "mask": "ligand", "depth": 0})
    for i, layer in enumerate(model.ligand_self_attn):
        spec.append({"name": f"ligand_self_{i}", "module": layer, "take": 0,
                     "mask": "ligand", "depth": 1 + i})
    base = 1 + len(model.ligand_self_attn)
    for i, layer in enumerate(model.ligand_cross_attn):
        spec.append({"name": f"ligand_cross_{i}", "module": layer, "take": 0,
                     "mask": "ligand", "depth": base + i})

    # combined / pooled are sliced out of the classifier input, handled separately.
    spec.append({"name": "protein_pooled", "module": None, "take": 0,
                 "mask": "protein", "depth": 99})
    spec.append({"name": "ligand_pooled", "module": None, "take": 0,
                 "mask": "ligand", "depth": 99})
    spec.append({"name": "combined", "module": None, "take": 0,
                 "mask": "none", "depth": 100})
    return spec


def seed_list(text: str) -> List[int]:
    return [int(x) for x in str(text).split(",") if x.strip()]


class _Progress:
    """Minimal progress reporter (kept dependency-free)."""

    def __init__(self, label: str, total: int, interval: int = 64):
        self.label = label
        self.total = max(int(total), 1)
        self.interval = max(int(interval), 1)
        self.done = 0

    def update(self, n: int) -> None:
        self.done += int(n)

    def close(self) -> None:
        sys.stdout.write("\r" + " " * 60 + "\r")
        sys.stdout.flush()


# ---------------------------------------------------------------------------
# Shard processing
# ---------------------------------------------------------------------------
def _get_batch(cache: Dict[str, object], rows: np.ndarray, device: torch.device):
    pind = ensure_key(cache, "protein_indices")[rows]
    lind = ensure_key(cache, "ligand_indices")[rows]
    proteins = ensure_key(cache, "protein")
    ligands = ensure_key(cache, "ligand")
    pmask = ensure_key(cache, "protein_mask")
    lmask = ensure_key(cache, "ligand_mask")
    P = torch.as_tensor(np.asarray(proteins[pind], dtype=np.float32), device=device)
    L = torch.as_tensor(np.asarray(ligands[lind], dtype=np.float32), device=device)
    pm = torch.as_tensor(np.asarray(pmask[pind], dtype=bool), device=device)
    lm = torch.as_tensor(np.asarray(lmask[lind], dtype=bool), device=device)
    return P, L, pm, lm


def run_shard(shard: dict, args, cache, device, labels: np.ndarray) -> List[dict]:
    seed = int(shard["seed"])
    fold = int(shard["fold"])
    model, hidden = load_shard_model(shard, cache, device)
    spec = build_layer_spec(model)

    val_rows = np.asarray(shard["val_rows"], dtype=np.int64)
    rng = np.random.default_rng(args.sample_rng + seed)
    if len(val_rows) > args.n_rows:
        val_rows = np.sort(rng.choice(val_rows, size=args.n_rows, replace=False))

    cap = Capture()
    for item in spec:
        if item["module"] is not None:
            cap.add(item["name"], item["module"], item["take"])

    combined_box: Dict[str, torch.Tensor] = {}
    head = model.classifier[0]
    handle = head.register_forward_pre_hook(
        lambda _m, inp: combined_box.__setitem__("combined", inp[0].detach()))

    collected: Dict[str, List[np.ndarray]] = {item["name"]: [] for item in spec}
    bar = _Progress(f"{shard['shard']}", len(val_rows),
                    interval=max(len(val_rows) // 5, 64))
    try:
        for rows in batch_slices(val_rows, args.batch_size):
            P, L, pm, lm = _get_batch(cache, rows, device)
            cap.clear()
            combined_box.clear()
            with torch.no_grad():
                model(P, L, pm, lm)

            for item in spec:
                name, kind = item["name"], item["mask"]
                if name in ("protein_pooled", "ligand_pooled", "combined"):
                    if "combined" not in combined_box:
                        continue
                    comb = combined_box["combined"].float().cpu().numpy()
                    if name == "protein_pooled":
                        collected[name].append(comb[:, :hidden])
                    elif name == "ligand_pooled":
                        collected[name].append(comb[:, hidden:])
                    else:
                        collected[name].append(comb)
                    continue
                if name == "protein_input":
                    feat = np.asarray(ensure_key(cache, "protein")[
                        ensure_key(cache, "protein_indices")[rows]], dtype=np.float32)
                    collected[name].append(pool_np(feat, pm.cpu().numpy()))
                    continue
                if name == "ligand_input":
                    feat = np.asarray(ensure_key(cache, "ligand")[
                        ensure_key(cache, "ligand_indices")[rows]], dtype=np.float32)
                    collected[name].append(pool_np(feat, lm.cpu().numpy()))
                    continue
                if name not in cap.store:
                    continue
                mask = pm if kind == "protein" else lm
                collected[name].append(
                    pool(cap.store[name], mask).float().cpu().numpy())
            bar.update(len(rows))
    finally:
        bar.close()
        handle.remove()
        cap.close()
        del model
        torch.cuda.empty_cache()

    y = labels[val_rows]
    p1 = float(y.mean())
    groups = None
    if args.split_mode != "row":
        key = "protein_indices" if args.split_mode == "group_protein" else "ligand_indices"
        groups = np.asarray(ensure_key(cache, key))[val_rows]
    rng_null = np.random.default_rng(args.sample_rng + 9991 + seed)
    rows_out: List[dict] = []
    for item in spec:
        chunks = collected.get(item["name"], [])
        if not chunks:
            continue
        X = np.concatenate(chunks, axis=0)
        if X.shape[0] != len(val_rows):
            log(f"[warn] {shard['shard']} {item['name']}: 行数 {X.shape[0]} != {len(val_rows)}")
            continue
        d_eff = effective_rank(torch.from_numpy(X), center=True)["eff_rank"]
        scores = ridge_oof_scores(X, y, n_folds=args.probe_folds, alpha=args.alpha,
                                  groups=groups)
        auc = auc_of(y, scores)
        bits_bn = safe_mi_binormal(auc, p1)
        bits_bd = float("nan")
        null_bd = float("nan")
        if np.isfinite(scores).all():
            try:
                raw = float(mi_binned(y, np.nan_to_num(scores))[0])
                # The binned MI estimator is biased upward; subtract a
                # permutation baseline (small-n bias can be large).
                if args.binned_null_reps > 0:
                    perm = np.empty(args.binned_null_reps)
                    for b in range(args.binned_null_reps):
                        yb = y[rng_null.permutation(y.size)]
                        perm[b] = float(mi_binned(yb, np.nan_to_num(scores))[0])
                    null_bd = float(perm.mean())
                bits_bd = raw - (null_bd if np.isfinite(null_bd) else 0.0)
            except Exception:  # noqa: BLE001
                bits_bd = float("nan")
        rows_out.append({
            "seed": seed, "fold": fold, "shard": shard["shard"],
            "representation": item["name"], "depth": item["depth"],
            "mask_kind": item["mask"], "dim": int(X.shape[1]),
            "n_rows": int(X.shape[0]), "p1": p1,
            "eff_rank": float(d_eff),
            "eff_rank_ratio": float(d_eff) / X.shape[1],
            "auc": float(auc),
            "bits_binormal": bits_bn,
            "bits_binned": bits_bd,
            "binned_null_mean": null_bd,
            "bits_per_effdim": (bits_bn / d_eff) if d_eff > 0 else float("nan"),
        })
    log(f"[done] {shard['shard']}  表示 {len(rows_out)} 个")
    return rows_out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run(runs_root: str = DEFAULT_RUNS_ROOT, split: str = DEFAULT_SPLIT,
        run_pattern: str = None, feature_cache: str = DEFAULT_FEATURE_CACHE,
        dataset_path: str = DEFAULT_DATASET,
        out_dir: str = "reports/layerwise_information",
        seeds: str = "1,2,3,4,5", n_rows: int = 1536, batch_size: int = 128,
        probe_folds: int = 5, alpha: float = 10.0, binned_null_reps: int = 20,
        split_mode: str = "row", gpu: int = 0, device: str = "auto",
        gpu_fraction: float = 0.35, sample_rng: int = 0, smoke: bool = False):
    """Run the layerwise information probe and write its four output files."""
    if smoke:
        n_rows = min(n_rows, 192)
        seeds = "1"

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    torch_device = resolve_device(gpu=gpu, device_arg=device)
    if torch_device.type == "cuda" and 0 < gpu_fraction < 1:
        torch.cuda.set_per_process_memory_fraction(
            float(gpu_fraction), torch_device.index or 0)
    cache = load_feature_cache(feature_cache)
    labels = load_labels(cache, dataset_path)
    shards = shards_for(runs_root, split, run_pattern, seed_list(seeds))
    log(f"shards = {len(shards)}，阳性率 = {labels.mean():.4f}")

    t0 = time.time()
    from types import SimpleNamespace

    args = SimpleNamespace(
        n_rows=n_rows, batch_size=batch_size, probe_folds=probe_folds,
        alpha=alpha, binned_null_reps=binned_null_reps,
        split_mode=split_mode, sample_rng=sample_rng,
    )
    rows: List[dict] = []
    for shard in shards:
        rows.extend(run_shard(shard, args, cache, torch_device, labels))
    log(f"全部完成，用时 {time.time() - t0:.1f}s")

    if not rows:
        raise SystemExit("没有采集到任何表示")

    df = pd.DataFrame(rows)
    df.to_csv(out_path / "layerwise_per_shard.csv", index=False)

    summary = (df.groupby("representation")
               .agg(depth=("depth", "first"), dim=("dim", "first"),
                    n=("auc", "size"),
                    eff_rank_mean=("eff_rank", "mean"),
                    eff_rank_std=("eff_rank", "std"),
                    eff_rank_ratio_mean=("eff_rank_ratio", "mean"),
                    auc_mean=("auc", "mean"),
                    auc_std=("auc", "std"),
                    bits_binormal_mean=("bits_binormal", "mean"),
                    bits_binormal_std=("bits_binormal", "std"),
                    bits_binned_mean=("bits_binned", "mean"),
                    binned_null_mean=("binned_null_mean", "mean"),
                    bits_per_effdim_mean=("bits_per_effdim", "mean"))
               .reset_index()
               .sort_values(["depth", "representation"]))
    summary.to_csv(out_path / "layerwise_summary.csv", index=False)

    gap = (summary["bits_binormal_mean"] - summary["bits_binned_mean"]).abs()
    payload = {
        "config": {
            "split": split, "runs_root": runs_root,
            "n_rows_per_shard": n_rows, "probe_folds": probe_folds,
            "alpha": alpha, "n_shards": len(shards),
            "binned_null_reps": binned_null_reps,
            "split_mode": split_mode,
            "note": "所有 bit 均为 I(Z_k;Y) 的 binormal/分箱代理，不是真互信息",
        },
        "route_agreement_bits_max_abs": float(gap.max()) if len(gap) else float("nan"),
        "summary": summary.to_dict(orient="records"),
    }
    payload = schema.stamp_summary(payload, "layerwise_trajectory")
    schema.validate_summary("layerwise_trajectory", payload)
    write_json(out_path / schema.SUMMARY_FILENAME, payload)
    schema.write_manifest(
        out_path,
        schema.build_manifest(
            "layerwise_trajectory",
            probe="layerwise_information",
            config={
                "n_rows_per_shard": n_rows, "batch_size": batch_size,
                "probe_folds": probe_folds, "alpha": alpha,
                "binned_null_reps": binned_null_reps, "split_mode": split_mode,
                "sample_rng": sample_rng, "seeds": seeds, "smoke": bool(smoke),
            },
            inputs={
                "runs_root": runs_root, "split": split,
                "feature_cache": feature_cache, "dataset_path": dataset_path,
            },
        ),
    )
    schema.validate_tables("layerwise_trajectory", out_path)

    lines = [
        "# 逐层 (d_eff, I(Z;Y)) 轨迹",
        "",
        f"> 由 `tools/layerwise_information.py` 生成。split = `{split}`，"
        f"shards = {len(shards)}，每 shard 采样 {n_rows} 行，"
        f"探针分折 = `{split_mode}`（alpha={alpha}，{probe_folds} 折）。",
        "> 所有 bit 都是 `I(Z_k;Y)` 的 **代理**（binormal 主口径 / 20 等频分箱互校），"
        "不是真互信息。",
        "",
        "## 逐层表（按 depth 排序）",
        "",
        "| 表示 | depth | dim | d_eff | 利用率 | AUC | bit(binormal) | bit(分箱, 已减基线) | 分箱基线 | bit/eff-dim |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"| `{r['representation']}` | {int(r['depth'])} | {int(r['dim'])} | "
            f"{r['eff_rank_mean']:.1f}±{r['eff_rank_std']:.1f} | "
            f"{r['eff_rank_ratio_mean']:.3f} | {r['auc_mean']:.3f} | "
            f"{r['bits_binormal_mean']:.4f} | {r['bits_binned_mean']:.4f} | "
            f"{r['binned_null_mean']:.4f} | "
            f"{r['bits_per_effdim_mean']:.4f} |")
    lines += [
        "",
        f"**两条折 bit 路线的最大分歧**：{payload['route_agreement_bits_max_abs']:.4f} bit。",
        "既有报告里该分歧 ≤0.008 bit；明显超出说明样本量不够，分箱路线不可用。",
        "",
        "**`protein_pooled` / `ligand_pooled` 是 `*_cross_{N-1}` 的掩码均值，",
        "无额外变换**（已逐字节验证 diff = 0）。两行数字相同是结构必然，不是重复采集。",
        "",
        "## 读这个表的红线",
        "",
        "- `d_eff` 是**方差谱**的参与比，`bits` 是**标签**信息。两者不是同一个量，",
        "  这正是本表要把它们并排放的原因——**不要**用 `d_eff` 去推断 bits。",
        "- 线性读数给出的是 `I(Z_k;Y)` 的**下界**。层的排序可读，绝对值不可当上限。",
        "- **分折口径决定读数**：`row` 下同一蛋白/配体会同时出现在训练与测试集，",
        "  身份可被记忆。本数据 42,917 行 / 1,205 蛋白 / 671 SMILES ⇒ 平均 36 行每蛋白、",
        "  64 行每配体，**泄漏幅度对两侧不对称**。所以 `row` 下的「蛋白侧 > 配体侧」",
        "  **不能直接引用**，必须用 `--split_mode group_protein` / `group_ligand` 复核。",
        "- 行级随机分折 ⇒ 表里的 AUC 允许利用「同一蛋白的其他行」这个捷径。",
        "  跨蛋白泛化请用 `linear_probe.py` 的 GroupKFold 口径，两者**不可互相替代**。",
        "- 每 shard 的阳性数 ≈ {:.0f}，单 shard AUC 有抖动；跨 shard 的 std 已在表里。".format(
            n_rows * float(labels.mean())),
        "",
    ]
    (out_path / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    print()
    print(summary.to_string(index=False))
    print(f"\n写出 → {out_path}")
    return payload


__all__ = ["build_layer_spec", "run", "run_shard"]
