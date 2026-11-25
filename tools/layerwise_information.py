#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""逐层 (d_eff, I(Z_k;Y)) 轨迹：标签信息在哪一级进来、在哪一级被丢掉？

WHY THIS EXISTS
---------------
这是 ``reports/INTERPRETABILITY_FRAMEWORK.md`` §3.2(d) 那条"类别错误"的修法。

`effective_rank.py` 测的是**无监督**的方差谱参与比 —— 它描述表示的冗余度，
**不是**"可迁移的标签信息有多少"（`complexity_theory/REPORT.md` §0 已明确指出
这个区分）。`linear_probe.py` 测的是"身份可解码性"，也不是标签信息量。
两者之间缺一个量：**每一层携带多少 bit 的标签信息，以及这些 bit 分布在多少个
有效方向上。**

本脚本把两个量放进同一个坐标系：

    横轴 x_k = d_eff(Z_k)            该层表示的有效维数（方差谱参与比）
    纵轴 y_k = I(Z_k; Y)             该层表示里的标签信息（bit，binormal 代理）
    派生量   = y_k / x_k             每有效维承载多少 bit

逐层的 **bit / effective-dim** 是目前这套框架里最接近"通用指标"的东西：
它同时对模型（哪一层高效）和感受蛋白（哪个编码阶段高效）有意义。

METHOD
------
一次前向，在每一层挂 hook 取表示，按掩码均值池化到 (n, d)；然后

1. ``d_eff``：直接调 ``effective_rank.effective_rank``（谱熵参与比，已核对）；
2. ``I(Z_k;Y)``：闭式 ridge 做 5 折**行级**交叉验证得 OOF 打分，
   再套 ``info_theory_probe`` 的两条路线把 AUROC 折成 bit：
   ``mi_binormal``（等方差高斯假设，主口径）与 ``mi_binned``（20 等频分箱）。

两条路线在既有报告里的一致度是 ≤0.008 bit，此处作为实现健全性检查保留。

被探针的表示（按深度排序，缺失层自动跳过）
------------------------------------------
    protein_input → protein_projection → protein_self_0..N →
        protein_cross_0..N → protein_pooled
    ligand_input  → ligand_projection  → ligand_self_0..N  →
        ligand_cross_0..N  → ligand_pooled
    combined（= cat(protein_pooled, ligand_pooled)，即分类头实际输入）

口径与红线
----------
* 只用 fold 的 **val** 行（不用训练样本）。
* 分折是**行级随机**：这里问"表示里有没有标签信息"，不是"能不能泛化到新蛋白"。
  后者是 ``linear_probe.py`` 的 GroupKFold 口径，两者不可混用。
* 所有 bit 都是 ``I(Z_k;Y)`` 的**代理**（binormal / 分箱），不是真互信息。
  绝对数值依赖等方差高斯假设；**排序与假设无关**。
* 线性读数只能给出 ``I(Z_k;Y)`` 的**下界**（探针不比真后验强）。
* 若某层单类（阳性数为 0），该层 AUC 记 NaN 并跳过。

USAGE
-----
    python tools/layerwise_information.py --smoke
    python tools/layerwise_information.py --seeds 1 --n_rows 512 --out_dir tmp/lw
    python tools/layerwise_information.py --out_dir reports/layerwise_information

OUTPUTS
-------
``<out_dir>/layerwise_per_shard.csv``   每 (shard, representation) 一行
``<out_dir>/layerwise_summary.csv``     按 representation 跨 shard 聚合
``<out_dir>/SUMMARY.json``
``<out_dir>/REPORT.md``
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _instr_common as C  # noqa: E402
from attention_extraction import log  # noqa: E402
from extract_multi_attention import ProgressBar  # noqa: E402


# ---------------------------------------------------------------------------
# 层规格
# ---------------------------------------------------------------------------
def build_layer_spec(model) -> List[dict]:
    """按 models.py 的 forward 顺序生成 (name, module, take, mask_kind, depth)。"""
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

    # combined / pooled 从分类头输入切出来，单独处理
    spec.append({"name": "protein_pooled", "module": None, "take": 0,
                 "mask": "protein", "depth": 99})
    spec.append({"name": "ligand_pooled", "module": None, "take": 0,
                 "mask": "ligand", "depth": 99})
    spec.append({"name": "combined", "module": None, "take": 0,
                 "mask": "none", "depth": 100})
    return spec


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="逐层 (d_eff, I(Z;Y)) 轨迹",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--runs_root", default=C.DEFAULT_RUNS_ROOT)
    p.add_argument("--split", default=C.DEFAULT_SPLIT)
    p.add_argument("--run_pattern", default=None)
    p.add_argument("--feature_cache", default=C.DEFAULT_FEATURE_CACHE)
    p.add_argument("--dataset_path", default=C.DEFAULT_DATASET)
    p.add_argument("--out_dir", default="reports/layerwise_information")
    p.add_argument("--seeds", default="1,2,3,4,5")
    p.add_argument("--n_rows", type=int, default=1536, help="每个 shard 采样的 val 行数")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--probe_folds", type=int, default=5)
    p.add_argument("--alpha", type=float, default=10.0, help="ridge 正则强度")
    p.add_argument("--binned_null_reps", type=int, default=20,
                   help="分箱 MI 的置换基线次数（0 = 不减基线）")
    p.add_argument("--split_mode", default="row",
                   choices=("row", "group_protein", "group_ligand"),
                   help="探针分折方式。row = 行级随机（默认）；group_* = 按某侧实体"
                        "分组，同组只在一侧（跨模态比较必须用这个复核）")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--gpu_fraction", type=float, default=0.35)
    p.add_argument("--sample_rng", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    return p


def run_shard(shard: dict, args, cache, device, labels: np.ndarray) -> List[dict]:
    seed = int(shard["seed"])
    fold = int(shard["fold"])
    model, hidden = C.load_shard_model(shard, cache, device)
    spec = build_layer_spec(model)

    val_rows = np.asarray(shard["val_rows"], dtype=np.int64)
    rng = np.random.default_rng(args.sample_rng + seed)
    if len(val_rows) > args.n_rows:
        val_rows = np.sort(rng.choice(val_rows, size=args.n_rows, replace=False))

    cap = C.Capture()
    for item in spec:
        if item["module"] is not None:
            cap.add(item["name"], item["module"], item["take"])

    combined_box: Dict[str, torch.Tensor] = {}
    head = model.classifier[0]
    handle = head.register_forward_pre_hook(
        lambda _m, inp: combined_box.__setitem__("combined", inp[0].detach()))

    collected: Dict[str, List[np.ndarray]] = {item["name"]: [] for item in spec}
    bar = ProgressBar(f"{shard['shard']}", len(val_rows),
                      interval=max(len(val_rows) // 5, 64))
    try:
        for rows in C.batch_slices(val_rows, args.batch_size):
            P, L, pm, lm = C.get_batch(cache, rows, device)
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
                    feat = np.asarray(C.ensure_key(cache, "protein")[
                        C.ensure_key(cache, "protein_indices")[rows]], dtype=np.float32)
                    collected[name].append(C.pool_np(feat, pm.cpu().numpy()))
                    continue
                if name == "ligand_input":
                    feat = np.asarray(C.ensure_key(cache, "ligand")[
                        C.ensure_key(cache, "ligand_indices")[rows]], dtype=np.float32)
                    collected[name].append(C.pool_np(feat, lm.cpu().numpy()))
                    continue
                if name not in cap.store:
                    continue
                mask = pm if kind == "protein" else lm
                collected[name].append(
                    C.pool(cap.store[name], mask).float().cpu().numpy())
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
        groups = np.asarray(C.ensure_key(cache, key))[val_rows]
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
        d_eff = C.effective_rank(torch.from_numpy(X), center=True)["eff_rank"]
        scores = C.ridge_oof_scores(X, y, n_folds=args.probe_folds, alpha=args.alpha,
                                    groups=groups)
        auc = C.auc_of(y, scores)
        bits_bn = C.safe_mi_binormal(auc, p1)
        bits_bd = float("nan")
        null_bd = float("nan")
        if np.isfinite(scores).all():
            try:
                raw = float(C.mi_binned(y, np.nan_to_num(scores))[0])
                # 分箱 MI 是**有偏**估计（正偏，约 (K-1)^2/(2n ln2)），
                # 用小样本置换基线减掉。n 小的时候这项很大，不减就没法和 binormal 比。
                if args.binned_null_reps > 0:
                    perm = np.empty(args.binned_null_reps)
                    for b in range(args.binned_null_reps):
                        yb = y[rng_null.permutation(y.size)]
                        perm[b] = float(C.mi_binned(yb, np.nan_to_num(scores))[0])
                    null_bd = float(perm.mean())
                bits_bd = raw - (null_bd if np.isfinite(null_bd) else 0.0)
            except Exception:                      # noqa: BLE001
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


def main() -> None:
    args = build_parser().parse_args()
    if args.smoke:
        args.n_rows = min(args.n_rows, 192)
        args.seeds = "1"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = C.resolve_device(args.gpu, args.device, args.gpu_fraction)
    cache = C.get_feature_cache(args.feature_cache)
    labels = C.load_labels(cache, args.dataset_path)
    shards = C.shards_for(args.runs_root, args.split, args.run_pattern,
                          C.seed_list(args.seeds))
    log(f"shards = {len(shards)}，阳性率 = {labels.mean():.4f}")

    t0 = time.time()
    rows: List[dict] = []
    for shard in shards:
        rows.extend(run_shard(shard, args, cache, device, labels))
    log(f"全部完成，用时 {time.time() - t0:.1f}s")

    if not rows:
        raise SystemExit("没有采集到任何表示")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "layerwise_per_shard.csv", index=False)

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
    summary.to_csv(out_dir / "layerwise_summary.csv", index=False)

    gap = (summary["bits_binormal_mean"] - summary["bits_binned_mean"]).abs()
    payload = {
        "config": {
            "split": args.split, "runs_root": args.runs_root,
            "n_rows_per_shard": args.n_rows, "probe_folds": args.probe_folds,
            "alpha": args.alpha, "n_shards": len(shards),
            "binned_null_reps": args.binned_null_reps,
            "split_mode": args.split_mode,
            "note": "所有 bit 均为 I(Z_k;Y) 的 binormal/分箱代理，不是真互信息",
        },
        "route_agreement_bits_max_abs": float(gap.max()) if len(gap) else float("nan"),
        "summary": summary.to_dict(orient="records"),
    }
    C.write_json(out_dir / "SUMMARY.json", payload)

    lines = [
        "# 逐层 (d_eff, I(Z;Y)) 轨迹",
        "",
        f"> 由 `tools/layerwise_information.py` 生成。split = `{args.split}`，"
        f"shards = {len(shards)}，每 shard 采样 {args.n_rows} 行，"
        f"探针分折 = `{args.split_mode}`（alpha={args.alpha}，{args.probe_folds} 折）。",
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
            args.n_rows * float(labels.mean())),
        "",
    ]
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    print()
    print(summary.to_string(index=False))
    print(f"\n写出 → {out_dir}")


if __name__ == "__main__":
    main()
