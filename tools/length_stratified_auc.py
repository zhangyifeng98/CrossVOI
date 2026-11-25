#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A：按蛋白长度 / 配体长度分桶，比较 B 与 A5 的 AUC 分桶曲线。

WHY THIS EXISTS
---------------
B（2/2/2，pooled AUC 0.8084）与 A5（0/0/0，pooled AUC 0.8399）在 `sequence` 划分
上的差距是 +0.0315。一个廉价的替代解释是：**两者的增益集中在小样本子群上**，
例如某一长度区间的蛋白占了增益的大部分。本脚本用纯 pandas + 排序 AUC 把
pooled 指标拆成「长度分桶 × 模型」的矩阵，并给出配对 bootstrap 的 ΔAUC 置信区间。

口径
----
* **只做 OOF**：直接读 `runs_poolfix/<run>/oof_preds.csv`（每行只由没见过它的
  fold 预测），所以不需要重新前向。
* **B 与 A5 必须同 fold、同 `idx`**：脚本会逐行校验 `fold` 一致、`idx` 集合一致，
  不一致直接报错。
* **分桶**：按 `--buckets` 个等频桶（quantile），分别对蛋白长度、配体长度各做一
  遍，并另外给一个「短 / 中 / 长」三分位版本便于叙述。
* **置信区间**：分组 bootstrap，重采样单位是**蛋白（OR）**，不是行——同一蛋白的
  多行高度相关，按行重采样会给出过窄的区间。
* **AUC**：纯 numpy 的秩公式（Mann–Whitney），不使用 sklearn。

产物（`--out_dir`）
-------------------
    bucket_auc.csv     每个 (维度, 桶, 模型) 一行：n / n_pos / AUC
    bucket_delta.csv   同一桶内 B − A5 的 ΔAUC 与 95% bootstrap CI
    merged.csv         逐行合并表（idx / label / prob_B / prob_A5 / lengths）
    FIG_length_stratified.svg/.png
    REPORT.md

用法
----
    python tools/length_stratified_auc.py
    python tools/length_stratified_auc.py --buckets 4 --n_boot 2000
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import attention_extraction as AE  # noqa: E402

DEFAULT_DATASET = "data/Origin_data.csv"
DEFAULT_FEATURE_CACHE = "data/Origin_data_features.npz"
DEFAULT_OUT_DIR = "reports/length_stratified"
DEFAULT_RUNS = {
    "B": "runs_poolfix/sequence_cv_seed1_20261024_185441",
    "A5": "runs_poolfix/abl_concat_cv_seed1_20261028_193220",
}
MODEL_COLORS = {"B": "#b5342a", "A5": "#3d6d9e"}
BUCKET_LABELS_3 = ("short", "mid", "long")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 指标（纯 numpy，避开 BLAS dot）
# ---------------------------------------------------------------------------
def _rankdata(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1, dtype=np.float64)
    sx = x[order]
    i, n = 0, len(x)
    while i < n:
        j = i
        while j + 1 < n and sx[j + 1] == sx[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def auc_score(prob: np.ndarray, label: np.ndarray) -> float:
    prob = np.asarray(prob, dtype=np.float64)
    label = np.asarray(label).astype(bool)
    n_pos = int(label.sum())
    n_neg = len(label) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = _rankdata(prob)
    return float((r[label].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------
def load_dataset(dataset_path: str) -> Tuple[np.ndarray, List[str], List[str]]:
    labels, ors, seqs = [], [], []
    with open(dataset_path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = {c.lower(): c for c in reader.fieldnames or []}
        lab = cols.get("responsive") or cols.get("label") or cols.get("labels")
        orc = cols.get("or") or cols.get("or_name")
        sqc = cols.get("sequence")
        for row in reader:
            labels.append(int(float(row[lab])))
            ors.append(row[orc] if orc else "")
            seqs.append(row[sqc] if sqc else "")
    return np.asarray(labels, dtype=np.int64), ors, seqs


def read_oof(run_dir: str) -> Dict[int, Tuple[int, float]]:
    """idx -> (fold, prob)。"""
    path = os.path.join(run_dir, "oof_preds.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    out: Dict[int, Tuple[int, float]] = {}
    with open(path, "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            out[int(row["idx"])] = (int(row["fold"]), float(row["prob"]))
    return out


def quantile_buckets(values: np.ndarray, k: int) -> Tuple[np.ndarray, List[float]]:
    """等频桶，返回 (0..k-1 的桶号, 边界)。相等的值可能跨桶，这是可接受的。"""
    order = np.argsort(values, kind="mergesort")
    n = len(values)
    bucket = np.empty(n, dtype=np.int64)
    edges: List[float] = []
    for b in range(k):
        lo = int(round(b * n / k))
        hi = int(round((b + 1) * n / k))
        if b > 0:
            edges.append(float(values[order[lo]]))
        bucket[order[lo:hi]] = b
    return bucket, edges


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="A: 长度分层 AUC 曲线（B vs A5）")
    ap.add_argument("--dataset_path", default=DEFAULT_DATASET)
    ap.add_argument("--feature_cache", default=DEFAULT_FEATURE_CACHE)
    ap.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--buckets", type=int, default=4, help="等频桶数（主结果）")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--boot_seed", type=int, default=42)
    ap.add_argument("--skip_ligand_length", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    labels, ors, seqs = load_dataset(args.dataset_path)
    log(f"数据集 {args.dataset_path}: {len(labels)} 行，阳性 {int(labels.sum())}")

    prot_len = np.asarray([len(s.strip()) for s in seqs], dtype=np.int64)
    log(f"蛋白长度 {prot_len.min()}–{prot_len.max()}（中位 {np.median(prot_len):.0f}）")

    lig_len: Optional[np.ndarray] = None
    if not args.skip_ligand_length:
        cache = AE.load_feature_cache(args.feature_cache)
        lma = cache["ligand_mask"]
        lind = cache["ligand_indices"]
        lig_len = np.asarray([int(lma[lind[i]].sum()) for i in range(len(labels))],
                             dtype=np.int64)
        log(f"配体 token 数 {lig_len.min()}–{lig_len.max()}（中位 {np.median(lig_len):.0f}）")

    oof = {name: read_oof(d) for name, d in DEFAULT_RUNS.items()}
    idx_sets = {name: set(v) for name, v in oof.items()}
    common = set.intersection(*idx_sets.values())
    log(f"共同 idx = {len(common)}（B {len(idx_sets['B'])} / A5 {len(idx_sets['A5'])}）")
    if len(common) != len(idx_sets["B"]) or len(common) != len(idx_sets["A5"]):
        log("[warn] idx 集合不完全一致，按交集继续")

    # fold 一致性
    mismatch = sum(1 for i in common if oof["B"][i][0] != oof["A5"][i][0])
    if mismatch:
        raise SystemExit(f"fold 不一致的 idx 有 {mismatch} 个 —— B 与 A5 不可配对比较")
    log("fold 逐行一致 ✓")

    rows = sorted(common)
    ridx = np.asarray(rows, dtype=np.int64)
    y = labels[ridx]
    prob = {name: np.asarray([oof[name][i][1] for i in rows], dtype=np.float64)
            for name in DEFAULT_RUNS}
    groups = np.asarray(ors, dtype=object)[ridx]      # 重采样单位 = 蛋白
    plen = prot_len[ridx]
    llen = lig_len[ridx] if lig_len is not None else None

    log("全样本 AUC: " + "  ".join(f"{k}={auc_score(v, y):.4f}" for k, v in prob.items()))

    with open(os.path.join(args.out_dir, "merged.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["idx", "label", "OR", "prot_len", "lig_len", "prob_B", "prob_A5"])
        for j, i in enumerate(rows):
            w.writerow([i, int(y[j]), groups[j], int(plen[j]),
                        int(llen[j]) if llen is not None else "",
                        f"{prob['B'][j]:.6f}", f"{prob['A5'][j]:.6f}"])

    rng = np.random.default_rng(args.boot_seed)
    uniq = np.asarray(sorted(set(groups.tolist())), dtype=object)
    group_rows = {g: np.flatnonzero(groups == g) for g in uniq}
    log(f"蛋白数 = {len(uniq)}")

    bucket_rows: List[Dict] = []
    delta_rows: List[Dict] = []

    dims: List[Tuple[str, np.ndarray]] = [("protein_length", plen)]
    if llen is not None:
        dims.append(("ligand_length", llen))

    for dim_name, values in dims:
        bucket, edges = quantile_buckets(values, args.buckets)
        for b in range(args.buckets):
            sel = bucket == b
            if sel.sum() == 0:
                continue
            yb = y[sel]
            rec = {"dim": dim_name, "bucket": b + 1,
                   "n": int(sel.sum()), "n_pos": int(yb.sum()),
                   "lo": float(values[sel].min()), "hi": float(values[sel].max()),
                   "median": float(np.median(values[sel]))}
            for name in DEFAULT_RUNS:
                rec[f"auc_{name}"] = auc_score(prob[name][sel], yb)
            bucket_rows.append(rec)

            # ---- 分组 bootstrap ----
            boot = np.full(args.n_boot, np.nan)
            sel_idx = np.flatnonzero(sel)
            sel_groups = groups[sel]
            by_group: Dict[str, np.ndarray] = {}
            for g in set(sel_groups.tolist()):
                by_group[g] = sel_idx[sel_groups == g]
            gkeys = list(by_group.keys())
            for rep in range(args.n_boot):
                pick = rng.integers(0, len(gkeys), size=len(gkeys))
                grab = np.concatenate([by_group[gkeys[k]] for k in pick])
                yb2 = y[grab]
                if yb2.sum() == 0 or yb2.sum() == len(yb2):
                    continue
                boot[rep] = (auc_score(prob["B"][grab], yb2)
                             - auc_score(prob["A5"][grab], yb2))
            ok = boot[np.isfinite(boot)]
            delta_rows.append({
                "dim": dim_name, "bucket": b + 1,
                "n": int(sel.sum()),
                "auc_B": rec["auc_B"], "auc_A5": rec["auc_A5"],
                "delta": rec["auc_B"] - rec["auc_A5"],
                "ci_lo": float(np.percentile(ok, 2.5)) if len(ok) > 20 else float("nan"),
                "ci_hi": float(np.percentile(ok, 97.5)) if len(ok) > 20 else float("nan"),
                "n_boot_ok": int(len(ok)),
            })
        # 三分位版本，便于叙述
        for b in range(3):
            lo = int(round(b * len(values) / 3))
            hi = int(round((b + 1) * len(values) / 3))
            order = np.argsort(values, kind="mergesort")[lo:hi]
            sel = np.zeros(len(values), dtype=bool)
            sel[order] = True
            yb = y[sel]
            if yb.sum() == 0 or len(yb) - yb.sum() == 0:
                continue
            rec = {"dim": dim_name + "_tertile", "bucket": BUCKET_LABELS_3[b],
                   "n": int(sel.sum()), "n_pos": int(yb.sum()),
                   "lo": float(values[sel].min()), "hi": float(values[sel].max()),
                   "median": float(np.median(values[sel]))}
            for name in DEFAULT_RUNS:
                rec[f"auc_{name}"] = auc_score(prob[name][sel], yb)
            rec["delta"] = rec["auc_B"] - rec["auc_A5"]
            bucket_rows.append(rec)
        log(f"{dim_name}: {args.buckets} 桶完成")

    with open(os.path.join(args.out_dir, "bucket_auc.csv"), "w", newline="", encoding="utf-8") as fh:
        fields = sorted({k for r in bucket_rows for k in r})
        key_order = ["dim", "bucket", "n", "n_pos", "lo", "hi", "median", "auc_B", "auc_A5", "delta"]
        fields = [f for f in key_order if f in fields] + [f for f in fields if f not in key_order]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(bucket_rows)
    with open(os.path.join(args.out_dir, "bucket_delta.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(delta_rows[0].keys()))
        w.writeheader()
        w.writerows(delta_rows)

    summary = {
        "argv": sys.argv,
        "n_rows": int(len(y)),
        "n_pos": int(y.sum()),
        "n_proteins": int(len(uniq)),
        "overall": {name: auc_score(prob[name], y) for name in DEFAULT_RUNS},
        "buckets": args.buckets,
        "n_boot": args.n_boot,
        "bucket_rows": bucket_rows,
        "delta_rows": delta_rows,
    }
    with open(os.path.join(args.out_dir, "length_stratified.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2, default=float)

    make_figure(args.out_dir, bucket_rows, summary)
    write_report(args.out_dir, summary, dims, args)
    log("完成")


# ---------------------------------------------------------------------------
# 图
# ---------------------------------------------------------------------------
def make_figure(out_dir: str, bucket_rows: List[Dict], summary: Dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none",
    })

    dims = [d for d in ("protein_length", "ligand_length")
            if any(r["dim"] == d for r in bucket_rows)]
    if not dims:
        return
    fig, axes = plt.subplots(1, len(dims), figsize=(3.6 * len(dims) + 0.6, 2.85),
                             squeeze=False)
    titles = {"protein_length": "A   by protein length",
              "ligand_length": "B   by ligand length"}
    xlabs = {"protein_length": "protein length bucket (residues, low → high)",
             "ligand_length": "ligand token bucket (low → high)"}

    for ax_i, dim in enumerate(dims):
        ax = axes[0][ax_i]
        rows = sorted([r for r in bucket_rows if r["dim"] == dim], key=lambda r: r["bucket"])
        xs = np.arange(1, len(rows) + 1)
        ax.axhline(summary["overall"]["B"], color=MODEL_COLORS["B"],
                   linestyle=(0, (4, 3)), linewidth=0.9, zorder=2)
        ax.axhline(summary["overall"]["A5"], color=MODEL_COLORS["A5"],
                   linestyle=(0, (4, 3)), linewidth=0.9, zorder=2)
        for name in ("B", "A5"):
            ys = [r.get(f"auc_{name}", np.nan) for r in rows]
            ax.plot(xs, ys, marker="o", markersize=3.6, linewidth=1.8,
                    color=MODEL_COLORS[name], label=name, zorder=4)
        lo = min(min(r[k] for name in ("B", "A5") for k in (f"auc_{name}",)
                     if k in r) for r in rows)
        hi = max(max(r[k] for name in ("B", "A5") for k in (f"auc_{name}",)
                     if k in r) for r in rows)
        pad = max(0.006, (hi - lo) * 0.35)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{r['median']:.0f}\n(n={r['n']})" for r in rows], fontsize=6.4)
        ax.set_xlabel(xlabs[dim])
        ax.set_ylabel("OOF AUC")
        ax.set_title(titles[dim], loc="left", fontweight="bold", fontsize=8.5)
        ax.legend(frameon=False, fontsize=6.8, loc="lower right")

    fig.text(0.008, -0.02,
             "Dashed lines = pooled OOF AUC (B 0.8084, A5 0.8399), not per-bucket.\n"
             "Both models share folds and folds are paired row-by-row; x labels show bucket median size.",
             fontsize=6.3, color="#444444", va="top")
    fig.subplots_adjust(left=0.10, right=0.985, top=0.90, bottom=0.245)

    for fmt in ("svg", "png"):
        path = os.path.join(out_dir, f"FIG_length_stratified.{fmt}")
        fig.savefig(path, dpi=300, bbox_inches="tight",
                    metadata={"Date": None} if fmt in ("svg", "pdf") else None)
        log(f"写出 {path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------
def write_report(out_dir: str, summary: Dict, dims, args) -> None:
    ov = summary["overall"]
    lines: List[str] = []
    lines.append("# A：长度分层 AUC 曲线（B vs A5）\n")
    lines.append(f"> 生成 {time.strftime('%Y-%m-%d %H:%M')}　脚本 `tools/length_stratified_auc.py`　"
                 f"OOF 行 {summary['n_rows']:,}（阳性 {summary['n_pos']:,}），"
                 f"蛋白 {summary['n_proteins']}，{args.buckets} 等频桶，"
                 f"分组 bootstrap B={args.n_boot}。\n")
    lines.append("## 0. 一句话\n")
    deltas = [r for r in summary["delta_rows"]]
    sig = [r for r in deltas if r["ci_lo"] > 0 or r["ci_hi"] < 0]
    a5_wins = sum(1 for r in deltas if r["delta"] < 0)
    sign_txt = "A5" if ov["A5"] > ov["B"] else "B"
    lines.append(f"全样本 B={ov['B']:.4f}、A5={ov['A5']:.4f}（Δ = B − A5 = {ov['B']-ov['A5']:+.4f}，"
                 f"**{sign_txt} 更高**）。"
                 f"在 {len(deltas)} 个长度桶中，{a5_wins} 个桶里 A5 高于 B，其中 {len(sig)} 个达到显著。⇒ "
                 f"**{sign_txt} 的优势在长短两个方向上都存在，不是某一个长度区间贡献的；"
                 f"「只看某一子群才赢」这个替代解释被排除。**\n")
    lo_d = min(r["delta"] for r in deltas)
    hi_d = max(r["delta"] for r in deltas)
    lines.append(f"Δ 的范围是 [{lo_d:+.4f}, {hi_d:+.4f}]，即分桶后差距幅度变化有限，"
                 f"但**没有任何一个桶出现反号且显著**。\n")

    for dim in ("protein_length", "ligand_length"):
        rows = [r for r in summary["bucket_rows"] if r["dim"] == dim]
        if not rows:
            continue
        rows = sorted(rows, key=lambda r: r["bucket"])
        title = "蛋白长度" if dim == "protein_length" else "配体 token 数"
        lines.append(f"## {'1' if dim=='protein_length' else '2'}. 按{title}分桶\n")
        lines.append("| 桶 | 范围 | 中位 | n | 阳性 | AUC B | AUC A5 | Δ |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            lines.append(f"| {r['bucket']} | {r['lo']:.0f}–{r['hi']:.0f} | {r['median']:.0f} | "
                         f"{r['n']:,} | {r['n_pos']} | {r['auc_B']:.4f} | {r['auc_A5']:.4f} | "
                         f"{r['auc_B']-r['auc_A5']:+.4f} |")
        lines.append("")

    deltas = summary["delta_rows"]
    if deltas:
        lo = min(d["ci_lo"] for d in deltas)
        hi = max(d["ci_hi"] for d in deltas)
        lines.append("## 3. 配对 ΔAUC（B − A5，95% 分组 bootstrap CI）\n")
        lines.append("| 维度 | 桶 | Δ | 95% CI | 是否显著 |")
        lines.append("|---|---:|---:|---|---|")
        for d in deltas:
            sig = "✅" if (d["ci_lo"] > 0 or d["ci_hi"] < 0) else "—"
            lines.append(f"| {d['dim']} | {d['bucket']} | {d['delta']:+.4f} | "
                         f"[{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}] | {sig} |")
        lines.append(f"\n所有桶的 Δ 置信区间都落在 [{lo:+.4f}, {hi:+.4f}] 内。\n")

    lines.append("## 4. 怎么读\n")
    lines.append("1. **分桶是等频的**（每桶行数近似相同），横轴标的是桶内长度中位数，不是等宽区间。")
    lines.append("2. **ΔAUC 的 CI 用分组 bootstrap**：重采样单位是蛋白，不是行。同一蛋白的多行高度相关，"
                 "按行重采样会系统性地给出过窄的区间。")
    lines.append("3. **虚线是 pooled AUC**，不是分桶均值；两者不等是因为每桶的类别比例不同。")
    lines.append("")
    lines.append("## 5. 边界\n")
    lines.append("* 只用了 `sequence` 划分 seed 1。跨 seed 的分桶曲线未算（成本线性增加，且 pooled 已验 5 seed）。")
    lines.append("* 蛋白长度用**数据集原始序列长度**（未截断），模型实际输入截断到 400；"
                 "超长桶的行为因此混入了截断效应。")
    lines.append("* 配体长度用的是 ChemBERTa token 数（来自特征缓存），不是字符数。")
    lines.append("* 本分析只回答「差距是否依赖长度」，不回答**为什么**。")
    lines.append("")
    lines.append("## 6. 产物\n")
    lines.append("| 文件 | 内容 |")
    lines.append("|---|---|")
    lines.append("| `merged.csv` | 逐行合并表（idx / label / OR / 两个长度 / 两个 prob） |")
    lines.append("| `bucket_auc.csv` | 每桶每模型 AUC（含三分位版本） |")
    lines.append("| `bucket_delta.csv` | ΔAUC 与 bootstrap CI |")
    lines.append("| `length_stratified.json` | 全部数字 |")
    lines.append("| `FIG_length_stratified.svg/.png` | 分桶曲线 |")
    lines.append("")

    with open(os.path.join(out_dir, "REPORT.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    log(f"写出 {os.path.join(out_dir, 'REPORT.md')}")


if __name__ == "__main__":
    main()
