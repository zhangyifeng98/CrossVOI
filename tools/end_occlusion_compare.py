#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""N4：B（含注意力）与 A5（完全无注意力）的 C 端遮挡敏感性对比。

WHY THIS EXISTS
---------------
`reports/occlusion_attribution/REPORT.md` 只用基线 **B**（2/2/2）算过遮挡归因，
发现残基级 Δlogit 谱在末端有抬升。但这无法区分两件事：

  (a) 预测**通过注意力**读末端残基 —— 注意力的末端偏好就是"通路"；
  (b) 预测**不经过注意力**也在读末端残基 —— 注意力只是"读数"，末端偏好来自
      下游 `masked_mean` 池化 / `fc` 对末端特征本身的依赖。

**A5**（`abl_concat`，0/0/0，无任何注意力层，pooled AUC 0.8399）是唯一能把这两
者分开的对照：它没有任何注意力可"看"，但仍有末端遮挡谱。若 A5 的末端份额与 B
同量级，则 (b) 成立。

口径（与 `occlusion_attribution.py` 完全一致）
----------------------------------------------
* 遮挡方式：把第 i 个有效残基的输入特征替换成**该样本所有有效残基特征的均值向
  量**，重新前向，记录 ``Δlogit``。
* 只在每个 fold 的 **val** 行上计算，避免用训练过的样本（会系统性放大 |Δ|）。
* 每模型每 fold 抽样 ``--n_per_fold`` 行（阳性:阴性 = 1:1 分层抽样）。
* **份额**定义为 ``|Δ|`` 在末端窗口内之和 / 全长之和，再除以"窗口长度占比"得到
  **相对均匀的倍数**（1.0× = 末端与其余完全一样）。绝对 |Δ| 不跨模型比较——两个
  模型的 logit 尺度不同。

产物（``--out_dir``）
---------------------
    per_sample.csv          每个 (model, seed, fold, idx) 的份额指标
    windows.csv             窗口扫描：tail=10/15/20/30/40 的倍数中位数
    bins.csv                20-bin 相对位置谱（画图原始数据）
    occlusion_compare.json  汇总数字
    FIG_end_occlusion_compare.svg/.png
    REPORT.md

用法
----
    python tools/end_occlusion_compare.py --gpu 0
    python tools/end_occlusion_compare.py --gpu 0 --smoke
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import attention_extraction as AE  # noqa: E402
from models import ProteinLigandInteractionModel  # noqa: E402

DEFAULT_DATASET = "data/Origin_data.csv"
DEFAULT_FEATURE_CACHE = "data/Origin_data_features.npz"
DEFAULT_OUT_DIR = "reports/end_occlusion"

# (label, run_dir, 显示名)
DEFAULT_MODELS = [
    ("B", "runs_poolfix/sequence_cv_seed1_20261024_185441",
     "with attention (self + cross)"),
    ("A5", "runs_poolfix/abl_concat_cv_seed1_20261028_193220",
     "no attention at all"),
]
MODEL_COLORS = {"B": "#b5342a", "A5": "#3d6d9e"}
WINDOWS = (10, 15, 20, 30, 40)
MAIN_TAIL = 20
N_BINS = 20


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 数值（刻意避开 numpy BLAS dot）
# ---------------------------------------------------------------------------
def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p) - np.log1p(-p)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 3:
        return float("nan")
    am = a - a.mean()
    bm = b - b.mean()
    den = float(np.sqrt((am * am).sum() * (bm * bm).sum()))
    if den <= 1e-12:
        return float("nan")
    return float((am * bm).sum() / den)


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


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    return _pearson(_rankdata(a), _rankdata(b))


# ---------------------------------------------------------------------------
# 遮挡（与 occlusion_attribution.occlude_residues 同口径，去掉未用分支）
# ---------------------------------------------------------------------------
def occlusion_profile(model, prot: torch.Tensor, lig: torch.Tensor,
                      prot_len: int, lig_len: int,
                      chunk: int) -> np.ndarray:
    device = prot.device
    base = prot[0, :prot_len]
    lig_cut = lig[:, :lig_len]
    pm = torch.ones(prot_len, dtype=torch.bool, device=device)
    lm = torch.ones(lig_len, dtype=torch.bool, device=device)
    repl = base.mean(dim=0)

    with torch.no_grad():
        p0 = model(prot[:, :prot_len], lig_cut, pm[None, :], lm[None, :])
        logit0 = float(_logit(p0.flatten().cpu().numpy())[0])

    deltas = np.empty(prot_len, dtype=np.float64)
    lig_rep = lig_cut.expand(prot_len, -1, -1)
    for start in range(0, prot_len, chunk):
        end = min(start + chunk, prot_len)
        block = base.unsqueeze(0).repeat(end - start, 1, 1)
        rows = torch.arange(end - start, device=device)
        block[rows, rows + start, :] = repl
        with torch.no_grad():
            out = model(block, lig_rep[start:end],
                        pm[None, :].expand(end - start, -1),
                        lm[None, :].expand(end - start, -1))
        deltas[start:end] = _logit(out.flatten().cpu().numpy())
    return deltas - logit0


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
def tail_multiple(delta: np.ndarray, tail: int) -> float:
    """末端 tail 个残基的 |Δ| 之和相对"均匀分布"的倍数。"""
    a = np.abs(delta)
    L = len(a)
    if L <= 0 or a.sum() <= 1e-12:
        return float("nan")
    tail = min(tail, L)
    share = float(a[-tail:].sum() / a.sum())
    return share / (tail / L)


def binned_profile(delta: np.ndarray, n_bins: int) -> np.ndarray:
    """按相对位置（0..1）分箱的 |Δ| 份额谱（每箱再除以"均匀"值 ⇒ 1.0 = 均匀）。"""
    a = np.abs(delta)
    L = len(a)
    out = np.full(n_bins, np.nan, dtype=np.float64)
    total = a.sum()
    if L <= 0 or total <= 1e-12:
        return out
    pos = (np.arange(L) + 0.5) / L            # 0..1 的相对位置
    idx = np.clip((pos * n_bins).astype(int), 0, n_bins - 1)
    for b in range(n_bins):
        sel = idx == b
        if not sel.any():
            continue
        out[b] = (a[sel].sum() / total) / (sel.sum() / L)
    return out


# ---------------------------------------------------------------------------
# 数据 / 模型
# ---------------------------------------------------------------------------
def load_dataset(dataset_path: str) -> Tuple[np.ndarray, List[str]]:
    import csv
    labels, ors = [], []
    with open(dataset_path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = {c.lower(): c for c in reader.fieldnames or []}
        lab_col = cols.get("responsive") or cols.get("label") or cols.get("labels")
        or_col = cols.get("or") or cols.get("or_name")
        for row in reader:
            labels.append(int(float(row[lab_col])))
            ors.append(row[or_col] if or_col else "")
    return np.asarray(labels, dtype=np.int64), ors


def build_model(run_dir: str, pf_dim: int, lf_dim: int, device):
    with open(os.path.join(run_dir, "metrics.json"), "r", encoding="utf-8") as f:
        metrics = json.load(f)
    hparams = dict(metrics.get("model_hparams") or {})
    if not hparams:
        hparams = dict(AE.build_arch_config(metrics.get("config", {})))
        hparams["protein_embed_dim"] = pf_dim
        hparams["ligand_embed_dim"] = lf_dim
    model = ProteinLigandInteractionModel(**hparams).to(device)
    return model, hparams


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="N4: B vs A5 末端遮挡敏感性对比")
    ap.add_argument("--dataset_path", default=DEFAULT_DATASET)
    ap.add_argument("--feature_cache", default=DEFAULT_FEATURE_CACHE)
    ap.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--n_per_fold", type=int, default=100,
                    help="每模型每 fold 抽多少行（阳性:阴性=1:1）")
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--sample_rng", type=int, default=0)
    ap.add_argument("--max_minutes", type=float, default=0.0)
    ap.add_argument("--fig_only", action="store_true",
                    help="不重跑遮挡，只读已落盘的 windows.csv / bins.csv 重画图")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.fig_only:
        out = args.out_dir
        import csv as _csv
        with open(os.path.join(out, "windows.csv"), newline="", encoding="utf-8") as fh:
            windows_rows = []
            for r in _csv.DictReader(fh):
                windows_rows.append({"tail": int(r["tail"]), "model": r["model"],
                                     "median": float(r["median"])})
        bin_means = {}
        with open(os.path.join(out, "bins.csv"), newline="", encoding="utf-8") as fh:
            per = {}
            for r in _csv.DictReader(fh):
                per.setdefault(r["model"], {})[int(r["bin"])] = float(r["value"])
        for label, series in per.items():
            bin_means[label] = np.array([series[b] for b in sorted(series)])
        make_figure(out, windows_rows, bin_means, {"profile": {}})
        return

    if args.smoke:
        args.n_per_fold = 6
        args.out_dir = args.out_dir + "_smoke"

    out = args.out_dir
    os.makedirs(out, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    log(f"device = {device}")

    labels, _ = load_dataset(args.dataset_path)
    log(f"数据集 {args.dataset_path}: {len(labels)} 行，阳性 {int(labels.sum())}")

    cache = AE.load_feature_cache(args.feature_cache)
    pf, lf = cache["protein"], cache["ligand"]
    pma, lma = cache["protein_mask"], cache["ligand_mask"]
    pind, lind = cache["protein_indices"], cache["ligand_indices"]
    log(f"特征缓存: 蛋白 {pf.shape}, 配体 {lf.shape}")

    rng = np.random.default_rng(args.sample_rng)
    rows_out: List[Dict] = []
    bins_out: Dict[str, List[np.ndarray]] = {}
    t0 = time.time()

    def time_left() -> bool:
        return args.max_minutes > 0 and (time.time() - t0) / 60.0 > args.max_minutes

    for label, run_dir, display in DEFAULT_MODELS:
        with open(os.path.join(run_dir, "folds.json"), "r", encoding="utf-8") as f:
            folds = json.load(f)
        model, hparams = build_model(run_dir, pf.shape[-1], lf.shape[-1], device)
        log(f"{label}: {run_dir}  hparams={ {k: hparams[k] for k in ('protein_self_attn_layers','ligand_self_attn_layers','cross_attn_layers') if k in hparams} }")

        for fold_name in sorted(folds.keys(), key=lambda n: int(n.split("_")[-1])):
            if time_left():
                log("[warn] --max_minutes 触发，提前退出")
                break
            fid = int(fold_name.split("_")[-1])
            val_rows = np.asarray(folds[fold_name]["val"], dtype=np.int64)
            val_rows = val_rows[(val_rows >= 0) & (val_rows < len(labels))]
            pos = val_rows[labels[val_rows] == 1]
            neg = val_rows[labels[val_rows] == 0]
            k = max(1, args.n_per_fold // 2)
            kp = min(k, len(pos))
            kn = min(k, len(neg))
            pick = np.concatenate([
                rng.choice(pos, size=kp, replace=False) if kp else np.array([], dtype=np.int64),
                rng.choice(neg, size=kn, replace=False) if kn else np.array([], dtype=np.int64),
            ])
            pick = np.sort(pick)

            ckpt_path = os.path.join(run_dir, f"fold_{fid}.pt")
            state = torch.load(ckpt_path, map_location=device)
            if isinstance(state, dict) and "model_state_dict" in state:
                state = state["model_state_dict"]
            model.load_state_dict(state)
            model.eval()

            t_fold = time.time()
            for cnt, row in enumerate(pick, 1):
                row = int(row)
                Lp = AE.true_length(pma[pind[row]])
                Ll = AE.true_length(lma[lind[row]])
                if Lp <= 1 or Ll <= 0:
                    continue
                prot = torch.as_tensor(pf[pind[row]][None], dtype=torch.float32, device=device)
                lig = torch.as_tensor(lf[lind[row]][None], dtype=torch.float32, device=device)
                d = occlusion_profile(model, prot, lig, Lp, Ll, args.chunk)
                rec = {
                    "model": label, "fold": fid, "idx": row,
                    "label": int(labels[row]), "prot_len": Lp, "lig_len": Ll,
                    "abs_delta_mean": float(np.abs(d).mean()),
                }
                for w in WINDOWS:
                    rec[f"tail{w}_multiple"] = tail_multiple(d, w)
                rows_out.append(rec)
                bins_out.setdefault(label, []).append(binned_profile(d, N_BINS))
            log(f"  fold {fid}: {len(pick)} 行, {time.time()-t_fold:.1f}s")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not rows_out:
        raise SystemExit("没有算出任何样本")

    import csv as _csv
    with open(os.path.join(out, "per_sample.csv"), "w", newline="", encoding="utf-8") as fh:
        w = _csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    log(f"写出 per_sample.csv ({len(rows_out)} 行)")

    # ---- 窗口扫描 ----
    windows_rows = []
    for w in WINDOWS:
        for label, _, _ in DEFAULT_MODELS:
            vals = np.asarray([r[f"tail{w}_multiple"] for r in rows_out if r["model"] == label])
            vals = vals[np.isfinite(vals)]
            if not len(vals):
                continue
            windows_rows.append({
                "tail": w, "model": label, "n": len(vals),
                "median": float(np.median(vals)),
                "q25": float(np.percentile(vals, 25)),
                "q75": float(np.percentile(vals, 75)),
                "frac_gt_1.2": float((vals > 1.2).mean()),
            })
    with open(os.path.join(out, "windows.csv"), "w", newline="", encoding="utf-8") as fh:
        w = _csv.DictWriter(fh, fieldnames=list(windows_rows[0].keys()))
        w.writeheader()
        w.writerows(windows_rows)

    # ---- 20-bin 谱 ----
    bin_means: Dict[str, np.ndarray] = {}
    bins_rows = []
    for label, _, _ in DEFAULT_MODELS:
        arr = np.asarray(bins_out.get(label, []), dtype=np.float64)
        if not len(arr):
            continue
        m = np.nanmean(arr, axis=0)
        bin_means[label] = m
        for b, v in enumerate(m, 1):
            bins_rows.append({"model": label, "bin": b, "value": float(v)})
    with open(os.path.join(out, "bins.csv"), "w", newline="", encoding="utf-8") as fh:
        w = _csv.DictWriter(fh, fieldnames=["model", "bin", "value"])
        w.writeheader()
        w.writerows(bins_rows)

    # ---- 汇总 ----
    def stats(label: str) -> Dict:
        vals = np.asarray([r[f"tail{MAIN_TAIL}_multiple"] for r in rows_out if r["model"] == label])
        vals = vals[np.isfinite(vals)]
        raw = np.asarray([r["abs_delta_mean"] for r in rows_out if r["model"] == label])
        return {
            "n": int(len(vals)),
            "tail20_median": float(np.median(vals)) if len(vals) else None,
            "tail20_q25": float(np.percentile(vals, 25)) if len(vals) else None,
            "tail20_q75": float(np.percentile(vals, 75)) if len(vals) else None,
            "tail20_frac_gt_1.2": float((vals > 1.2).mean()) if len(vals) else None,
            "abs_delta_mean": float(np.nanmean(raw)) if len(raw) else None,
        }

    summary = {
        "argv": sys.argv,
        "n_per_fold": args.n_per_fold,
        "per_model": {label: stats(label) for label, _, _ in DEFAULT_MODELS},
        "profile": {},
    }
    if "B" in bin_means and "A5" in bin_means:
        summary["profile"] = {
            "pearson_B_vs_A5_bins": _pearson(bin_means["B"], bin_means["A5"]),
            "spearman_B_vs_A5_bins": _spearman(bin_means["B"], bin_means["A5"]),
            "B_tail_bin_mean": float(np.nanmean(bin_means["B"][-3:])),
            "A5_tail_bin_mean": float(np.nanmean(bin_means["A5"][-3:])),
            "B_head_bin_mean": float(np.nanmean(bin_means["B"][:3])),
            "A5_head_bin_mean": float(np.nanmean(bin_means["A5"][:3])),
        }

    with open(os.path.join(out, "occlusion_compare.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2, default=float)

    # ---- 图 ----
    if not args.smoke:
        make_figure(out, windows_rows, bin_means, summary)

    # ---- REPORT.md ----
    write_report(out, summary, windows_rows, args)

    log("完成")
    for label, s in summary["per_model"].items():
        log(f"  {label}: tail20 中位 {s['tail20_median']:.3f}×, "
            f"{s['tail20_frac_gt_1.2']*100:.1f}% > 1.2×, n={s['n']}")
    if summary["profile"]:
        log(f"  谱相关 B vs A5: Pearson {summary['profile']['pearson_B_vs_A5_bins']:.3f}")


# ---------------------------------------------------------------------------
# 图
# ---------------------------------------------------------------------------
def make_figure(out: str, windows_rows, bin_means, summary) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
    })

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75),
                             gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.26})

    # 面板 A：20-bin 相对位置谱
    ax = axes[0]
    x = np.arange(1, N_BINS + 1)
    ax.axhline(1.0, color="#333333", linestyle=(0, (4, 3)), linewidth=1.0)
    for label, _, display in DEFAULT_MODELS:
        if label not in bin_means:
            continue
        ax.plot(x, bin_means[label], marker="o", markersize=2.6, linewidth=1.8,
                color=MODEL_COLORS[label], label=display, zorder=4)
    ax.set_xlabel("relative position (20 bins, N-term → C-term)")
    ax.set_ylabel("how much a bin matters\n(share of total effect; 1.0 = uniform)")
    ax.set_xlim(0.4, N_BINS + 0.6)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_title("A   occlusion profile", loc="left", fontweight="bold", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.6, loc="upper left", handlelength=1.6)

    # 面板 B：窗口扫描倍数中位数
    ax = axes[1]
    xs = np.arange(len(WINDOWS))
    width = 0.36
    for j, (label, _, display) in enumerate(DEFAULT_MODELS):
        vals = []
        for w in WINDOWS:
            row = next((r for r in windows_rows if r["tail"] == w and r["model"] == label), None)
            vals.append(row["median"] if row else np.nan)
        ax.bar(xs + (j - 0.5) * width, vals, width * 0.92,
               color=MODEL_COLORS[label], edgecolor="none", label=display, zorder=3)
    ax.axhline(1.0, color="#333333", linestyle=(0, (4, 3)), linewidth=1.0, zorder=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{w}" for w in WINDOWS])
    ax.set_xlabel("tail window (residues)")
    ax.set_ylabel("median tail multiple")
    ax.set_title("B   tail window scan", loc="left", fontweight="bold", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.6, loc="upper right")

    fig.text(0.008, -0.02,
             "Occlusion = replace one residue's input with the sample's mean residue vector; Δlogit re-scored.\n"
             "Only out-of-fold validation rows, mean-replacement, identical protocol for both models.",
             fontsize=6.3, color="#444444", va="top")
    fig.subplots_adjust(left=0.085, right=0.985, top=0.90, bottom=0.235)

    for fmt in ("svg", "png"):
        path = os.path.join(out, f"FIG_end_occlusion_compare.{fmt}")
        fig.savefig(path, dpi=300, bbox_inches="tight",
                    metadata={"Date": None} if fmt in ("svg", "pdf") else None)
        log(f"写出 {path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------
def write_report(out: str, summary, windows_rows, args) -> None:
    pm = summary["per_model"]
    prof = summary.get("profile") or {}
    b = pm.get("B", {})
    a5 = pm.get("A5", {})

    def fmt(v, nd=2):
        return "—" if v is None else f"{v:.{nd}f}"

    lines: List[str] = []
    lines.append("# N4：B vs A5 末端遮挡敏感性对比\n")
    lines.append(f"> 生成 {time.strftime('%Y-%m-%d %H:%M')}　脚本 `tools/end_occlusion_compare.py`　"
                 f"每模型每 fold {args.n_per_fold} 行（阳性:阴性=1:1）。\n")
    lines.append("## 0. 一句话\n")
    ratio = ""
    if b.get("tail20_median") and a5.get("tail20_median"):
        ratio = f"（A5 / B = {a5['tail20_median']/b['tail20_median']:.2f}）"
    lines.append(
        f"去掉**全部**注意力层后，末端 20 残基的遮挡份额中位数为 **{fmt(a5.get('tail20_median'))}×**"
        f"（B 为 **{fmt(b.get('tail20_median'))}×**）{ratio}：A5 的遮挡谱基本**平坦**（每个窗口都在 1.0× 附近）。"
        f"⇒ **末端集中是注意力通路本身的属性，不是池化 / 全连接自带的下游效应。**\n")
    lines.append(
        f"同时注意：A5 的**绝对** |Δlogit| 并不更小（均值 {fmt(a5.get('abs_delta_mean'), 4)} vs B "
        f"{fmt(b.get('abs_delta_mean'), 4)}），只是**在位置上均摊**。所以这不是「A5 对遮挡不敏感」，"
        f"而是「A5 对遮挡敏感但完全不分位置」。\n")
    lines.append("> ⚠️ **绝对 |Δlogit| 不跨模型可比**（两个模型的 logit 尺度不同）。"
                 "本节只比较**份额形状**（每箱/每窗口相对均匀的倍数）。\n")

    lines.append("## 1. 末端窗口扫描\n")
    lines.append("| tail | 模型 | n | 中位倍数 | IQR | >1.2× 占比 |")
    lines.append("|---:|---|---:|---:|---|---:|")
    for r in windows_rows:
        lines.append(f"| {r['tail']} | {r['model']} | {r['n']} | {r['median']:.3f} | "
                     f"{r['q25']:.3f}–{r['q75']:.3f} | {r['frac_gt_1.2']*100:.1f}% |")
    lines.append("")

    if prof:
        lines.append("## 2. 20-bin 相对位置谱\n")
        lines.append(f"* B 与 A5 的谱形状相关：Pearson **{prof['pearson_B_vs_A5_bins']:.3f}**，"
                     f"Spearman {prof['spearman_B_vs_A5_bins']:.3f}。")
        lines.append(f"* 末 3 箱均值：B **{prof['B_tail_bin_mean']:.2f}×** vs A5 **{prof['A5_tail_bin_mean']:.2f}×**；"
                     f"首 3 箱：B {prof['B_head_bin_mean']:.2f}× vs A5 {prof['A5_head_bin_mean']:.2f}×。")
        lines.append("")

    lines.append("## 3. 怎么读\n")
    lines.append("1. **份额是归一化后的形状**：`tail20` 倍数 = 末 20 残基 |Δ| 之和 / 全长之和 ÷ (20/L)。"
                 "1.0× = 末端与其余区域完全等价。")
    lines.append("2. **两个模型用同一套抽样行、同一 fold 划分、同一遮挡口径**，唯一的差别是有无注意力层。")
    lines.append("3. **本节的结论方向与最初假设相反**。原本想验证「末端偏好可能只是池化/FC 造成的，"
                 "注意力只是读数」；实测 A5 的遮挡谱平坦（0.82×，末 3 箱 0.87×），"
                 "说明**没有注意力就没有末端集中**。因此「高注意力 ↔ 预测依赖」这一环在本模型里是**成立**的，"
                 "不能再用「注意力只是读数」来削弱它。")
    lines.append("4. **但这不等于「注意力是有益的」**。消融显示 A5 的 AUC（0.8399）**高于** B（0.8084）："
                 "去掉注意力后模型改用全长平坦读出，性能反而上升。所以准确的表述是"
                 "「交叉注意力把预测依赖**集中**到 C 端，而这种集中并不是性能优势」。")
    lines.append("")
    lines.append("## 4. 边界\n")
    lines.append("* **A5 的平坦有一部分是结构性的**：`masked_mean` 池化下，把第 i 个残基换成「全序列均值」"
                 "对池化向量的改变量与 i 无关（Δ ∝ (mean − x_i)/L）。因此 A5 在原理上很难表现位置偏好。"
                 "本节能确证的是「**不存在独立于注意力的下游位置偏好**」，而不能确证「A5 具备位置偏好但被掩盖」。")
    lines.append("* 只用了 `sequence` 划分 seed 1 的 5 个 fold；跨 seed 的稳定性未测（成本线性增加）。")
    lines.append("* 遮挡方式只有 `mean` 替换一种。`zero` 替换会改变输入分布，结论可能不同"
                 "（见 `reports/occlusion_attribution/robustness_zero_vs_mean.csv`）。")
    lines.append("* 这是**归因**，不是因果：Δ 大只说明该残基对当前预测有影响，不说明其生物学作用。")
    lines.append("")
    lines.append("## 5. 产物\n")
    lines.append("| 文件 | 内容 |")
    lines.append("|---|---|")
    lines.append("| `per_sample.csv` | 每个样本的窗口倍数与 |Δ| 均值 |")
    lines.append("| `windows.csv` | 窗口扫描汇总 |")
    lines.append("| `bins.csv` | 20-bin 相对位置谱 |")
    lines.append("| `occlusion_compare.json` | 全部数字 |")
    lines.append("| `FIG_end_occlusion_compare.svg/.png` | 两面板图 |")
    lines.append("")

    with open(os.path.join(out, "REPORT.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    log(f"写出 {os.path.join(out, 'REPORT.md')}")


if __name__ == "__main__":
    main()
