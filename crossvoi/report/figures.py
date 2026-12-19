# -*- coding: utf-8 -*-
"""AUROC / AUPRC 汇总表与图（只读，不训练）。

WHY THIS EXISTS
---------------
``tools/cv_report.py`` 已经把每个划分 × 每个 seed 的 accuracy / precision /
recall / f1 / roc_auc / pr_auc 连同 95% 置信区间写成了 CSV，但**没有出图**。
本脚本只做两件额外的事：

1. 把 ``per_run_metrics.csv`` 与 ``per_split_pooled.csv`` 合成一张**扁平表**
   ``auroc_auprc_ci.csv``（只保留两个阈值无关指标，但保留全部列以便复核）。
2. 画两张图（默认 SVG，文字可编辑）：
   * ``FIG_roc_pr_curves``      ROC 曲线 + PR 曲线，每个 seed 一条细线，均值一条粗线
   * ``FIG_auroc_auprc_ci``     AUROC / AUPRC 的均值 + 95% 置信区间点线图

口径（必须与 ``cv_report.py`` 一致，否则图和表对不上）
--------------------------------------------------------
* AUROC = ``sklearn.metrics.roc_auc_score``（含并列处理的秩统计量）。
* AUPRC = **average precision**（右 Riemann 和），对应
  ``sklearn.metrics.average_precision_score``，**不是** trapezoid 面积。
* CI 直接读 ``cv_report.py`` 的产物，本脚本不重算：
  - ``n_seeds >= 2`` 的划分用 ``per_split_pooled.csv``（OOF 按 (cluster, seed)
    重采样 2000 次的分组 bootstrap，这是**唯一正确的**跨 seed 区间）；
  - ``n_seeds == 1`` 的划分（两个相似性划分）用 ``per_run_metrics.csv`` 的
    per-run 区间，并在 ``ci_source`` 列标注，**不要**把它当成跨 seed 区间。
* 曲线上的"均值线"= 把每个 seed 的曲线插值到公共网格后取平均；阴影 = 跨 seed
  的 min–max（5 条线画 SD 没有意义）。它**不是**某个真实模型，只是展示用。
* 原始曲线每个不同阈值一个点（单条可达 4 万点），落盘前统一插值到 501 点公共
  网格；PR 曲线先按"同一 recall 取最大 precision"压成阶梯包络，因此图上 PR
  曲线下面积会略高于表里的 AUPRC（表里的值才是严格 average precision）。

用法
----
    python tools/performance_figures.py \\
        --report_dir reports/cv_5splits_poolfix_bootstrap-group \\
        --runs_root runs_poolfix \\
        --out_dir reports/cv_5splits_poolfix_bootstrap-group/figures \\
        --fig_format svg
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from crossvoi.core.schema import build_manifest, write_manifest

# 顺序固定：前三个是主划分，后两个是单 seed 的相似性划分。
DEFAULT_ORDER = ("random", "sequence", "smiles", "seqsim_t70", "ligsim_t70")
SPLIT_LABEL = {
    "random": "random\n(row-level)",
    "sequence": "sequence\n(<70% identity)",
    "smiles": "smiles\n(<70% similarity)",
    "seqsim_t70": "seqsim t70\n(1 seed)",
    "ligsim_t70": "ligsim t70\n(1 seed)",
}
MULTI_SEED_SPLITS = ("random", "sequence", "smiles")
METRICS = ("roc_auc", "pr_auc")
GRID_POINTS = 501        # 作图 / 落盘共用的 x 网格点数


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# 读取
# ---------------------------------------------------------------------------
def discover_runs(runs_root: Path, order) -> Dict[str, Dict[int, Path]]:
    """在 ``runs_root`` 下找到 ``<split>_cv_seed<S>_*`` 目录。"""
    pattern = re.compile(r"^(?P<split>[A-Za-z0-9_]+?)_cv_seed(?P<seed>\d+)_")
    found: Dict[str, Dict[int, Path]] = {}
    for path in sorted(runs_root.iterdir()):
        if not path.is_dir():
            continue
        m = pattern.match(path.name)
        if not m:
            continue
        split, seed = m.group("split"), int(m.group("seed"))
        if split not in order:
            continue
        if not (path / "oof_preds.csv").exists():
            continue
        found.setdefault(split, {})[seed] = path
    return found


def load_oof(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    missing = {"label", "prob"} - set(df.columns)
    if missing:
        raise SystemExit(f"[fatal] {path} lacks column(s) {sorted(missing)}")
    return df["label"].to_numpy(dtype=np.int64), df["prob"].to_numpy(dtype=np.float64)


# ---------------------------------------------------------------------------
# 指标与曲线
# ---------------------------------------------------------------------------
def _sk():
    from sklearn.metrics import (
        average_precision_score,
        precision_recall_curve,
        roc_auc_score,
        roc_curve,
    )
    return roc_auc_score, average_precision_score, roc_curve, precision_recall_curve


def _step_curve(x: np.ndarray, y: np.ndarray, y_up: bool) -> Tuple[np.ndarray, np.ndarray]:
    """把阈值级曲线压成严格单调、无重复 x 的阶梯曲线（插值前必须做）。

    ``roc_curve`` / ``precision_recall_curve`` 在每个不同阈值上返回一个点，
    因此同一个 x（例如 fpr=0 或 recall=0）会出现多次。``np.interp`` 遇到重复
    的 xp 会取到不确定的那个点，必须先去重：同一个 x 只保留信息量更大的 y
    （ROC 取最大 tpr，PR 取最大 precision），再对 y 取单调包络。
    """
    order = np.argsort(x, kind="stable")
    x, y = np.asarray(x, float)[order], np.asarray(y, float)[order]

    ux, first = np.unique(x, return_index=True)
    bounds = np.append(first, len(x))
    uy = np.array([y[a:b].max() for a, b in zip(bounds[:-1], bounds[1:])])

    if y_up:
        uy = np.maximum.accumulate(uy)
    else:
        # PR：recall 递增时 precision 应单调不增，取"能达到的最好精确率"包络
        uy = np.maximum.accumulate(uy[::-1])[::-1]
    return ux, uy


def seed_curve(labels: np.ndarray, probs: np.ndarray) -> dict:
    roc_auc_score, average_precision_score, roc_curve, precision_recall_curve = _sk()
    fpr, tpr, _ = roc_curve(labels, probs)
    precision, recall, _ = precision_recall_curve(labels, probs)

    fpr, tpr = _step_curve(fpr, tpr, y_up=True)
    # sklearn 返回的 recall 从高到低；翻转成递增，再压成阶梯曲线
    recall, precision = _step_curve(recall[::-1], precision[::-1], y_up=False)

    return {
        "auroc": float(roc_auc_score(labels, probs)),
        "auprc": float(average_precision_score(labels, probs)),
        "fpr": fpr,
        "tpr": tpr,
        "recall": recall,
        "precision": precision,
    }


def interp_curves(curves: List[dict], grid: np.ndarray,
                  x_key: str, y_key: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把多条曲线插值到公共 x 网格，返回 (mean, min, max)。"""
    stack = np.vstack([np.interp(grid, c[x_key], c[y_key]) for c in curves])
    return stack.mean(axis=0), stack.min(axis=0), stack.max(axis=0)


# ---------------------------------------------------------------------------
# 表
# ---------------------------------------------------------------------------
def build_table(report_dir: Path, runs: Dict[str, Dict[int, Path]],
                order) -> pd.DataFrame:
    """合并 per_run / per_split_pooled，输出扁平的长表。"""
    per_run = pd.read_csv(report_dir / "per_run_metrics.csv")
    pooled_path = report_dir / "per_split_pooled.csv"
    pooled = pd.read_csv(pooled_path) if pooled_path.exists() else pd.DataFrame()

    rows = []
    for split in order:
        if split not in runs:
            continue
        seeds = sorted(runs[split])
        n_seeds = len(seeds)
        for metric in METRICS:
            sub = per_run[(per_run["split"] == split) & (per_run["metric"] == metric)]
            values = sub["point"].to_numpy(dtype=np.float64)
            values = values[np.isfinite(values)]
            row = {
                "split": split,
                "n_seeds": n_seeds,
                "metric": metric,
                "mean": float(values.mean()),
                "sd_across_seeds": float(values.std(ddof=1)) if values.size > 1 else float("nan"),
                "min": float(values.min()),
                "max": float(values.max()),
            }
            if n_seeds >= 2 and not pooled.empty:
                p = pooled[(pooled["split"] == split) & (pooled["metric"] == metric)]
                if not p.empty:
                    row["ci_low"] = float(p["ci_low"].iloc[0])
                    row["ci_high"] = float(p["ci_high"].iloc[0])
                    row["ci_source"] = "pooled OOF, group bootstrap (2000x)"
                    row["n_bootstrap_rows"] = int(p["n"].iloc[0])
                else:
                    row["ci_low"] = row["mean"] - row["sd_across_seeds"]
                    row["ci_high"] = row["mean"] + row["sd_across_seeds"]
                    row["ci_source"] = "mean +/- sd (pooled row missing)"
                    row["n_bootstrap_rows"] = int(sub["n"].iloc[0])
            else:
                row["ci_low"] = float(sub["ci_low"].mean())
                row["ci_high"] = float(sub["ci_high"].mean())
                row["ci_source"] = "single-seed run bootstrap (NOT across seeds)"
                row["n_bootstrap_rows"] = int(sub["n"].iloc[0])
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 图
# ---------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "svg.fonttype": "none",      # 文字保留为 <text>，可在 Illustrator 里改
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 120,
    })
    return plt


def save(fig, path: Path, fmt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format=fmt, bbox_inches="tight", metadata={"Date": None})
    log(f"[fig] {path}")


def grid_rows(per_split: Dict[str, List[dict]], order, grid: np.ndarray) -> List[dict]:
    """把每条曲线插值到公共网格，作为作图原始数据落盘（体积可控）。

    ``roc_curve`` / ``precision_recall_curve`` 每个不同阈值都返回一个点，单条
    曲线可达 4 万点；直接落盘会得到几十 MB 的 CSV 而不增加信息量。
    """
    rows = []
    for split in order:
        for seed, cur in enumerate(per_split.get(split, []), start=1):
            for x_key, y_key, name in (("fpr", "tpr", "roc"),
                                       ("recall", "precision", "pr")):
                ys = np.interp(grid, cur[x_key], cur[y_key])
                for x, y in zip(grid, ys):
                    rows.append({"split": split, "seed": seed, "curve": name,
                                 "x": float(x), "y": float(y)})
    return rows


def plot_curves(per_split: Dict[str, List[dict]], order, prevalence: float,
                out_dir: Path, fmt: str) -> None:
    plt = _plt()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.0))

    grid = np.linspace(0.0, 1.0, GRID_POINTS)
    colors = {s: f"C{i}" for i, s in enumerate(order)}

    for split in order:
        curves = per_split.get(split)
        if not curves:
            continue
        c = colors[split]
        multi = split in MULTI_SEED_SPLITS
        alpha_line = 0.35 if multi else 0.9
        ls = "-" if multi else "--"
        for cur in curves:
            ax1.plot(cur["fpr"], cur["tpr"], color=c, lw=0.7, alpha=alpha_line,
                     ls=ls if not multi else "-")
            ax2.plot(cur["recall"], cur["precision"], color=c, lw=0.7,
                     alpha=alpha_line, ls=ls if not multi else "-")

        tpr_m, tpr_lo, tpr_hi = interp_curves(curves, grid, "fpr", "tpr")
        pre_m, pre_lo, pre_hi = interp_curves(curves, grid, "recall", "precision")
        ax1.fill_between(grid, tpr_lo, tpr_hi, color=c, alpha=0.10, lw=0)
        ax2.fill_between(grid, pre_lo, pre_hi, color=c, alpha=0.10, lw=0)
        ax1.plot(grid, tpr_m, color=c, lw=1.8,
                 label="%s (AUROC %.3f)" % (split, np.mean([q["auroc"] for q in curves])))
        ax2.plot(grid, pre_m, color=c, lw=1.8,
                 label="%s (AUPRC %.3f)" % (split, np.mean([q["auprc"] for q in curves])))

    ax1.plot([0, 1], [0, 1], color="grey", lw=0.8, ls=":")
    ax1.set_xlabel("false positive rate")
    ax1.set_ylabel("true positive rate")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_title("A  ROC (AUROC)", loc="left", fontsize=9)
    ax1.legend(fontsize=6, frameon=False, loc="lower right")

    ax2.axhline(prevalence, color="grey", lw=0.8, ls=":")
    ax2.annotate("chance = prevalence %.4f" % prevalence, (0.99, prevalence),
                 ha="right", va="bottom", fontsize=6, color="grey")
    ax2.set_xlabel("recall")
    ax2.set_ylabel("precision")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_title("B  precision-recall (AUPRC = average precision)", loc="left", fontsize=9)
    ax2.legend(fontsize=6, frameon=False, loc="upper right")

    fig.text(0.5, -0.04,
             "thin lines = one per seed (n=1 for the two similarity splits); thick line = "
             "mean curve (each seed interpolated to a common grid); band = min-max across seeds",
             ha="center", fontsize=6.5, style="italic")
    save(fig, out_dir / f"FIG_roc_pr_curves.{fmt}", fmt)
    plt.close(fig)


def plot_ci(table: pd.DataFrame, order, out_dir: Path, fmt: str) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2))

    titles = {"roc_auc": "A  AUROC", "pr_auc": "B  AUPRC (average precision)"}
    ylabels = {"roc_auc": "AUROC", "pr_auc": "AUPRC"}

    for ax, metric in zip(axes, METRICS):
        sub = table[table["metric"] == metric]
        xs, means, los, his = [], [], [], []
        for i, split in enumerate(order):
            r = sub[sub["split"] == split]
            if r.empty:
                continue
            r = r.iloc[0]
            xs.append(i)
            means.append(r["mean"])
            los.append(r["mean"] - r["ci_low"])
            his.append(r["ci_high"] - r["mean"])
        colors = ["C0" if order[int(x)] in MULTI_SEED_SPLITS else "C7" for x in xs]
        ax.bar(xs, means, width=0.55, color=colors, alpha=0.85)
        ax.errorbar(xs, means, yerr=[los, his], fmt="none", ecolor="k",
                    capsize=4, lw=1.0)
        for x, m in zip(xs, means):
            ax.annotate("%.3f" % m, (x, m), textcoords="offset points",
                        xytext=(0, 5), ha="center", fontsize=7)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([SPLIT_LABEL.get(s, s) for s in order], fontsize=7)
        ax.set_ylabel(ylabels[metric])
        ax.set_title(titles[metric], loc="left", fontsize=9)
        if metric == "roc_auc":
            ax.axhline(0.5, color="grey", lw=0.8, ls=":")
            ax.set_ylim(0.5, 1.0)
        else:
            ax.set_ylim(0.0, max(his[i] + means[i] for i in range(len(means))) * 1.30)

    # 图例：颜色代表「几个 seed 参与了这个估计」，不是划分本身
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="C0", alpha=0.85, linewidth=0,
              label="5 seeds pooled (bootstrap over groups)"),
        Patch(facecolor="C7", alpha=0.85, linewidth=0,
              label="1 seed only (no across-seed error)"),
    ]
    axes[0].legend(handles=handles, loc="lower left", frameon=False,
                   fontsize=6.4, handlelength=1.2, borderaxespad=0.3)

    fig.text(0.5, -0.06,
             "bars = mean over seeds, error bars = 95% CI. For the two similarity splits the "
             "interval comes from a single run, so it is NOT an across-seed interval.",
             ha="center", fontsize=6.5, style="italic")
    save(fig, out_dir / f"FIG_auroc_auprc_ci.{fmt}", fmt)
    plt.close(fig)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="AUROC/AUPRC summary table + figures.")
    ap.add_argument("--report_dir", default="reports/cv_5splits_poolfix_bootstrap-group")
    ap.add_argument("--runs_root", default="runs_poolfix")
    ap.add_argument("--out_dir", default=None,
                    help="default: <report_dir>/figures")
    ap.add_argument("--splits", nargs="+", default=list(DEFAULT_ORDER))
    ap.add_argument("--fig_format", default="svg", choices=["svg", "png", "pdf"])
    ap.add_argument("--dataset_path", default="data/Origin_data.csv",
                    help="used only to report the positive prevalence")
    return ap

def run(args, command=None):

    report_dir = Path(args.report_dir)
    out_dir = Path(args.out_dir) if args.out_dir else report_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    order = tuple(args.splits)

    runs = discover_runs(Path(args.runs_root), order)
    if not runs:
        raise SystemExit("[fatal] no run directory matched")
    log("[info] runs found: " + ", ".join(
        "%s=%d seed(s)" % (s, len(runs[s])) for s in order if s in runs))

    # ---- per-seed curves ------------------------------------------------ #
    per_split: Dict[str, List[dict]] = {}
    for split in order:
        if split not in runs:
            continue
        per_split[split] = []
        for seed in sorted(runs[split]):
            labels, probs = load_oof(runs[split][seed] / "oof_preds.csv")
            cur = seed_curve(labels, probs)
            per_split[split].append(cur)
            log("[info] %-10s seed%d  AUROC=%.4f  AUPRC=%.4f"
                % (split, seed, cur["auroc"], cur["auprc"]))

    # 只有插值到公共网格的数据才落盘（原始 per-threshold 点可达 4 万/条，没有额外信息）
    grid = np.linspace(0.0, 1.0, GRID_POINTS)
    curves = pd.DataFrame(grid_rows(per_split, order, grid))
    curves.to_csv(out_dir / "roc_pr_curve_points.csv", index=False)
    log("[csv] %s (%d rows)" % (out_dir / "roc_pr_curve_points.csv", len(curves)))

    # ---- table ----------------------------------------------------------- #
    table = build_table(report_dir, runs, order)
    table.to_csv(out_dir / "auroc_auprc_ci.csv", index=False)
    log("[csv] %s" % (out_dir / "auroc_auprc_ci.csv"))

    # ---- prevalence ------------------------------------------------------ #
    prevalence = float("nan")
    if Path(args.dataset_path).exists():
        d = pd.read_csv(args.dataset_path, usecols=["Responsive"])
        prevalence = float(d["Responsive"].mean())
    log("[info] prevalence = %.5f" % prevalence)

    # ---- figures --------------------------------------------------------- #
    plot_curves(per_split, order, prevalence, out_dir, args.fig_format)
    plot_ci(table, order, out_dir, args.fig_format)

    summary = {
        "report_dir": str(report_dir),
        "runs_root": args.runs_root,
        "splits": list(order),
        "seeds_per_split": {s: sorted(runs[s]) for s in order if s in runs},
        "prevalence": prevalence,
        "metrics": list(METRICS),
        "auprc_definition": "average precision (right Riemann sum), not trapezoid",
        "ci_multi_seed": "pooled OOF group bootstrap, 2000 resamples",
        "ci_single_seed": "per-run bootstrap over rows/clusters, NOT across seeds",
        "curve_band": "min-max across seeds; thick line = mean of interpolated curves",
        "curve_grid": f"{GRID_POINTS} equidistant points on x in [0, 1]",
        "pr_curve_construction": (
            "step envelope: per recall keep max precision, then non-increasing "
            "envelope; the area under the drawn PR curve is therefore slightly "
            "above the reported AUPRC (which is raw average precision)"
        ),
        "table": table.to_dict(orient="records"),
    }
    with open(out_dir / "performance_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    log("[ok] wrote %s" % out_dir)

    manifest = build_manifest(
        "performance_figures",
        probe="performance_figures",
        config={
            "splits": list(order),
            "fig_format": args.fig_format,
            "grid_points": GRID_POINTS,
            "metrics": list(METRICS),
        },
        inputs={
            "report_dir": str(report_dir),
            "runs_root": str(args.runs_root),
            "dataset_path": str(args.dataset_path),
        },
        extra={
            "seeds_per_split": summary["seeds_per_split"],
            "prevalence": prevalence,
            "files": [
                "roc_pr_curve_points.csv",
                "auroc_auprc_ci.csv",
                f"FIG_roc_pr_curves.{args.fig_format}",
                f"FIG_auroc_auprc_ci.{args.fig_format}",
                "performance_summary.json",
            ],
        },
        command=command,
    )
    write_manifest(out_dir, manifest)
    return summary



def main(argv=None) -> int:
    import sys
    args = build_parser().parse_args(argv)
    run(args, command=" ".join(sys.argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
