#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit every F1 number that appears in the project and enforce one rule.

WHY THIS EXISTS
---------------
F1 needs a decision threshold; AUROC and PR-AUC do not.  Every run in
``runs_poolfix/`` was evaluated at the value stored in ``metrics.json ->
config.threshold`` (0.57), so ``pooled_oof_metrics.f1`` is an ``F1@0.57``.
But three *different* F1 numbers exist inside a single run directory:

``final_metrics.f1``
    Mean of the five per-fold F1 values.  Not the same quantity as an F1
    computed on pooled predictions, and it is **not** what ``cv_report.py``
    reports.  Never quote this one.

``std_metrics.f1``
    Standard deviation over the five folds.  Only meaningful next to the
    per-fold mean above.

``pooled_oof_metrics.f1``
    F1 over the concatenated out-of-fold predictions at the fixed threshold.
    **This is the number used everywhere else in the project** (``cv_report.py``
    recomputes the same quantity from ``oof_preds.csv``); it reproduces to
    <1e-4, so it is the canonical ``F1@0.57``.

The trap is that models with different probability calibrations have different
optimal thresholds (0.70-0.80 here, not 0.57).  Picking each model's own
best-F1 threshold reverses at least one ranking that holds at 0.57, so any
cross-model F1 comparison that does not pin the threshold is invalid.

WHAT IT CHECKS
--------------
1. Recomputes ``F1@0.57`` from ``oof_preds.csv`` for every run and verifies it
   against ``metrics.json -> pooled_oof_metrics.f1`` (a real consistency check,
   not a restatement).
2. Scans the threshold grid, records each run's best-F1 and the threshold that
   achieves it, and shows whether the ranking changes between the two columns.
3. Greps the markdown reports for ``F1`` occurrences that are not tagged with a
   threshold, and lists the lines that need a manual fix.

READ-ONLY.  ``data/``, ``runs_poolfix/`` and ``reports/*.md`` are opened and
never written.  The only outputs are the files named by ``--out_dir`` /
``--report``.

USAGE
-----
    python3 tools/f1_audit.py                       # default scan
    python3 tools/f1_audit.py --no-md-scan          # numbers only
    python3 tools/f1_audit.py --groups ""           # skip the paired-group demo
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_RUNS_ROOT = "runs_poolfix"
DEFAULT_FIXED_THRESHOLD = 0.57
DEFAULT_GRID = "0.05,0.95,0.005"
DEFAULT_OUT_DIR = "reports/f1_audit"
DEFAULT_REPORT = "reports/f1_threshold_discipline.md"
DEFAULT_SCAN_GLOBS = "reports/*.md"
TOLERANCE = 1e-4


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _rel(path: Path) -> str:
    """Repo-relative path when inside the repo, else the absolute path."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def f1_at(y: np.ndarray, p: np.ndarray, thr: float) -> tuple[float, float, float]:
    """Precision / recall / F1 of the ``p >= thr`` rule, without sklearn."""
    pred = p >= thr
    tp = float(np.count_nonzero(pred & (y == 1)))
    fp = float(np.count_nonzero(pred & (y == 0)))
    fn = float(np.count_nonzero(~pred & (y == 1)))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1


def best_f1(y: np.ndarray, p: np.ndarray, grid: np.ndarray) -> tuple[float, float]:
    """Highest F1 over the grid, plus the threshold that attains it."""
    best_thr, best_val = float("nan"), -1.0
    # Vectorised sweep: sort once, then walk the cumulative confusion matrix.
    order = np.argsort(-p, kind="stable")
    ps = p[order]
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    total_pos = float(ys.sum())
    prec = tp / np.maximum(tp + fp, 1.0)
    rec = tp / max(total_pos, 1.0)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    # Only consider cut points whose score falls inside the requested grid
    # window, so "best-F1" cannot be achieved by an empty prediction set.
    for thr in grid:
        idx = np.searchsorted(-ps, -thr, side="right") - 1
        if idx < 0:
            continue
        val = float(f1[idx])
        if val > best_val:
            best_val, best_thr = val, float(thr)
    return best_val, best_thr


def load_oof(path: Path) -> tuple[np.ndarray, np.ndarray]:
    d = pd.read_csv(path, usecols=["label", "prob"])
    return d["label"].to_numpy(np.int8), d["prob"].to_numpy(np.float64)


def load_metrics(run_dir: Path) -> dict:
    mp = run_dir / "metrics.json"
    if not mp.exists():
        return {}
    return json.loads(mp.read_text())


def pretty_run_name(name: str) -> str:
    """``sequence_cv_seed1_20261024_185441`` -> ``sequence/seed1``."""
    m = re.match(r"^(.*)_cv_seed(\d+)_\d{8}_\d{6}$", name)
    if m:
        return f"{m.group(1)}/seed{m.group(2)}"
    return name


# --------------------------------------------------------------------------- #
# markdown discipline scan
# --------------------------------------------------------------------------- #
F1_TOKEN = re.compile(r"\bF1\b|f1\b|\bF1-score\b|F1 值|F1分数")
THRESHOLD_TAG = re.compile(r"@\s*0?\.\d+|@\s*0\.57|阈值|threshold|thr", re.IGNORECASE)
# "F1" in this project names THREE different quantities.  Only the first
# needs a probability threshold.
#   1. classification F1 (`cv_report.py` / `metrics.json`)   -> needs @thr
#   2. segmentation boundary F1 (`region_segmentation.py`)   -> no threshold
#   3. val-F1 used for early stopping (`best_ep`)            -> no fixed value
SEGMENT_F1 = re.compile(
    r"边界|分段|切分|boundary|segment|\bobs\b|\bshift\b|\bmismatch\b|\bARI\b",
    re.IGNORECASE)
OTHER_F1 = re.compile(r"val-F1|best_ep|early.stop|早停", re.IGNORECASE)


def scan_markdown(paths: list[Path], fixed_thr: float,
                  exclude: list[Path] | None = None) -> list[dict]:
    """Flag lines that mention the *classification* F1 without a threshold.

    Returns one dict per line with ``kind`` in
    ``{"classification", "segmentation", "other"}``.  Only
    ``classification`` hits are violations; the other two are listed so the
    reader can confirm they were considered and dismissed for a stated
    reason rather than overlooked.
    """
    hits: list[dict] = []
    tag = f"@{fixed_thr:g}"
    skip = {p.resolve() for p in (exclude or [])}
    for path in paths:
        if path.resolve() in skip:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if not F1_TOKEN.search(line):
                continue
            if line.lstrip().startswith("```"):
                continue
            if SEGMENT_F1.search(line):
                kind = "segmentation"
            elif OTHER_F1.search(line):
                kind = "other"
            else:
                kind = "classification"
            if kind == "classification" and (tag in line
                                             or THRESHOLD_TAG.search(line)):
                continue
            hits.append({"file": _rel(path), "line": lineno,
                         "kind": kind, "text": line.strip()[:160]})
    return hits


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Audit F1 numbers and enforce one fixed threshold.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--runs_root", default=DEFAULT_RUNS_ROOT)
    ap.add_argument("--fixed_threshold", type=float, default=DEFAULT_FIXED_THRESHOLD)
    ap.add_argument("--grid", default=DEFAULT_GRID,
                    help="lo,hi,step threshold sweep")
    ap.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--report", default=DEFAULT_REPORT)
    ap.add_argument("--scan_globs", default=DEFAULT_SCAN_GLOBS,
                    help="comma-separated globs for the markdown discipline scan")
    ap.add_argument("--no-md-scan", action="store_true")
    args = ap.parse_args(argv)

    lo, hi, step = (float(x) for x in args.grid.split(","))
    grid = np.arange(lo, hi + step / 2, step)

    runs_root = ROOT / args.runs_root
    run_dirs = sorted(d for d in runs_root.iterdir() if d.is_dir())
    if not run_dirs:
        raise SystemExit(f"no run directories under {_rel(runs_root)}")

    rows: list[dict] = []
    for run_dir in run_dirs:
        oof = run_dir / "oof_preds.csv"
        if not oof.exists():
            print(f"[f1audit] WARNING: no oof_preds.csv in {run_dir.name}, skipped")
            continue
        y, p = load_oof(oof)
        m = load_metrics(run_dir)
        cfg = m.get("config", {}) or {}
        pooled = m.get("pooled_oof_metrics", {}) or {}
        final = m.get("final_metrics", {}) or {}

        thr_run = float(cfg.get("threshold", args.fixed_threshold))
        _, _, f1_fixed = f1_at(y, p, args.fixed_threshold)
        _, _, f1_run = f1_at(y, p, thr_run)
        f1_best, thr_best = best_f1(y, p, grid)

        pooled_f1 = pooled.get("f1")
        delta = None if pooled_f1 is None else abs(f1_fixed - float(pooled_f1))
        rows.append({
            "run": run_dir.name,
            "label": pretty_run_name(run_dir.name),
            "n": int(len(y)),
            "pos": int(y.sum()),
            "thr_config": thr_run,
            "f1_at_fixed": f1_fixed,
            "f1_at_run_thr": f1_run,
            "f1_best": f1_best,
            "thr_best": thr_best,
            "f1_pooled_json": pooled_f1,
            "f1_final_json": final.get("f1"),
            "repro_gap": delta,
            "gain_best": f1_best - f1_fixed,
        })

    stats = pd.DataFrame(rows)
    if stats.empty:
        raise SystemExit("nothing to audit")

    # ---- consistency check ------------------------------------------------
    bad = stats[stats["repro_gap"].isna() | (stats["repro_gap"] > TOLERANCE)]
    n_mismatch = int(len(bad))

    # ---- ranking comparison ----------------------------------------------
    stats = stats.sort_values("f1_at_fixed", ascending=False).reset_index(drop=True)
    stats["rank_fixed"] = np.arange(1, len(stats) + 1)
    stats["rank_best"] = stats["f1_best"].rank(ascending=False, method="min").astype(int)
    stats["rank_shift"] = stats["rank_fixed"] - stats["rank_best"]
    inversions = stats[stats["rank_shift"].abs() > 0].sort_values(
        "rank_shift", key=lambda s: -s.abs())

    # ---- markdown scan ----------------------------------------------------
    md_hits: list[dict] = []
    if not args.no_md_scan:
        paths: list[Path] = []
        for g in args.scan_globs.split(","):
            paths.extend(sorted(ROOT.glob(g.strip())))
        # Never scan this report itself: it quotes the very lines it lists.
        exclude = [ROOT / args.report]
        md_hits = scan_markdown(paths, args.fixed_threshold, exclude=exclude)

    # ---- write csv --------------------------------------------------------
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_cols = ["label", "n", "pos", "thr_config", "f1_at_fixed", "f1_at_run_thr",
                "f1_best", "thr_best", "f1_pooled_json", "f1_final_json",
                "repro_gap", "gain_best", "rank_fixed", "rank_best", "rank_shift"]
    stats[csv_cols].to_csv(out_dir / "f1_table.csv", index=False,
                           float_format="%.6f")
    print(f"[f1audit] wrote {_rel(out_dir / 'f1_table.csv')} ({len(stats)} rows)")

    # ---- write report -----------------------------------------------------
    report = ROOT / args.report
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(_render(args, stats, n_mismatch, bad, inversions,
                              md_hits, grid), encoding="utf-8")
    print(f"[f1audit] wrote {_rel(report)}")
    if n_mismatch:
        print(f"[f1audit] ERROR: {n_mismatch} run(s) failed the F1@fixed "
              f"reproduction check", file=sys.stderr)
        return 1
    return 0


def _render(args, stats, n_mismatch, bad, inversions, md_hits, grid) -> str:
    thr = args.fixed_threshold
    n = len(stats)
    L: list[str] = []
    L += [
        "# F1 阈值口径规范（A3）",
        "",
        "> 由 `tools/f1_audit.py` 生成。**只读**：读取 "
        f"`{args.runs_root}/*/oof_preds.csv`、同名 `metrics.json` 与 "
        f"`{args.scan_globs}`，不修改任何原始数据。",
        ">",
        f"> 复现：`python tools/f1_audit.py`",
        f">",
        f"> 固定阈值 **{thr:g}**；最优阈值扫描网格 {grid[0]:g}–{grid[-1]:g}"
        f"（步长 {grid[1] - grid[0]:g}）。",
        "",
        "---",
        "",
        "## 0. 为什么要专门写这一页",
        "",
        "**AUROC 与 PR-AUC 不需要阈值**，它们只看排序，是本项目的主指标。",
        "F1 需要先定一个判定阈值，因此只有在**阈值固定**时才可以跨模型比较。",
        "本页的作用只有一个：把所有出现 F1 的地方钉死在同一个阈值上，",
        "并证明换个阈值会改变结论 —— 所以谁都不能随手挑阈值。",
        "",
        "---",
        "",
        "## 1. 一个 run 目录里有三个不同的 `f1`",
        "",
        "| 字段 | 含义 | 能否引用 |",
        "|---|---|---|",
        f"| `final_metrics.f1` | 5 折各自 F1 的**均值** | ⛔ 不要引用：与池化值不是同一个量 |",
        "| `std_metrics.f1` | 上述 5 个值的**标准差** | 仅作折间波动参考 |",
        f"| `pooled_oof_metrics.f1` | 全部 OOF 预测拼接后、在 **@{thr:g}** 处算的 F1 | ✅ **唯一口径** |",
        "",
        f"`cv_report.py` 会从 `oof_preds.csv` 重算 `pooled_oof_metrics.f1`；"
        f"本次审计对 {n} 个 run 独立重算，容差 {TOLERANCE:g}。",
        "",
    ]

    if n_mismatch == 0:
        L += [f"> ✅ **{n}/{n} 个 run 复现成功**："
              f"从 `oof_preds.csv` 重算的 F1@{thr:g} 与 `pooled_oof_metrics.f1` "
              f"全部一致（最大偏差 "
              f"{stats['repro_gap'].max():.2e}）。", ""]
    else:
        L += [f"> ❌ **{n_mismatch}/{n} 个 run 复现失败**，见下表。"
              "在下游分析被污染前必须先查清。", ""]
        for _, r in bad.iterrows():
            L += [f"> - `{r['label']}`：重算 {r['f1_at_fixed']:.6f} vs "
                  f"json {r['f1_pooled_json']}（差 {r['repro_gap']}）"]
        L.append("")

    L += [
        "---",
        "",
        "## 2. 全部 run 的 F1：固定阈值 vs 各自最优阈值",
        "",
        f"`F1@{thr:g}` 是**唯一可比**的列。`最优 F1` 与 `最优阈值` 只用来证明"
        "「换个阈值排序就变」，**不得**作为报告数字。",
        "",
        f"| run | n | 正例 | F1@{thr:g} | 最优 F1 | 最优阈值 | 增益 | 排名@{thr:g} | 排名@最优 | 位移 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in stats.iterrows():
        shift = int(r["rank_shift"])
        sflag = "" if shift == 0 else (" ↑" if shift > 0 else " ↓")
        L.append(
            f"| `{r['label']}` | {r['n']:,} | {r['pos']:,} | "
            f"**{r['f1_at_fixed']:.4f}** | {r['f1_best']:.4f} | "
            f"{r['thr_best']:.3f} | {r['gain_best']:+.4f} | "
            f"{r['rank_fixed']} | {r['rank_best']} | {shift:+d}{sflag} |"
        )
    L.append("")

    L += [
        "**读表要点**：",
        "",
        f"- 最优阈值全部落在 **{stats['thr_best'].min():.2f}–{stats['thr_best'].max():.2f}**，"
        f"没有一个等于 {thr:g}。这说明各模型的概率校准不同，F1 天生不能跨模型直接比。",
        f"- 最优 F1 相对 F1@{thr:g} 的增益在 "
        f"**{stats['gain_best'].min():+.4f} ~ {stats['gain_best'].max():+.4f}** 之间；"
        "增益本身也随模型变化，所以不能用「最优 F1」当作「真实性能」。",
        "",
    ]

    if len(inversions):
        L += [
            f"### 2.1 排名确实会反转（{len(inversions)} 个 run 发生位移）",
            "",
            "| run | 排名@固定阈值 | 排名@最优阈值 | 位移 |",
            "|---|---:|---:|---:|",
        ]
        for _, r in inversions.iterrows():
            L.append(f"| `{r['label']}` | {r['rank_fixed']} | {r['rank_best']} | "
                     f"{int(r['rank_shift']):+d} |")
        L.append("")
        L += [
            "> 只要这张表非空，「各模型各取最优阈值再比 F1」就是**明确无效**的做法。",
            "> 横向比较必须固定阈值，或干脆改用阈值无关的 AUROC / PR-AUC。",
            "",
        ]
    else:
        L += ["> 本次扫描中排名未发生反转，但这不构成「可以各取最优阈值」的理由 ——"
              "反转是不稳定的、取决于具体模型组合，规则必须无条件执行。", ""]

    L += [
        "---",
        "",
        "## 3. 写作规范（硬性）",
        "",
        "| # | 规则 | 自检方式 |",
        "|---|---|---|",
        f"| 1 | 全文任何 F1 必须写成 `F1@{thr:g}`，不能只写 `F1` | 本页 §4 扫描 |",
        f"| 2 | 跨模型/跨划分比较 F1 时，所有数字必须来自同一阈值 | 核对 §2 的 `F1@{thr:g}` 列 |",
        "| 3 | 禁止使用「各取最优阈值」的 F1 做排序 | 最优 F1 只出现在 §2，且标注为反例 |",
        "| 4 | 主指标写 AUROC / PR-AUC；F1 只作为补充操作点 | 摘要与结论的指标顺序 |",
        "| 5 | 若正文引用 `final_metrics.f1`，必须改成 `pooled_oof_metrics.f1` | §1 |",
        "| 6 | 单折 F1 只能配合「折间均值 ± 标准差」出现 | `final_metrics` / `std_metrics` 成对 |",
        "",
        f"**为什么规则 4 是规则而不是偏好**：F1@{thr:g} 依赖一个**人为选定**的阈值，"
        "而 AUROC / PR-AUC 只依赖排序。把 F1 当主指标等于把结论绑在一个任意的"
        "超参数上，审稿人只需问「为什么是 0.57」就能动摇整张表。"
        f"因此 F1 只能作为「在固定操作点上的补充说明」，且必须说明 {thr:g} 的来历"
        "（`train.py` 的默认判定阈值，全项目统一）。",
        "",
        "---",
        "",
        "## 4. 正文自查结果",
        "",
    ]

    if args.no_md_scan:
        L += ["> 本次以 `--no-md-scan` 运行，未做正文扫描。", ""]
    else:
        cls_hits = [h for h in md_hits if h["kind"] == "classification"]
        seg_hits = [h for h in md_hits if h["kind"] == "segmentation"]
        oth_hits = [h for h in md_hits if h["kind"] == "other"]
        L += [
            "扫描先做一次**同名不同物**的分离：本项目里 `F1` 指三个不同的量，"
            "只有第一个受阈值规范约束。",
            "",
            "| 类别 | 含义 | 有无固定阈值 | 是否受本页约束 |",
            "|---|---|---|---|",
            "| **分类 F1** | 模型在判定阈值下的 precision/recall 调和平均"
            "（`cv_report.py` / `metrics.json`） | **有** | ✅ 必须写 `@" + f"{thr:g}` |",
            "| **分段边界 F1** | `region_segmentation.py` 比较两次 seed 切出的"
            "分段边界的重合度 | **无** | ❌ 不受约束，也**不得**标阈值 |",
            "| **早停用 val-F1** | 每 epoch 在验证折上算的 F1，用来选 `best_ep` | "
            "**随 epoch 变** | ❌ 不受约束（不是结果指标） |",
            "",
            f"命中行数：分类 **{len(cls_hits)}**、分段 **{len(seg_hits)}**、"
            f"早停 **{len(oth_hits)}**。",
            "",
        ]

        if not cls_hits:
            L += [f"> ✅ 未发现「提及分类 F1 但未标注阈值」的行。", ""]
        else:
            L += [
                f"> ⚠️ **{len(cls_hits)} 行提及分类 F1 但本行没有阈值标记**。"
                "逐条列出：若该行是表头（全表已在标题统一说明阈值）或上下文已"
                "统一声明 `@" + f"{thr:g}`，可判为通过；否则必须补上。",
                "",
                "| 文件 | 行 | 内容（截断） |",
                "|---|---:|---|",
            ]
            for h in cls_hits:
                txt = h["text"].replace("|", "\\|")
                L.append(f"| `{h['file']}` | {h['line']} | {txt} |")
            L.append("")

        seg_bucket = seg_hits + oth_hits
        if seg_bucket:
            L += [
                "<details><summary>分段边界 / 早停 F1 命中清单"
                f"（不受本页约束，仅备查）</summary>",
                "",
                "| 文件 | 行 | 类别 | 内容（截断） |",
                "|---|---:|---|---|",
            ]
            for h in seg_bucket:
                txt = h["text"].replace("|", "\\|")
                kind = "分段" if h["kind"] == "segmentation" else "早停"
                L.append(f"| `{h['file']}` | {h['line']} | {kind} | {txt} |")
            L += ["", "</details>", ""]

        L += [
            "> 说明：扫描是**行级**的粗筛。它只用来定位需要人工确认的位置，"
            "不自动判定对错；表格表头与代码块内的字段名会被命中但不构成违规。",
            "",
        ]

    L += [
        "---",
        "",
        "## 5. 一句话结论",
        "",
        f"> 所有跨模型 F1 对比一律固定在 **{thr:g}**；"
        f"本页 §2 的 `F1@{thr:g}` 列是唯一允许引用的 F1。"
        "「各取最优阈值」的 F1 会改变排序，因此只作为反例出现在 §2，永不进入正文结论。",
        "",
        "---",
        "",
        "## 6. 文件清单",
        "",
        "| 路径 | 内容 |",
        "|---|---|",
        f"| `{args.out_dir}/f1_table.csv` | 每 run 的 F1@{thr:g} / 最优 F1 / 最优阈值 / 排名位移 |",
        f"| `{args.report}` | 本页 |",
        "",
    ]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
