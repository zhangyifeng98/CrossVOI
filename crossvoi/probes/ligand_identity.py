# -*- coding: utf-8 -*-
"""「注意力认得蛋白、不认得配体」的**最直白版本**。

不再报 AUC，改成两件任何审稿人都不用学就能读懂的事：

1. **三类配对的相似度分布**（图 A）
   * ``换配体``（同一蛋白、不同配体）—— 如果注意力读配体，这里应该很低；
   * ``换蛋白``（同一配体、不同蛋白）—— 如果注意力读蛋白，这里应该很低；
   * ``都换``（互不相关）—— 地板。
2. **二选一辨认正确率**（图 B）
   随机拿一对「换配体」的样本，再随机拿一对「互不相关」的样本，
   问表示：哪一对更像？答对的比例就是表里的百分数。
   50% = 瞎猜。蛋白：**97.8%**；配体：**51.8%**。

这一点需要说清楚，否则会被误当成了新结果：
二选一正确率在数值上**恒等于**旧报告里的秩分离 AUC（同源同数，
``P(目标配对 > 随机配对)`` 就是二选一答对的概率）。本脚本只做了一次
「换算法说法」：把同一批逐对余弦拿出来，用任务语言讲一遍。

与已废弃的 top-1 检索的区别（重要）
----------------------------------
2AFC 的干扰项是**一对**随机无关样本，不是「候选集里最像的那个」，
所以不受候选数量影响。曾被废弃的 top-1 检索正是因为要在 ~1.2k 候选里取最大值，
背景重尾会把准确率压到 8%。这里没有取最大值这一步。

输入
----
只读 ``reports/protein_cross/shards/*.npz``（逐样本注意力指纹，已落盘），
**不重跑任何前向**，纯 CPU。

用法
----
    python tools/ligand_identity_simple.py
    python tools/ligand_identity_simple.py --repr pc_disp --out_dir reports/ligand_identity
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from crossvoi.core.schema import build_manifest, write_manifest
from crossvoi.probes import protein_cross as pc

# (key, 两行显示名)
REPRS = (
    ("pc_disp",    "protein_cross\nspread over ligand"),
    ("pc_focus",   "protein_cross\npeak over ligand"),
    ("lc_prof",    "ligand_cross\nresidue profile"),
    ("pc_contrib", "protein_cross\ncontribution"),
    ("lc_contrib", "ligand_cross\ncontribution"),
)
KEYS = tuple(k for k, _ in REPRS)
LABEL = dict(REPRS)

C_PROT = "#3d6d9e"
C_LIG = "#b5342a"
C_BG = "#555555"


def log(msg: str) -> None:
    print(f"[ligand_identity_simple] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 逐对余弦
# ---------------------------------------------------------------------------
def collect(shard_dir: str, seeds, keys, max_pairs: int):
    by_seed = pc.load_shards(Path(shard_dir), seeds)
    rng = np.random.default_rng(2024)
    out = {}
    for key in keys:
        rec = {"own": [], "cross": [], "bg": [], "per_seed": []}
        for seed in seeds:
            shards = by_seed.get(seed) or []
            if not shards:
                continue
            m = pc.merge_shards(shards)
            if key in pc.PROFILE_KEYS:
                vec = np.stack([pc.analysis_vector(key, row) for row in m[key]])
            else:
                vec = np.nan_to_num(m[key].astype(np.float64))
            pid, lig, cond = m["pid"], m["lig"], m["cond"]
            real = cond == 0
            v, p, l = vec[real], pid[real], lig[real]

            n = min(max_pairs, v.shape[0] * 4)
            a = rng.integers(0, v.shape[0], size=n)
            b = rng.integers(0, v.shape[0], size=n)
            keep = (p[a] != p[b]) & (l[a] != l[b])
            bg = pc.paired_cosines(v[a[keep]], v[b[keep]])

            left, right = pc._group_pairs(p, l, rng)
            own = pc.paired_cosines(v[left], v[right])

            left, right = pc._group_pairs(l, p, rng)
            keep = p[left] != p[right]
            cross = pc.paired_cosines(v[left][keep], v[right][keep])

            rec["own"].append(own)
            rec["cross"].append(cross)
            rec["bg"].append(bg)
            rec["per_seed"].append({
                "seed": int(seed),
                "own_mean": float(own.mean()),
                "cross_mean": float(cross.mean()),
                "bg_mean": float(bg.mean()),
                "acc_protein": 100.0 * float(pc.rank_separation(own, bg)["auc"]),
                "acc_ligand": 100.0 * float(pc.rank_separation(cross, bg)["auc"]),
                "n_own": int(own.size), "n_cross": int(cross.size),
                "n_bg": int(bg.size),
            })
            log(f"{key} seed{seed}: own={own.size} cross={cross.size} bg={bg.size}")
        out[key] = rec
    return out


def summary(values):
    values = np.asarray(values, dtype=np.float64)
    return {"mean": float(values.mean()), "median": float(np.median(values)),
            "p10": float(np.quantile(values, 0.1)),
            "p90": float(np.quantile(values, 0.9)), "n": int(values.size)}


# ---------------------------------------------------------------------------
# 图
# ---------------------------------------------------------------------------
def make_figure(data, hist_key, out_dir, fmt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none",
    })

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2),
                             gridspec_kw={"width_ratios": [1.0, 1.05],
                                          "wspace": 0.34})

    # ---------------- A: 三类配对的相似度分布 ----------------
    ax = axes[0]
    rec = data[hist_key]
    own = np.concatenate(rec["own"])
    cross = np.concatenate(rec["cross"])
    bg = np.concatenate(rec["bg"])
    bins = np.linspace(-0.25, 1.0, 76)

    ax.hist(bg, bins=bins, density=True, histtype="step", linewidth=1.4,
            color=C_BG, linestyle=(0, (4, 2.4)), zorder=3,
            label="both different (unrelated)")
    ax.hist(cross, bins=bins, density=True, histtype="step", linewidth=1.4,
            color=C_LIG, zorder=3, label="same ligand, other protein")
    ax.hist(own, bins=bins, density=True, histtype="stepfilled", linewidth=1.4,
            color=C_PROT, alpha=0.16, zorder=2)
    ax.hist(own, bins=bins, density=True, histtype="step", linewidth=1.6,
            color=C_PROT, zorder=4, label="same protein, other ligand")

    ax.set_xlim(-0.25, 1.0)
    ax.set_xlabel("similarity of two attention fingerprints (cosine)",
                  fontsize=7)
    ax.set_ylabel("share of pairs", fontsize=7)
    ax.tick_params(labelsize=7)
    ax.set_title("A   keeping the protein keeps the fingerprint",
                 fontsize=8.5, loc="left", pad=6)
    ax.grid(axis="y", color="#e8e8e8", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(fontsize=6.5, frameon=False, loc="upper center",
              handlelength=1.6, borderaxespad=0.1)

    # ---------------- B: 二选一辨认正确率 ----------------
    ax = axes[1]
    rows = []
    for key, _ in REPRS:
        ps = data[key]["per_seed"]
        rows.append({
            "key": key,
            "protein": float(np.mean([r["acc_protein"] for r in ps])),
            "ligand": float(np.mean([r["acc_ligand"] for r in ps])),
            "protein_lo": float(np.min([r["acc_protein"] for r in ps])),
            "protein_hi": float(np.max([r["acc_protein"] for r in ps])),
            "ligand_lo": float(np.min([r["acc_ligand"] for r in ps])),
            "ligand_hi": float(np.max([r["acc_ligand"] for r in ps])),
        })

    # 把 5 种「指纹定义」当成同一条结论的 5 次重复：并成两行，
    # 一行 = 能不能认出蛋白，一行 = 能不能认出配体。
    groups = (
        (1.0, "protein", "can it tell which\nprotein it is?", C_PROT),
        (0.0, "ligand", "can it tell which\nligand it is?", C_LIG),
    )
    jit = np.linspace(-0.13, 0.13, len(rows))
    for yy, field, name, color in groups:
        vals = np.asarray([r[field] for r in rows], dtype=float)
        lo = float(np.min([r[field + "_lo"] for r in rows]))
        hi = float(np.max([r[field + "_hi"] for r in rows]))
        mean = float(vals.mean())
        ax.barh(yy, mean, height=0.46, color=color, alpha=0.24,
                edgecolor=color, linewidth=0.9, zorder=2)
        ax.plot([lo, hi], [yy, yy], color="#333333", lw=1.0, zorder=3,
                solid_capstyle="butt")
        for xv in (lo, hi):
            ax.plot([xv, xv], [yy - 0.08, yy + 0.08], color="#333333",
                    lw=0.8, zorder=3)
        ax.scatter(vals, yy + jit, s=11, color=color, linewidths=0,
                   zorder=4)
        ax.text(mean - 2.0, yy, f"{mean:.1f}", va="center", ha="right",
                fontsize=7.2, color=color, zorder=5)

    ax.axvline(50, color=C_BG, linestyle=(0, (4, 3)), linewidth=1.0, zorder=1)
    ax.text(50.8, 1.62, "guessing (50%)", fontsize=6.6, color=C_BG,
            ha="left", va="center")

    ax.set_xlim(0, 112)
    ax.set_ylim(-0.72, 1.78)
    ax.set_yticks([g[0] for g in groups])
    ax.set_yticklabels([g[2] for g in groups], fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_xlabel("correct choices out of 100 (%, 50 = guessing)",
                  fontsize=7)
    ax.set_title("B   the fingerprint names the protein, not the ligand",
                 fontsize=8.5, loc="left", pad=6)
    ax.grid(axis="x", color="#e8e8e8", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#8a8a8a", alpha=0.35, edgecolor="#8a8a8a",
              label="bar = average of the 5 definitions"),
        Line2D([], [], marker="o", ls="none", ms=3.2, color="#555555",
               label="dot = one definition"),
        Line2D([], [], color="#333333", lw=1.0,
               label="line = full range (definitions and seeds)"),
    ]
    ax.legend(handles=handles, fontsize=6.2, frameon=False, loc="lower right",
              handlelength=1.5, borderaxespad=0.25, labelspacing=0.35)

    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"FIG_ligand_identity_simple.{fmt}")
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    log(f"wrote {out}")
    return out, rows


# ---------------------------------------------------------------------------
# CSV / JSON
# ---------------------------------------------------------------------------
def write_tables(data, rows, hist_key, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "ligand_identity_simple.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["panel", "item", "kind", "value"])
        rec = data[hist_key]
        for kind in ("own", "cross", "bg"):
            s = summary(np.concatenate(rec[kind]))
            name = {"own": "same_protein", "cross": "same_ligand",
                    "bg": "unrelated"}[kind]
            w.writerow(["A_similarity", hist_key, name + "_mean",
                        f"{s['mean']:.4f}"])
            w.writerow(["A_similarity", hist_key, name + "_median",
                        f"{s['median']:.4f}"])
        for r in rows:
            w.writerow(["B_accuracy", r["key"], "protein",
                        f"{r['protein']:.2f}"])
            w.writerow(["B_accuracy", r["key"], "ligand",
                        f"{r['ligand']:.2f}"])
    log(f"wrote {path}")

    payload = {
        "hist_key": hist_key,
        "representations": {
            r["key"]: {
                "accuracy_protein_pct": r["protein"],
                "accuracy_ligand_pct": r["ligand"],
                "accuracy_protein_min_pct": r["protein_lo"],
                "accuracy_protein_max_pct": r["protein_hi"],
                "accuracy_ligand_min_pct": r["ligand_lo"],
                "accuracy_ligand_max_pct": r["ligand_hi"],
            } for r in rows
        },
        "similarity": {
            key: {kind: summary(np.concatenate(data[key][kind]))
                  for kind in ("own", "cross", "bg")}
            for key in data
        },
        "per_seed": {key: data[key]["per_seed"] for key in data},
    }
    jpath = os.path.join(out_dir, "ligand_identity_simple.json")
    with open(jpath, "w") as fh:
        json.dump(payload, fh, indent=2)
    log(f"wrote {jpath}")
    return path, jpath


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--shard_dir", default="reports/protein_cross")
    p.add_argument("--seeds", default="1,2,3,4,5")
    p.add_argument("--max_pairs", type=int, default=200000)
    p.add_argument("--repr", default="lc_prof",
                   help="图 A 用哪个表示画直方图")
    p.add_argument("--out_dir", default="reports/ligand_identity")
    p.add_argument("--fig_format", default="svg", choices=["svg", "png", "pdf"])
    return p


def _manifest(args, seeds, command=None):
    return build_manifest(
        "ligand_identity_simple",
        probe="ligand_identity_simple",
        config={
            "seeds": list(seeds),
            "max_pairs": int(args.max_pairs),
            "repr": args.repr,
            "fig_format": args.fig_format,
        },
        inputs={"shard_dir": str(args.shard_dir)},
        command=command,
    )


def run(args, command=None):
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    data = collect(args.shard_dir, seeds, KEYS, args.max_pairs)
    _, rows = make_figure(data, args.repr, args.out_dir, args.fig_format)
    write_tables(data, rows, args.repr, args.out_dir)
    write_manifest(args.out_dir, _manifest(args, seeds, command))

    # 与旧报告对账：2AFC 正确率应当与 metrics.json 的 AUC 一致
    ref_path = os.path.join(args.shard_dir, "metrics.json")
    if os.path.exists(ref_path):
        with open(ref_path) as fh:
            ref = json.load(fh)["results"]
        print("\ncheck vs metrics.json (accuracy% vs AUC x100):")
        for r in rows:
            print(f"  {r['key']:11s} protein {r['protein']:6.2f} | "
                  f"{100 * ref[r['key']]['auc_protein']['mean']:6.2f}"
                  f"   ligand {r['ligand']:6.2f} | "
                  f"{100 * ref[r['key']]['auc_ligand']['mean']:6.2f}")
    return rows


def main(argv=None) -> int:
    import sys
    args = build_parser().parse_args(argv)
    run(args, command=" ".join(sys.argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
