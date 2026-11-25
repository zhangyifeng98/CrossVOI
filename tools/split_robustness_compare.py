# -*- coding: utf-8 -*-
"""划分稳健性：把 `PROBE`（逐层线性探针）与 `SWAP`（配体置换）在
`sequence` 与 `smiles` 两个划分上的读数并排放。

为什么要做
----------
``reports/linear_probe/REPORT.md`` 与 ``reports/ligand_swap/REPORT.md`` 都只在
``sequence`` 划分上算过。审稿人最容易问的一句是「换个划分还成立吗」。本脚本
不重新训练、不重新前向，只把已经算好的两组读数放在一起对照，成本近零。

⚠️ 关于 `smiles` 那一份 `SWAP` 的 `A5` 行
------------------------------------------
`A5`（`abl_concat`）**只有 `sequence` 划分的 run**，所以在
``reports/ligand_swap_smiles/`` 里它的数值与 ``reports/ligand_swap/`` 完全相同。
它**不是**一个新划分的结果，本脚本因此在对照中**剔除 A5**，只用 `B`。

读法
----
* `PROBE`：逐层「线性可解码性」。`ligand_input` 是模型未触碰的参照，任何下游
  层都不应高于它。
* `SWAP`：整列置换后的 AUC 掉幅。它衡量**预测对某条通道的依赖**，依赖大小会
  随「该划分把哪一侧留作未见」而变化，因此它**不是**架构常数，跨划分比较时
  必须连着这一点说。

用法
----
    python tools/split_robustness_compare.py
"""

from __future__ import annotations

import argparse
import json
import os

LAYERS = ("ligand_input", "ligand_x", "ligand_self", "cross_ligand_x",
          "ligand_pooled")
LAYER_LABELS = {
    "ligand_input": "ligand_input\n(ChemBERTa)",
    "ligand_x": "ligand_x\n(projection)",
    "ligand_self": "ligand_self\n(self attn)",
    "cross_ligand_x": "cross_ligand_x\n(cross attn)",
    "ligand_pooled": "ligand_pooled\n→ fc input",
}
SPLIT_COLORS = {"sequence": "#b5342a", "smiles": "#3d6d9e"}
SPLIT_MARKERS = {"sequence": "o", "smiles": "s"}


def log(msg: str) -> None:
    print(f"[split_robustness] {msg}", flush=True)


def load_probe(path: str):
    with open(path) as fh:
        payload = json.load(fh)
    layers = payload["layers"]
    out = {}
    for name in LAYERS:
        out[name] = {
            "ligand": layers[name]["ligand_random"]["mean"],
            "protein": layers[name]["protein_random"]["mean"],
            "ligand_null": layers[name].get("ligand_null", {}).get("mean"),
        }
    return out, payload


def load_swap(path: str):
    with open(path) as fh:
        payload = json.load(fh)
    models = payload["models"]
    out = {}
    for name, m in models.items():
        perm = m.get("perm_auc") or {}
        out[name] = {
            "orig": perm["orig"]["mean"],
            "lig_perm": perm["lig_perm"]["mean"],
            "prot_perm": perm["prot_perm"]["mean"],
            "drop_ligand": perm["orig"]["mean"] - perm["lig_perm"]["mean"],
            "drop_protein": perm["orig"]["mean"] - perm["prot_perm"]["mean"],
            "delta_median": {k: v["median"] for k, v in m["delta"].items()},
            "ratio_median": {k: v["median"] for k, v in m["ratio"].items()},
            "protein_span_median": m["protein_span"]["median"],
            "n_groups": m["n_groups"],
            "n_proteins": m["n_proteins"],
        }
    return out


def make_figure(out_dir, probe, swap) -> None:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none",
    })

    splits = [s for s in ("sequence", "smiles") if s in probe]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 2.95),
                             gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})

    # ---- A/B: PROBE 逐层 ----
    for ax, key, title, ylab in (
        (axes[0], "ligand", "A   ligand identity (linear probe)",
         "ligand-ID top-1"),
        (axes[1], "protein", "B   protein identity (positive control)",
         "protein-ID top-1"),
    ):
        xs = np.arange(len(LAYERS))
        for sp in splits:
            ys = [probe[sp][L][key] for L in LAYERS]
            ax.plot(xs, ys, marker=SPLIT_MARKERS[sp], markersize=3.8,
                    linewidth=1.7, color=SPLIT_COLORS[sp], label=sp, zorder=4)
        ax.set_xticks(xs)
        ax.set_xticklabels([LAYER_LABELS[L] for L in LAYERS], fontsize=6.0)
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=8.5)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", color="#dddddd", linewidth=0.6, zorder=0)
        ax.legend(frameon=False, fontsize=6.8, loc="lower left")

    # ---- C: SWAP 掉幅（只画 B）----
    ax = axes[2]
    xs = np.arange(2)
    width = 0.36
    for i, sp in enumerate(splits):
        if "B" not in swap[sp]:
            continue
        vals = [swap[sp]["B"]["drop_ligand"], swap[sp]["B"]["drop_protein"]]
        bars = ax.bar(xs + (i - 0.5) * width, vals, width * 0.9,
                      color=SPLIT_COLORS[sp], edgecolor="white",
                      linewidth=0.6, label=sp, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=6.2,
                    color=SPLIT_COLORS[sp])
    ax.set_xticks(xs)
    ax.set_xticklabels(["permute\nligand column", "permute\nprotein column"],
                       fontsize=6.8)
    ax.set_ylabel("OOF AUC drop")
    ax.set_ylim(0, 0.30)
    ax.set_title("C   column-permutation damage (B)", loc="left",
                 fontweight="bold", fontsize=8.5)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6, zorder=0)
    ax.legend(frameon=False, fontsize=6.8, loc="upper left")

    fig.text(0.008, -0.045,
             "A/B: same probe, same rows (2,319 positives); only the training "
             "split of the underlying model differs. Layers are the forward "
             "ligand chain up to the vector fed to `fc`.\n"
             "C: what a split holds out changes what the model leans on — "
             "under `smiles` the ligand column matters less and the protein "
             "column more, so C is a dependence measure, not an architecture "
             "constant.",
             fontsize=6.2, color="#444444", va="top")
    fig.subplots_adjust(left=0.062, right=0.988, top=0.88, bottom=0.235,
                        wspace=0.30)

    for fmt in ("svg", "png"):
        path = os.path.join(out_dir, f"FIG_split_robustness.{fmt}")
        fig.savefig(path, dpi=300, bbox_inches="tight",
                    metadata={"Date": None} if fmt in ("svg", "pdf") else None)
        log(f"写出 {path}")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="reports/split_robustness")
    ap.add_argument("--probe_sequence", default="reports/linear_probe/metrics.json")
    ap.add_argument("--probe_smiles",
                    default="reports/linear_probe_smiles/metrics.json")
    ap.add_argument("--swap_sequence", default="reports/ligand_swap/metrics.json")
    ap.add_argument("--swap_smiles",
                    default="reports/ligand_swap_smiles/metrics.json")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    probe, probe_raw = {}, {}
    for sp, path in (("sequence", args.probe_sequence),
                     ("smiles", args.probe_smiles)):
        probe[sp], probe_raw[sp] = load_probe(path)
        log(f"probe[{sp}] 载入 {path}")
    swap = {}
    for sp, path in (("sequence", args.swap_sequence),
                     ("smiles", args.swap_smiles)):
        swap[sp] = load_swap(path)
        log(f"swap[{sp}] 载入 {path}（模型 {sorted(swap[sp])}）")

    make_figure(args.out_dir, probe, swap)

    payload = {"probe": probe, "swap": swap,
               "probe_n_rows": {sp: probe_raw[sp]["n_rows"] for sp in probe_raw},
               "note": "swap['smiles']['A5'] 与 swap['sequence']['A5'] 是同一 "
                       "run 的重算，不是新划分，未用于对照。"}
    path = os.path.join(args.out_dir, "split_robustness.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    log(f"写出 {path}")


if __name__ == "__main__":
    main()
