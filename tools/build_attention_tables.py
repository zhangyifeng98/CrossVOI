"""Build reports/attention_main_figure/tables.md from the CSVs written by
attention_main_figure.py and sequence_vs_profile_similarity.py.

Read-only: only reads reports/attention_main_figure/**, writes tables.md.
"""
from __future__ import annotations

import os

import pandas as pd

R = "reports/attention_main_figure"
SPLITS = ("random", "sequence", "smiles")
OUT = os.path.join(R, "tables.md")

lines: list[str] = []


def w(s: str = "") -> None:
    lines.append(s)


def fmt(v, nd: int = 4) -> str:
    if isinstance(v, str):
        return v
    if v is None:
        return "—"
    if isinstance(v, (int,)) or type(v).__name__.startswith("int"):
        return str(int(v))
    v = float(v)
    if v == 0.0:
        return "0"
    if abs(v) < 1e-5:
        return f"{v:.2e}"
    if float(v).is_integer():
        return str(int(v))
    return f"{v:.{nd}f}"


def md(df: pd.DataFrame, nd: int = 4) -> None:
    cols = list(df.columns)
    w("| " + " | ".join(cols) + " |")
    w("|" + "|".join(["---"] * len(cols)) + "|")
    for _, row in df.iterrows():
        w("| " + " | ".join(fmt(row[c], nd) for c in cols) + " |")
    w("")


def frame(rows, cols):
    return pd.DataFrame(rows, columns=cols)


# ---------------------------------------------------------------- header
w("# 表格附录：B1–B5 全部数值")
w("")
w("> 由 `reports/attention_main_figure/{random,sequence,smiles}/*.csv`、")
w("> `reports/attention_main_figure/b5_sequence_vs_profile/*.csv` 直接导出；")
w("> 生成脚本 `tools/build_attention_tables.py`。")
w(">")
w("> 统计单位 = **检查点**（25 = 5 seeds × 5 folds）。band / SD = 25 个检查点间 SD；")
w("> CI = 95% bootstrap（`n_boot = 2000`）。真正的独立单位是 **5 个 seed**，所有 CI 因此偏窄。")
w(">")
w("> 位置桶为长度归一化的相对位置（1 = N 端），**不对应任何残基编号**。")
w("")

# ---------------------------------------------------------------- 1 profile
prof = {}
for s in SPLITS:
    a = pd.read_csv(f"{R}/{s}/fig1_plot_data.csv")
    b = pd.read_csv(f"{R}/{s}/fig2_profile_vs_prior.csv")
    m = b[["bin", "raw_mean", "raw_sd", "prior_mean"]].copy()
    m["seed_mean"] = a["mean"].values
    m["seed_sd"] = a["sd"].values
    prof[s] = m

w("## 1. 位置谱（`fig1_plot_data.csv` + `fig2_profile_vs_prior.csv`）")
w("")
w("`raw_mean` = 25 个检查点门控平均后的 20 维位置谱；`raw_sd` = 25 个检查点间 SD；")
w("`prior_mean` = 位置先验（同一检查点内对全体蛋白平均，再对检查点平均）。")
w("三个划分的逐桶和分别为 1.0000 / 1.0000 / 1.0000（CSV 保留 6 位小数，原始浮点和为 1）。")
w("")
rows = []
for i in range(20):
    r = {"bin": int(prof["random"].loc[i, "bin"])}
    for s in SPLITS:
        r[f"{s}_mean"] = prof[s].loc[i, "raw_mean"]
        r[f"{s}_sd"] = prof[s].loc[i, "raw_sd"]
    for s in SPLITS:
        r[f"prior_{s}"] = prof[s].loc[i, "prior_mean"]
    rows.append(r)
md(frame(rows, list(rows[0].keys())))

w("**极值**：")
w("")
rows = []
for s in SPLITS:
    d = prof[s]
    imax = d["raw_mean"].idxmax()
    imin = d["raw_mean"].idxmin()
    rows.append(
        {
            "split": s,
            "argmax_bin": int(d.loc[imax, "bin"]),
            "max_mean": d.loc[imax, "raw_mean"],
            "argmin_bin": int(d.loc[imin, "bin"]),
            "min_mean": d.loc[imin, "raw_mean"],
            "sd_min": d["raw_sd"].min(),
            "sd_max": d["raw_sd"].max(),
            "sum": d["raw_mean"].sum(),
        }
    )
md(frame(rows, list(rows[0].keys())))

# ------------------------------------------------ 2 per-seed curves endpoint
w("## 2. 逐 seed 曲线（`fig1_plot_data.csv` 的 `seed1..seed5` 列）")
w("")
w("每个 seed 的值 = 该 seed 下 5 个折（同权重初始化）的检查点平均。**这些不是独立重复**。")
w("")
for s in SPLITS:
    a = pd.read_csv(f"{R}/{s}/fig1_plot_data.csv")
    d = a[["bin", "seed1", "seed2", "seed3", "seed4", "seed5"]].copy()
    w(f"**{s}**")
    w("")
    md(d)
    w("")

# ------------------------------------------------------ 3 segment mass/ratio
w("## 3. 段质量与段比值（`fig1_segment_mass.csv` / `fig1_segment_ratio.csv`）")
w("")
w("段定义：N = 桶 1–3，M = 桶 9–12，C = 桶 18–20（1-based，共 20 桶）。")
w("")
rows = []
for s in SPLITS:
    d = pd.read_csv(f"{R}/{s}/fig1_segment_mass.csv")
    r = {"split": s}
    for _, x in d.iterrows():
        r[f"{x['segment']}_mass"] = x["mass"]
        r[f"{x['segment']}_lo"] = x["ci_lo"]
        r[f"{x['segment']}_hi"] = x["ci_hi"]
    rows.append(r)
md(frame(rows, list(rows[0].keys())))

rows = []
for s in SPLITS:
    d = pd.read_csv(f"{R}/{s}/fig1_segment_ratio.csv")
    r = {"split": s}
    for _, x in d.iterrows():
        k = str(x["contrast"])
        r[f"{k}"] = x["ratio"]
        r[f"{k}_lo"] = x["ci_lo"]
        r[f"{k}_hi"] = x["ci_hi"]
        r[f"{k}_ci_crosses_1"] = x["ci_crosses_1"]
    rows.append(r)
md(frame(rows, list(rows[0].keys())))

w("**先验自身的段质量**（`fig2_profile_vs_prior.csv` 的 `prior_mean` 分段求和）——")
w("用于对照：raw 曲线的段比值有多大部分只是先验形状。")
w("")
rows = []
for s in SPLITS:
    d = pd.read_csv(f"{R}/{s}/fig2_profile_vs_prior.csv")
    p = d["prior_mean"]
    N = p.iloc[0:3].sum()
    M = p.iloc[8:12].sum()
    C = p.iloc[17:20].sum()
    rows.append(
        {
            "split": s,
            "prior_N": N,
            "prior_M": M,
            "prior_C": C,
            "prior_C/N": C / N,
            "prior_C/M": C / M,
            "prior_N/M": N / M,
        }
    )
md(frame(rows, list(rows[0].keys())))

# -------------------------------------------------- 4 reproducibility tables
w("## 4. 复现性（`fig2_reproducibility.csv`）")
w("")
w("`position_prior (across seeds)` 的单位是 10 个 seed 对；其余的单位是蛋白数（1,205）。")
w("`raw` = 未扣先验的位置谱；`prior-subtracted` = 每个蛋白减掉同一检查点的先验后再算跨检查点相关。")
w("")
rows = []
for s in SPLITS:
    d = pd.read_csv(f"{R}/{s}/fig2_reproducibility.csv")
    r = {"split": s}
    for _, x in d.iterrows():
        key = {
            "position_prior (across seeds)": "prior",
            "raw cross-seed r (per protein)": "raw",
            "prior-subtracted cross-seed r": "resid",
        }[x["quantity"]]
        r[f"{key}_r"] = x["r"]
        r[f"{key}_lo"] = x["ci_lo"]
        r[f"{key}_hi"] = x["ci_hi"]
        r[f"{key}_n"] = int(x["n_unit"])
    r["drop_fraction"] = 1 - r["resid_r"] / r["raw_r"]
    rows.append(r)
md(frame(rows, list(rows[0].keys())))
w("`drop_fraction = 1 − resid_r / raw_r`，即 raw 复现性中被位置先验贡献掉的比例（REPORT §4.2 报的是这个数的正号）。")
w("")

# ------------------------------------------------------ 5 sensitivity
w("## 5. 折平均敏感性（`fig2_reproducibility_sensitivity.csv`）")
w("")
w("`random` / `smiles` 下大量蛋白出现在同一 seed 的多个折上；按 seed 做折平均会消掉折间噪声、抬高跨 seed 相关。")
w("仅取\"只出现在单折\"的蛋白可得到无偏子集（n = 256）。`sequence` 下全部蛋白都是单折，两个子集相同。")
w("")
rows = []
for s in SPLITS:
    d = pd.read_csv(f"{R}/{s}/fig2_reproducibility_sensitivity.csv")
    for _, x in d.iterrows():
        rows.append(
            {
                "split": s,
                "subset": x["subset"],
                "n_protein": int(x["n_protein"]),
                "raw_r": x["raw_r"],
                "resid_r": x["residual_r"],
            }
        )
md(frame(rows, list(rows[0].keys())))

# ------------------------------------------- 6 residual segments + rel change
w("## 6. 段残差（`fig2_residual_segments.csv`）")
w("")
w("**关键前提**：先验 = 全体蛋白的均值，聚合谱也是全体蛋白的均值，因此每桶残差恒等于 0（`residual_mass_mean` 列只剩浮点残差 1e-16~1e-10）。")
w("有信息量的只有 `sd_across_protein`（个体差异有多大）与 `frac_positive`（多少比例的蛋白残差为正）。")
w("")
rows = []
for s in SPLITS:
    d = pd.read_csv(f"{R}/{s}/fig2_residual_segments.csv")
    for _, x in d.iterrows():
        rows.append(
            {
                "split": s,
                "segment": x["segment"],
                "residual_mass_mean": x["residual_mass_mean"],
                "ci_lo": x["ci_lo"],
                "ci_hi": x["ci_hi"],
                "sd_across_protein": x["sd_across_protein"],
                "frac_positive": x["frac_positive"],
                "frac_lo": x["frac_ci_lo"],
                "frac_hi": x["frac_ci_hi"],
                "n_protein": int(x["n_protein"]),
            }
        )
md(frame(rows, list(rows[0].keys())))

w("`fig2_residual_relative_change.csv`：相对变化 = 段残差 / 先验段质量。")
w("")
rows = []
for s in SPLITS:
    d = pd.read_csv(f"{R}/{s}/fig2_residual_relative_change.csv")
    for _, x in d.iterrows():
        rows.append(
            {
                "split": s,
                "segment": x["segment"],
                "relative_change": x["relative_change"],
                "ci_lo": x["ci_lo"],
                "ci_hi": x["ci_hi"],
                "ci_crosses_0": x["ci_crosses_0"],
            }
        )
md(frame(rows, list(rows[0].keys())))

# ------------------------------------------------------------- 7 B5
w("## 7. B5：序列相似度 vs 残差谱相似度")
w("")
w("每划分从 1,205 个蛋白中随机抽 200,000 个无自配对。")
w("`p` 与 `z` 来自**蛋白标签置换**（B = 1000），不是配对数置换——配对之间高度不独立，按配对数算会严重高估显著性。")
w("")
path = f"{R}/b5_sequence_vs_profile/sequence_vs_profile.csv"
if os.path.exists(path):
    d = pd.read_csv(path)
    md(d, nd=6)
    w("偏相关列名为 `partial|d_len` 和 `partial|d_len+d_nvoc`（分别控制 |Δ序列长度| 与再加 |Δ词表规模|）。")
    w("`spearman_raw` 的 raw 指“**未控制协变量**”，不是“用 raw 谱”；谱相似度始终用的是**扣先验后的残差谱**。")
    w("序列相似度 = 3-mer 组成向量余弦；谱相似度 = 20 维残差谱余弦。")
    w("")

w("**置换零分布诊断**（`sequence_vs_profile.json`）")
w("")
import json

j = json.load(open(f"{R}/b5_sequence_vs_profile/sequence_vs_profile.json", encoding="utf-8"))
rows = []
for s, r in j["results"].items():
    rows.append(
        {
            "split": s,
            "n_protein": r["n_protein"],
            "n_pairs": r["n_pairs_used"],
            "n_perm": r["n_perm"],
            "null_mean": r["null_raw_mean"],
            "null_sd": r["null_raw_sd"],
            "null_q97.5": r["null_raw_q975"],
            "null_absmax": r["null_raw_max_abs"],
            "spearman_seq_vs_len": r["spearman_seq_vs_len"],
            "spearman_spec_vs_len": r["spearman_spec_vs_len"],
        }
    )
md(frame(rows, list(rows[0].keys())))
w("`spearman_seq_vs_len` / `spearman_spec_vs_len` < 0 ⇒ 两个相似度指标都与长度负相关，所以偏相关列（控制 |Δ长度|）比 raw 列低约 0.005。")
w("")

w("## 8. 生成脚本")
w("")
w("```bash")
w("cd <project-root>   # 包含 train.py 的目录")
w("python tools/build_attention_tables.py")
w("```")
w("")

os.makedirs(R, exist_ok=True)
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
print(f"[ok] {OUT} ({len(lines)} lines)")
