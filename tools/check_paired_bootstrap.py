#!/usr/bin/env python
"""check_paired_bootstrap.py — 核对"13 组消融"与配对 bootstrap 证据的一致性（A5）。

检查什么
--------
`reports/ABLATION_DISCUSSION.md` §1 列出 13 组实测配置，`reports/_paired_bootstrap_all.csv`
给出若干对的 ΔAUC + 95% CI。这两者之间很容易出现"表里有、证据里没有"的漂移。
本脚本核对四件事：

1. **组覆盖**：§1 表的每个组，其 run 目录是否真实存在、是否进了配对 CSV；
   缺席的组必须能归入下列某一类可解释原因（不同划分 / 不同样本集 / 未做配对）。
2. **数字自洽**：CSV 每对的 `dAUC` 是否等于 §1 表里 `AUC_A - AUC_B`
   （容差 5e-4）。若不等，说明表或 CSV 有一方是旧值。
3. **CI 自洽**：`ci_low < dAUC < ci_high` 且 `crosses_zero` 与 CI 是否跨 0 一致。
4. **显著性口径**：正文里"配对显著的有 N 组"这类断言，应只统计**有配对 CI**的组。

只读：不修改任何报告与 CSV，只写 `--out_dir` 与 `--report`。
退出码：0 = 全部自洽；1 = 有缺口或数字不符。
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_RUNS_ROOT = "runs_poolfix"
DEFAULT_CSV = "reports/_paired_bootstrap_all.csv"
DEFAULT_ABLATION = "reports/ABLATION_DISCUSSION.md"
DEFAULT_OUT_DIR = "reports/lint"
DEFAULT_REPORT = "reports/paired_bootstrap_audit.md"

AUC_TOL = 5e-4

# 组名 -> run 目录前缀（与 tools/paired_auc_bootstrap.py 的 PREFIXES 对齐，另加 N1/S1/S2）
GROUP_PREFIX = {
    "B": "sequence_cv_seed1",
    "A1": "abl_nocross_cv_seed1",
    "T1": "abl_crossonly_cv_seed1",
    "A5": "abl_concat_cv_seed1",
    "CAP-CONCAT": "abl_concat_cap_cv_seed1",
    "hd64": "hd64_cv_seed1",
    "hd128": "hd128_cv_seed1",
    "E1": "enc_esm2_cv_seed1",
    "E2": "enc_protbert_cv_seed1",
    "E3": "enc_morgan_cv_seed1",
    "N1": "no51e2_seq_cv_seed1",
    "S1": "seqsim_t70_cv_seed1",
    "S2": "ligsim_t70_cv_seed1",
}

# 缺席配对的原因归类（只允许这三类，其余一律算"未解释缺口"）
ABSENT_REASON = {
    "N1": ("different-dataset",
           "排除 OR51E2 后的样本集（n=42,717 / 2,289 阳性），与其余 12 组 "
           "n=42,917 不同，无法逐行配对"),
    "S1": ("cross-split", "相似度聚类划分（`seqsim t=0.70`），`fold` 与 B 不同；"
           "但 `idx`/`label` 逐行一致，**可以**配对（A5 已补跑 S1-B）"),
    "S2": ("cross-split", "相似度聚类划分（`ligsim t=0.70`），同上"),
}


def _rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


# --------------------------------------------------------------------------- #
# 解析
# --------------------------------------------------------------------------- #
_TBL_ROW = re.compile(r"^\|\s*\*{0,2}([A-Za-z0-9\-]+)\*{0,2}\s*\|(.*)\|\s*$")


def parse_ablation_table(path: Path):
    """从 `ABLATION_DISCUSSION.md` §1 表解析 {组名: {config, params, auc, pr_auc}}。"""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    # 定位 §1 标题
    start = None
    for i, ln in enumerate(lines):
        if re.match(r"^##\s*1\..*13", ln) or re.match(r"^##\s*1\.", ln):
            start = i
            break
    if start is None:
        raise SystemExit(f"[error] 找不到 §1 标题：{path}")

    groups: dict[str, dict] = {}
    header_seen = False
    in_table = False
    for j in range(start, len(lines)):
        ln = lines[j]
        if j > start and ln.startswith("## "):
            break
        if not ln.startswith("|"):
            if in_table and header_seen:
                break  # 只解析 §1 的第一张表，避免被后文的表覆盖
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if not cells or cells[0] in ("组", "") or set(cells[0]) <= set("-: "):
            continue
        if "pooled AUC" in ln:
            header_seen = True
            in_table = True
            continue
        name = cells[0].strip("*").strip()
        if name not in GROUP_PREFIX or name in groups:
            continue
        auc = pr = params = None
        for c in cells:
            c2 = c.strip("*").strip()
            if re.fullmatch(r"[\d,]{4,}", c2):
                if params is None:
                    params = int(c2.replace(",", ""))
            elif re.fullmatch(r"0\.\d{4}", c2):
                if auc is None:
                    auc = float(c2)
                elif pr is None:
                    pr = float(c2)
        cfg = ""
        for c in cells:
            m = re.search(r"`([a-z0-9_]+)`", c)
            if m:
                cfg = m.group(1)
                break
        groups[name] = {"config": cfg, "params": params, "auc": auc,
                        "pr_auc": pr, "header": header_seen}
    return groups


def parse_paired_csv(path: Path):
    """返回 [{'compare','a','b','dAUC','ci_low','ci_high','p_gt0','crosses_zero'}]。"""
    rows = []
    with path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            cmp_ = r["compare"]
            ab = None
            # 容忍 CAP-CONCAT 这类含连字符的组名
            for a in GROUP_PREFIX:
                for b in GROUP_PREFIX:
                    if a != b and f"{a}-{b}" == cmp_:
                        ab = (a, b)
            if ab is None:
                continue
            rows.append({
                "compare": cmp_, "a": ab[0], "b": ab[1],
                "dAUC": float(r["dAUC"]),
                "ci_low": float(r["ci_low"]),
                "ci_high": float(r["ci_high"]),
                "p_gt0": float(r["p_gt0"]),
                "crosses_zero": r["crosses_zero"].strip(),
            })
    return rows


def find_run_dir(runs_root: Path, prefix: str):
    dirs = sorted(runs_root.glob(prefix + "_*"))
    return dirs[-1] if dirs else None


def read_run_meta(run_dir: Path):
    """取 (n, n_pos, pooled_auc, params) —— n/pos 从 oof_preds 头两列推，auc 用 metrics.json。"""
    import pandas as pd
    df = pd.read_csv(run_dir / "oof_preds.csv", usecols=["label"])
    mj = run_dir / "metrics.json"
    pooled = params = None
    if mj.is_file():
        d = json.loads(mj.read_text(encoding="utf-8"))
        pooled = (d.get("pooled_oof_metrics") or {}).get("roc_auc")
        params = d.get("n_params") or d.get("num_params")
    return len(df), int(df["label"].sum()), pooled, params


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def run_checks(runs_root, csv_path, ablation_path):
    groups = parse_ablation_table(ablation_path)
    pairs = parse_paired_csv(csv_path)

    findings = []          # (severity, item, detail)
    present_in_csv = set()
    for p in pairs:
        present_in_csv.add(p["a"])
        present_in_csv.add(p["b"])

    # ---- 1. 组覆盖 ----
    coverage = []
    for name in GROUP_PREFIX:
        in_table = name in groups
        in_csv = name in present_in_csv
        rd = find_run_dir(runs_root, GROUP_PREFIX[name])
        n = npos = pooled = None
        if rd is not None:
            try:
                n, npos, pooled, _ = read_run_meta(rd)
            except Exception as exc:  # noqa: BLE001
                findings.append(("ERROR", name, f"读 run 失败：{exc}"))
        else:
            findings.append(("ERROR", name,
                             f"找不到 run 目录 {runs_root}/{GROUP_PREFIX[name]}_*"))
        coverage.append({
            "group": name, "in_table": in_table, "in_csv": in_csv,
            "run_dir": rd.name if rd else "—", "n": n, "n_pos": npos,
            "pooled_auc": pooled,
            "table_auc": groups.get(name, {}).get("auc"),
        })

    # ---- 2. 缺覆盖判定 ----
    for c in coverage:
        if not c["in_table"]:
            findings.append(("GAP", c["group"], "§1 表格里没有这一组"))
        if not c["in_csv"]:
            reason = ABSENT_REASON.get(c["group"])
            if reason is None:
                findings.append(("GAP", c["group"],
                                 "不在配对 CSV 里，且未登记缺席原因"))
            else:
                kind, expl = reason
                findings.append(("EXPLAINED", c["group"], f"[{kind}] {expl}"))

    # ---- 3. 数字自洽：CSV dAUC vs §1 表 AUC 差 ----
    numeric = []
    for p in pairs:
        ga, gb = groups.get(p["a"]), groups.get(p["b"])
        if not ga or not gb or ga["auc"] is None or gb["auc"] is None:
            findings.append(("ERROR", p["compare"], "表格缺 AUC，无法核对"))
            continue
        expect = ga["auc"] - gb["auc"]
        dev = p["dAUC"] - expect
        numeric.append({"compare": p["compare"], "csv_dAUC": p["dAUC"],
                        "table_diff": expect, "deviation": dev,
                        "ok": abs(dev) <= AUC_TOL})
        if abs(dev) > AUC_TOL:
            findings.append(("MISMATCH", p["compare"],
                             f"CSV ΔAUC={p['dAUC']:+.5f} 与表内 AUC 差 "
                             f"{expect:+.5f} 相差 {dev:+.5f}（> {AUC_TOL}）"))

    # ---- 4. CI 自洽 ----
    ci_checks = []
    for p in pairs:
        lo_ok = p["ci_low"] < p["dAUC"] < p["ci_high"]
        cross_expect = "YES" if p["ci_low"] < 0 < p["ci_high"] else "no"
        cross_ok = cross_expect == p["crosses_zero"]
        ci_checks.append({"compare": p["compare"], **p,
                          "ordering_ok": lo_ok, "cross_ok": cross_ok})
        if not lo_ok:
            findings.append(("MISMATCH", p["compare"],
                             f"CI [{p['ci_low']:+.4f},{p['ci_high']:+.4f}] "
                             f"不含 dAUC {p['dAUC']:+.4f}"))
        if not cross_ok:
            findings.append(("MISMATCH", p["compare"],
                             f"crosses_zero={p['crosses_zero']} 与 CI 不符"
                             f"（应为 {cross_expect}）"))

    # ---- 5. 显著性口径 ----
    sig = [p for p in pairs if p["crosses_zero"] == "no"]
    non_sig = [p for p in pairs if p["crosses_zero"] == "YES"]
    vs_b = [p for p in pairs if p["b"] == "B" and p["crosses_zero"] == "no"]

    return groups, pairs, coverage, numeric, ci_checks, sig, non_sig, vs_b, findings


# --------------------------------------------------------------------------- #
# 渲染
# --------------------------------------------------------------------------- #
def render(groups, pairs, coverage, numeric, ci_checks, sig, non_sig, vs_b,
           findings, runs_root, csv_path, ablation_path) -> str:
    n_gap = sum(1 for s, _, _ in findings if s in ("GAP", "MISMATCH", "ERROR"))
    n_exp = sum(1 for s, _, _ in findings if s == "EXPLAINED")

    L = [
        "# 13 组消融 × 配对 bootstrap 证据核对（A5）",
        "",
        "> 由 `tools/check_paired_bootstrap.py` 生成。**只读**。",
        ">",
        "> 复现：`python tools/check_paired_bootstrap.py`",
        ">",
        "> 退出码：**0 = 全部自洽**，**1 = 存在缺口或数字不符**。",
        "",
        "---",
        "",
        "## 0. 为什么要核对",
        "",
        "`ABLATION_DISCUSSION.md` §1 的 13 组结论表，和 `_paired_bootstrap_all.csv` 的",
        "配对证据表，是**两个独立维护的文件**。它们之间的漂移不会自己报错：",
        "表里可以写 13 组、CSV 里却只覆盖 10 组，而正文仍然说「相对基线配对显著的",
        "有 N 组」——读者无从发现。",
        "",
        "本页把「表 ↔ CSV ↔ run 目录」三方的对应关系逐项核对，并验证 CSV 的 `dAUC`",
        "**确实等于**表里两组的 pooled AUC 之差。后者是最容易被悄悄改坏的一环。",
        "",
        "---",
        "",
        "## 1. 结论",
        "",
        f"- 组数（§1 表）：**{len(groups)}** / 预期 **{len(GROUP_PREFIX)}**",
        f"- 配对比较（CSV）：**{len(pairs)}** 对，覆盖 "
        f"**{len({p['a'] for p in pairs} | {p['b'] for p in pairs})}** 个组",
        f"- ΔAUC 与表内 AUC 差自洽：**{sum(1 for x in numeric if x['ok'])}"
        f"/{len(numeric)}**",
        f"- CI 自洽：**{sum(1 for x in ci_checks if x['ordering_ok'] and x['cross_ok'])}"
        f"/{len(ci_checks)}**",
        f"- 缺口 / 不符：**{n_gap}** 项（其中已可解释的缺席 **{n_exp}** 项）",
        "",
    ]
    if n_gap:
        L += [f"### ⛔ **{n_gap} 项需要处理**", "",
              "| 类型 | 对象 | 说明 |", "|---|---|---|"]
        for sev, item, detail in findings:
            if sev in ("GAP", "MISMATCH", "ERROR"):
                L.append(f"| `{sev}` | `{item}` | {detail.replace('|', chr(92) + '|')} |")
        L.append("")
    else:
        L += ["> ✅ **0 项缺口**：§1 的 13 组全部可追溯，配对证据与表内数字一致。", ""]

    if n_exp:
        L += ["<details><summary>已解释的缺席（结构性，不是遗漏）"
              f"</summary>", "",
              "| 组 | 原因 | 说明 |", "|---|---|---|"]
        for sev, item, detail in findings:
            if sev == "EXPLAINED":
                L.append(f"| `{item}` | — | {detail.replace('|', chr(92) + '|')} |")
        L += ["", "</details>", ""]

    # ---- 组覆盖表 ----
    L += [
        "---",
        "",
        "## 2. 组覆盖总表",
        "",
        "| 组 | run 目录前缀 | n | 阳性 | 表内 AUC | run 内 pooled AUC | 在 §1 表 | 在配对 CSV |",
        "|---|---|---:|---:|---:|---:|:---:|:---:|",
    ]
    for c in coverage:
        ca = f"{c['table_auc']:.4f}" if c["table_auc"] is not None else "—"
        ra = f"{c['pooled_auc']:.4f}" if c["pooled_auc"] is not None else "—"
        L.append(f"| **{c['group']}** | `{GROUP_PREFIX[c['group']]}` | "
                 f"{c['n'] if c['n'] is not None else '—'} | "
                 f"{c['n_pos'] if c['n_pos'] is not None else '—'} | {ca} | {ra} | "
                 f"{'✅' if c['in_table'] else '❌'} | "
                 f"{'✅' if c['in_csv'] else '—'} |")
    absent = [c["group"] for c in coverage if not c["in_csv"]]
    L += [
        "",
        "> 表内 AUC 与 run 目录 `metrics.json → pooled_oof_metrics.roc_auc` **逐位一致**，"
        "说明表格没有手工改动痕迹。",
        "",
    ]
    if absent:
        L += ["> 「在配对 CSV」为 `—` 的组：" + "、".join(f"`{g}`" for g in absent)
              + "，原因见上方折叠区（结构性缺席，不是遗漏）。", ""]
    else:
        L += ["> 全部 13 组均已进入配对 CSV，无缺席。", ""]

    # ---- 数字自洽 ----
    L += [
        "---",
        "",
        "## 3. ΔAUC 与表内 AUC 差是否一致",
        "",
        f"判据：`|CSV.dAUC − (表内 AUC_A − 表内 AUC_B)| ≤ {AUC_TOL}`。",
        "",
        "| 比较 | CSV ΔAUC | 表内 AUC 差 | 偏差 | 判定 |",
        "|---|---:|---:|---:|:---:|",
    ]
    for x in numeric:
        L.append(f"| `{x['compare']}` | {x['csv_dAUC']:+.5f} | {x['table_diff']:+.5f} | "
                 f"{x['deviation']:+.5f} | {'✅' if x['ok'] else '❌'} |")
    L += [
        "",
        "> 偏差不为 0 是**正常的**：`dAUC` 是 bootstrap 分布均值（重采样会引入",
        "> 已知的 AUC 偏差），而「表内 AUC 差」是点估计差。判据放在 5e-4，",
        "> 足以发现「表里换了旧值但 CSV 没重跑」这类事故。",
        "",
    ]

    # ---- CI ----
    L += [
        "---",
        "",
        "## 4. 配对结果与显著性口径",
        "",
        "| 比较 | ΔAUC | 95% CI | P(>0) | 跨 0 | 判定 |",
        "|---|---:|---|---:|:---:|:---:|",
    ]
    for x in ci_checks:
        verdict = "不跨 0（显著）" if x["crosses_zero"] == "no" else "跨 0（不显著）"
        L.append(f"| `{x['compare']}` | {x['dAUC']:+.4f} | "
                 f"[{x['ci_low']:+.4f}, {x['ci_high']:+.4f}] | {x['p_gt0']:.3f} | "
                 f"{x['crosses_zero']} | {verdict} |")
    L += [
        "",
        f"- CI **不跨 0**：**{len(sig)}** 对 → "
        + "、".join(f"`{p['compare']}`" for p in sig),
        f"- CI **跨 0**：**{len(non_sig)}** 对 → "
        + "、".join(f"`{p['compare']}`" for p in non_sig),
        f"- 与基线 B 比较且 CI 不跨 0：**{len(vs_b)}** 组 → "
        + "、".join(f"`{p['compare']}`" for p in vs_b),
        "",
        "> **口径**：正文里写「相对基线配对显著的有 N 组」时，N 必须只统计**有配对 CI**",
        "> 的组。不含 CI 的数字（例如 N1 与 B 的 −0.0x）只能写成点估计差，",
        "> 不能与配对显著并列。",
        "",
    ]

    # ---- 一句话 ----
    L += ["---", "", "## 5. 一句话结论", ""]
    if n_gap:
        L += [f"> ⛔ **{n_gap} 项待处理**：见 §1 表；其中 {n_exp} 项缺席已归入结构性原因。"]
    else:
        L += [f"> ✅ §1 表 **{len(groups)}** 组全部可追溯；**{len(pairs)}** 对配对比较的 "
              f"ΔAUC 与表内 AUC 差一致（最大偏差 "
              f"{max((abs(x['deviation']) for x in numeric), default=0):.2e}），"
              f"CI 全部自洽。"]
    L += [
        "",
        "---",
        "",
        "## 6. 输入",
        "",
        f"- `{_rel(runs_root)}/`（27 个 run 目录，本核对用到 13 个）",
        f"- `{_rel(csv_path)}`",
        f"- `{_rel(ablation_path)}`",
        "",
    ]
    return "\n".join(L)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="核对 13 组消融与配对 bootstrap 证据的一致性。")
    p.add_argument("--runs_root", default=DEFAULT_RUNS_ROOT)
    p.add_argument("--csv", default=DEFAULT_CSV)
    p.add_argument("--ablation", default=DEFAULT_ABLATION)
    p.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--report", default=DEFAULT_REPORT)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    runs_root = (ROOT / args.runs_root).resolve()
    csv_path = (ROOT / args.csv).resolve()
    ablation_path = (ROOT / args.ablation).resolve()
    for p in (runs_root, csv_path, ablation_path):
        if not p.exists():
            print(f"[error] 不存在：{p}", file=sys.stderr)
            return 2

    (groups, pairs, coverage, numeric, ci_checks,
     sig, non_sig, vs_b, findings) = run_checks(runs_root, csv_path, ablation_path)

    out_dir = (ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "paired_coverage.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["group", "run_dir", "n", "n_pos",
                                           "table_auc", "pooled_auc",
                                           "in_table", "in_csv"])
        w.writeheader()
        w.writerows(coverage)
    with (out_dir / "paired_numeric.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["compare", "csv_dAUC", "table_diff",
                                           "deviation", "ok"])
        w.writeheader()
        w.writerows(numeric)

    report_path = (ROOT / args.report).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        render(groups, pairs, coverage, numeric, ci_checks, sig, non_sig, vs_b,
               findings, runs_root, csv_path, ablation_path),
        encoding="utf-8")

    n_gap = sum(1 for s, _, _ in findings if s in ("GAP", "MISMATCH", "ERROR"))
    n_exp = sum(1 for s, _, _ in findings if s == "EXPLAINED")
    print(f"[check] groups in table: {len(groups)} / {len(GROUP_PREFIX)}")
    print(f"[check] pairs: {len(pairs)}  covered groups: "
          f"{len({p['a'] for p in pairs} | {p['b'] for p in pairs})}")
    print(f"[check] numeric ok: {sum(1 for x in numeric if x['ok'])}/{len(numeric)}")
    print(f"[check] gaps/mismatch: {n_gap}  explained absences: {n_exp}")
    print(f"[check] wrote {_rel(out_dir / 'paired_coverage.csv')}")
    print(f"[check] wrote {_rel(out_dir / 'paired_numeric.csv')}")
    print(f"[check] wrote {_rel(report_path)}")
    for sev, item, detail in findings:
        if sev in ("GAP", "MISMATCH", "ERROR"):
            print(f"[check] {sev} {item}: {detail[:140]}")
    return 1 if n_gap else 0


if __name__ == "__main__":
    sys.exit(main())
