#!/usr/bin/env python
"""lint_reports.py — 反向检查 `reports/**/*.md` 里有没有"裸奔"的作废数字/路径。

背景
----
本项目的报告里存在两代产物：

* **旧（作废）**：pre-poolfix 的 checkpoint、`extracted_attention/` 分片、
  `attention_weights/*.csv`、旧 SNR 窗口级口径 `10.0x -> 2.5x`、旧的
  across-seed 边际值 `+0.0767 / +0.0555 / +0.0259 / +0.2572`。
  这些**可以出现在报告里**（作为讨论、修订说明、作废清单），但必须**带作废标注**。
* **新（有效）**：`*_poolfix*` 产物。

人工 grep 已经漏过一次（旧的 `+0.0767` 被当成有效值引用进正文）。
这个脚本把那次人工检查固化成可重复执行的规则，用来做 CI 式自查。

判据
----
对每条命中：

1. 若所在文件位于豁免目录（默认 `reports/_DEPRECATED_prepoolfix/`，整个目录
   本身即隔离区），跳过 —— 但计入"豁免"统计，**不静默丢弃**。
2. 若命中行本身被删除线 `~~...~~` 包裹，视为已标注（这是报告里表示"此值已废弃"
   的通行写法）。
3. 否则检查**上下文窗口**（本行 ± `--context_lines` 行，默认 3）是否含作废标注词。
   有 -> 通过；无 -> **违规**。

退出码
------
0 = 无违规；1 = 有违规（可直接塞进 CI）。

本脚本**只读**：不修改 `reports/` 里的任何文件，只写 `--out_dir` 与 `--report`。
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_REPORTS_ROOT = "reports"
DEFAULT_OUT_DIR = "reports/lint"
DEFAULT_REPORT = "reports/lint_reports.md"
DEFAULT_EXEMPT_DIRS = "reports/_DEPRECATED_prepoolfix"
DEFAULT_CONTEXT_LINES = 3


# --------------------------------------------------------------------------- #
# 作废标注词
# --------------------------------------------------------------------------- #
# 只要上下文窗口里出现下列任一串，就认为该处**已经**声明了"这是旧值/不可用"。
# 刻意收得较窄：宁可漏放行（报出来让人确认），也不要自动放行真正的裸值。
DEPRECATION_MARKERS = (
    # 中文
    "作废", "废弃", "已隔离", "隔离区",
    "禁止引用", "不可引用", "不得引用", "不要引用", "不进论文",
    "旧版", "旧值", "旧口径", "旧分片", "旧 bug", "旧bug",
    "错误口径", "压窄", "修订", "历史值", "仅备查",
    # 英文
    "DEPRECATED", "deprecated", "obsolete", "retired", "superseded",
    "retract", "do not cite", "not citable",
    # 明确的旧版本标识
    "pre-poolfix", "prepoolfix", "buggy",
)
_MARKER_RE = re.compile("|".join(re.escape(m) for m in DEPRECATION_MARKERS),
                        re.IGNORECASE)

# 裸「旧」本身不算标注词（太宽），但它后面紧跟反引号/括号时几乎总是「旧路径」
# 这类明确的作废标注，例如：另：旧 `reports/attn_3splits_.../`
_LEGACY_PREFIX_RE = re.compile(r"旧\s*[`「『（(]", re.IGNORECASE)

# 删除线：报告里用来标"此值已废弃"
_STRIKE_RE = re.compile(r"~~.+?~~")


# --------------------------------------------------------------------------- #
# 规则
# --------------------------------------------------------------------------- #
class Rule:
    """一条检查规则。

    Parameters
    ----------
    name
        规则短名，进报告与 CSV。
    pattern
        触发作废嫌疑的正则。
    description
        人类可读说明，告诉读者"为什么这是旧的、该换成什么"。
    requires
        可选的"语境必需"正则。只有上下文同时满足它时才真正命中 —— 用来压掉
        纯数字规则在无关表格里的假阳性（例如 `+0.0259` 也是 ARI 表的合法列值）。
    """

    def __init__(self, name, pattern, description, requires=None):
        self.name = name
        self.regex = re.compile(pattern, re.IGNORECASE)
        self.description = description
        self.requires = re.compile(requires, re.IGNORECASE) if requires else None


RULES = [
    Rule(
        "legacy-shard-path",
        r"extracted_attention/",
        "裸 `extracted_attention/` 是 pre-poolfix 分片目录；有效产物一律是 "
        "`extracted_attention_poolfix*/`。",
    ),
    Rule(
        "legacy-report-dir",
        r"attn_3splits_",
        "`reports/attn_3splits_*` 是旧的注意力汇总目录；有效版本是 "
        "`attn_*poolfix*` / `attention_scales/`。",
    ),
    Rule(
        "legacy-attn-csv",
        r"\b(?:align_|aligncut_|orgin_fold)\w*",
        "`align_*` / `aligncut_*` / `orgin_fold*` 属于 `attention_weights/*.csv`，"
        "生成脚本已不在仓库内，锚点方式无法复核。",
    ),
    Rule(
        "legacy-margin-value",
        r"\+0\.(?:0767|0555|0259|2572)\b",
        "旧的 across-seed 边际值（`+0.0767/+0.0555/+0.0259/+0.2572`）；"
        "poolfix 口径下 `sequence` 划分应为 `+0.1181 / +0.2764`。",
        requires=r"across[-_ ]?seed|置换零假设|null p99|reproducib|复现性|"
                 r"ligand_cross|protein_self|超 null",
    ),
    Rule(
        "legacy-snr-window",
        r"10\.0?\s*[x×]\s*(?:->|→|to)\s*2\.5\s*[x×]?",
        "`10.0x -> 2.5x` 是旧的**窗口级** SNR 口径（零分布被压窄 4.5 倍）；"
        "修正后为 `2.28x -> 0.51x`。注意逐样本口径的 `10.0x` 本身是有效的。",
    ),
]


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def _rel(path: Path) -> str:
    """仓库相对路径；落在仓库外则原样返回。"""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def collect_markdown(reports_root: Path, exempt_dirs: list[Path]):
    """返回 (待扫文件, 豁免文件) 两个列表。"""
    scanned, exempt = [], []
    for path in sorted(reports_root.rglob("*.md")):
        rp = path.resolve()
        if any(rp == d.resolve() or d.resolve() in rp.parents for d in exempt_dirs):
            exempt.append(path)
        else:
            scanned.append(path)
    return scanned, exempt


def build_context(lines: list[str], lineno: int, window: int) -> str:
    """取 `lineno`（1-based）前后 `window` 行的拼接文本。"""
    lo = max(0, lineno - 1 - window)
    hi = min(len(lines), lineno + window)
    return "\n".join(lines[lo:hi])


def is_struck(line: str, match_text: str) -> bool:
    """判断命中片段是否落在 `~~...~~` 删除线内部。"""
    for m in _STRIKE_RE.finditer(line):
        if match_text in m.group(0):
            return True
    return False


def scan_file(path: Path, context_lines: int) -> list[dict]:
    """扫一个文件，返回每条命中的记录（含 status）。"""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [{
            "rule": "read-error",
            "file": _rel(path),
            "line": 0,
            "status": "error",
            "snippet": str(exc)[:160],
            "description": "文件读不了，无法检查",
        }]

    lines = text.splitlines()
    out: list[dict] = []
    for lineno, line in enumerate(lines, 1):
        if line.lstrip().startswith("```"):
            continue  # 代码块内的示例不做正文检查
        for rule in RULES:
            m = rule.regex.search(line)
            if not m:
                continue
            ctx = build_context(lines, lineno, context_lines)
            if rule.requires and not rule.requires.search(ctx):
                continue
            if is_struck(line, m.group(0)):
                status = "marked"
            elif _MARKER_RE.search(ctx) or _LEGACY_PREFIX_RE.search(ctx):
                status = "marked"
            else:
                status = "violation"
            out.append({
                "rule": rule.name,
                "file": _rel(path),
                "line": lineno,
                "status": status,
                "snippet": line.strip()[:200],
                "description": rule.description,
            })
    return out


# --------------------------------------------------------------------------- #
# 渲染
# --------------------------------------------------------------------------- #
def render(findings: list[dict], scanned: list[Path], exempt: list[Path],
           context_lines: int) -> str:
    violations = [f for f in findings if f["status"] == "violation"]
    marked = [f for f in findings if f["status"] == "marked"]
    errors = [f for f in findings if f["status"] == "error"]

    L: list[str] = [
        "# 报告作废数字自查（A4）",
        "",
        "> 由 `tools/lint_reports.py` 生成。**只读**：只读 `reports/**/*.md`，",
        "> 只写本页与 `reports/lint/findings.csv`。不做任何文本改写。",
        ">",
        f"> 复现：`python tools/lint_reports.py`",
        ">",
        "> 退出码：**0 = 无违规**，**1 = 有违规**（可直接用于 CI）。",
        "",
        "---",
        "",
        "## 0. 为什么需要这一页",
        "",
        "报告里允许出现旧值，但**必须带作废标注**——否则下一个人（或论文写作时的",
        "自己）会把它当成有效值引用。这件事已经靠人工 grep 漏过一次：旧的边际值",
        "`+0.0767` 曾被当成 poolfix 口径写进正文。",
        "",
        "本页把那次人工检查固化成 5 条可重复执行的规则。它检查的是**标注有没有到位**，",
        "不检查数值是否正确——数值正确性由 `cv_report.py` / `f1_audit.py` 等各自的",
        "对账脚本负责。",
        "",
        "---",
        "",
        "## 1. 规则清单",
        "",
        "| # | 规则 | 触发模式 | 为什么算作废 |",
        "|---:|---|---|---|",
    ]
    for i, rule in enumerate(RULES, 1):
        pat = rule.regex.pattern.replace("|", "\\|")
        desc = rule.description.replace("|", "\\|")
        L.append(f"| {i} | `{rule.name}` | `{pat}` | {desc} |")
    L += [
        "",
        f"> 上下文窗口：命中行 **±{context_lines} 行**。窗口内出现下列任一标注词即放行：",
        "> " + "、".join(f"`{m}`" for m in DEPRECATION_MARKERS[:16]) + " …（共 "
        f"{len(DEPRECATION_MARKERS)} 个）。",
        "",
        "---",
        "",
        "## 2. 结论",
        "",
        f"- 扫描文件：**{len(scanned)}** 个（`reports/**/*.md`，排除豁免目录）",
        f"- 豁免文件：**{len(exempt)}** 个（目录本身即隔离区，见 §4）",
        f"- 命中总数：**{len(findings)}** 条 = 已标注 **{len(marked)}** + 违规 "
        f"**{len(violations)}**"
        + (f" + 读取错误 **{len(errors)}**" if errors else ""),
        "",
    ]
    if violations:
        L += [f"### ⛔ **{len(violations)} 条违规：命中作废模式但未带任何作废标注**",
              "",
              "| 文件 | 行 | 规则 | 内容（截断） |", "|---|---:|---|---|"]
        for f in violations:
            snip = f["snippet"].replace("|", "\\|")
            L.append(f"| `{f['file']}` | {f['line']} | `{f['rule']}` | {snip} |")
        L += ["",
              "> 处理方式：要么改引新口径，要么在该行/邻近行补上作废标注"
              "（`⛔ 已作废`、`旧口径`、删除线等）。",
              ""]
    else:
        L += ["> ✅ **0 条违规**：所有作废模式的命中都带了标注。", ""]

    if errors:
        L += ["### ⚠️ 读取错误", "", "| 文件 | 错误 |", "|---|---|"]
        for f in errors:
            L.append(f"| `{f['file']}` | {f['snippet']} |")
        L.append("")

    if marked:
        L += [
            "<details><summary>已正确标注的命中清单（仅备查）"
            f"</summary>",
            "",
            "| 文件 | 行 | 规则 | 内容（截断） |",
            "|---|---:|---|---|",
        ]
        for f in marked:
            snip = f["snippet"].replace("|", "\\|")
            L.append(f"| `{f['file']}` | {f['line']} | `{f['rule']}` | {snip} |")
        L += ["", "</details>", ""]

    L += [
        "---",
        "",
        "## 3. 按规则统计",
        "",
        "| 规则 | 命中 | 已标注 | 违规 |",
        "|---|---:|---:|---:|",
    ]
    for rule in RULES:
        hits = [f for f in findings if f["rule"] == rule.name]
        n_v = sum(1 for f in hits if f["status"] == "violation")
        L.append(f"| `{rule.name}` | {len(hits)} | {len(hits) - n_v} | {n_v} |")
    L += [
        "",
        "---",
        "",
        "## 4. 豁免目录",
        "",
        "下列目录**整体**位于隔离区，目录名与其中的 `README.md` 已声明其为作废产物，",
        "因此逐行标注要求不适用。它们仍被统计在这里，避免「跳过」变成「看不见」。",
        "",
        "| 目录 | 文件数 |",
        "|---|---:|",
    ]
    for d in {p.parent for p in exempt}:
        n = sum(1 for p in exempt if p.parent == d)
        L.append(f"| `{_rel(d)}/` | {n} |")
    if not exempt:
        L.append("| — | 0 |")
    L += [
        "",
        "---",
        "",
        "## 5. 一句话结论",
        "",
    ]
    if violations:
        L += [f"> ⛔ **{len(violations)} 条作废模式命中未带标注**，"
              "按 §2 逐条处理；处理完重跑本脚本应得 0。"]
    else:
        L += ["> ✅ 报告正文里**没有**裸奔的作废数字/路径；"
              "5 条规则的全部命中都已带标注或被删除线包裹。"]
    L.append("")
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="反向检查 reports/*.md 中被引用的作废数字/路径是否带标注。")
    p.add_argument("--reports_root", default=DEFAULT_REPORTS_ROOT,
                   help=f"扫描根目录（默认 {DEFAULT_REPORTS_ROOT}）")
    p.add_argument("--out_dir", default=DEFAULT_OUT_DIR,
                   help=f"CSV 输出目录（默认 {DEFAULT_OUT_DIR}）")
    p.add_argument("--report", default=DEFAULT_REPORT,
                   help=f"Markdown 报告路径（默认 {DEFAULT_REPORT}）")
    p.add_argument("--exempt_dirs", default=DEFAULT_EXEMPT_DIRS,
                   help="豁免目录，逗号分隔（默认 reports/_DEPRECATED_prepoolfix）")
    p.add_argument("--context_lines", type=int, default=DEFAULT_CONTEXT_LINES,
                   help=f"上下文窗口行数（默认 {DEFAULT_CONTEXT_LINES}）")
    p.add_argument("--include_exempt", action="store_true",
                   help="连豁免目录一起扫（用于体检隔离区本身）")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    reports_root = (ROOT / args.reports_root).resolve()
    if not reports_root.is_dir():
        print(f"[lint] 找不到目录：{reports_root}", file=sys.stderr)
        return 2

    exempt_dirs = [ROOT / d.strip() for d in args.exempt_dirs.split(",") if d.strip()]
    scanned, exempt = collect_markdown(reports_root, exempt_dirs)
    if args.include_exempt:
        scanned = scanned + exempt
        exempt = []

    # 永不扫自己的报告，否则会自我引用。
    self_report = (ROOT / args.report).resolve()
    scanned = [p for p in scanned if p.resolve() != self_report]

    findings: list[dict] = []
    for path in scanned:
        findings.extend(scan_file(path, args.context_lines))

    out_dir = (ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "findings.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["rule", "file", "line", "status",
                                           "snippet", "description"])
        w.writeheader()
        w.writerows(findings)

    report_path = (ROOT / args.report).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render(findings, scanned, exempt, args.context_lines),
                           encoding="utf-8")

    n_v = sum(1 for f in findings if f["status"] == "violation")
    print(f"[lint] scanned {len(scanned)} files, exempt {len(exempt)}")
    print(f"[lint] findings {len(findings)} "
          f"(violations {n_v}, marked {sum(1 for f in findings if f['status'] == 'marked')})")
    print(f"[lint] wrote {_rel(csv_path)}")
    print(f"[lint] wrote {_rel(report_path)}")
    if n_v:
        for f in findings:
            if f["status"] == "violation":
                print(f"[lint] VIOLATION {f['file']}:{f['line']} "
                      f"({f['rule']}) {f['snippet'][:120]}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
