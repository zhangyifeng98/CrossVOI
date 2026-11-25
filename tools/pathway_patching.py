#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""通路级 activation patching：模型的**信息流动方向**能不能被因果分解？

WHY THIS EXISTS
---------------
截至 2026-11 的全部注意力/遮挡分析都停在「**哪里**重要」，
没有一个回答「信息**从哪条线**进去」。``attention_counterfactual.py`` 换的是
**输入对**（换配体 / 换蛋白），得到的是"谱依赖哪种输入内容"，
不是"某条内部通路对 logit 的因果贡献"。

``models.py`` 的 forward 是一个**菱形**而不是链：

    protein_feat → proj → 2×self ──┬──→ 2×protein_cross (q=P, k/v=L) ──→ masked_mean ─┐
                                   │                                                   ├→ cat → MLP → 1
    ligand_feat  → proj → 2×self ──┴──→ 2×ligand_cross  (q=L, k/v=P) ──→ masked_mean ─┘

两条 cross 分支**并行**，key/value 取的都是 self-attention 之后、交叉之前的表示，
只在 ``cat`` 汇合。所以信息流是 **4 条并行通路**，不是一个标量通路：

| 通路 | 定义（被注入 corrupted 激活的位置） |
|---|---|
| ``P_to_P`` | ``protein_cross[0]`` 的 **query** ← corrupted ``protein_x`` |
| ``L_to_P`` | ``protein_cross[*]`` 的 **key/value** ← corrupted ``ligand_x`` |
| ``L_to_L`` | ``ligand_cross[0]`` 的 **query** ← corrupted ``ligand_x`` |
| ``P_to_L`` | ``ligand_cross[*]`` 的 **key/value** ← corrupted ``protein_x`` |

query 只换第 0 层（后续层由它派生，自然继承），key/value 两层都换（同一个张量被两
层读）——这才能**完整切断**该源。

METHOD（noising 式 patching）
-----------------------------
对同一批行：

1. **clean** 前向 → ``logit_clean``，同时采集 4 个中间张量；
2. **corrupted** 前向（输入换成同 batch 内另一个样本） → ``logit_corr``，采集同样的
   中间张量；
3. **patched** 前向：输入仍为 clean，但把某一条通路的中间张量替换成 corrupted 的
   → ``logit_patch``。

三个派生量：

    Δ        = logit_patch − logit_clean
    Δ_corr   = logit_corr  − logit_clean
    recovery = Δ / Δ_corr        （该通路把效应"搬运"了百分之多少）

``recovery ≈ 1`` ⇒ 这条通路承载了几乎全部效应；``≈ 0`` ⇒ 该扰动不经过这条通路。

**自校验（必须通过）**：把 4 条通路**同时**注入（``ALL``）时，
``recovery`` 应接近 1。若显著小于 1，说明还有第 5 条未识别的通路（例如
``masked_mean`` 池化本身的形状），此时任何单通路读数都不该被引用。

corrupted 的构造：**强制 mask 完全一致**。因为模型的 attention mask 是前缀掩码，
所以只要 donor 与 target 的有效长度相同，mask 就逐位相同，patcher 换 key/value
时不需要改 attn_mask。这一约束把"形状错配"这个最常见的错误来源直接消掉。
找不到匹配 donor 的行被标记为 ``matched=False``，**不进入统计**。

同时产出：逐层**残差流记账**
----------------------------
对每个注意力层记录（按有效位池化）：

    ‖residual‖       进入该层的张量范数
    ‖output‖         流出该层的张量范数
    rel = ‖out−in‖ / ‖in‖    该层改动了多少
    cos(in, out)             改动方向与残差方向的重合度

回答一个目前完全没有数据的问题：**6 个注意力层里有几层在真正改表示**。
``rel`` 接近 0 的层等于恒等映射，深度被浪费。

口径与红线
----------
* 只在 ``runs_poolfix`` 的 val 行上跑（不碰训练样本）。
* 不需要标签：patching 与 y 无关，随机采样行即可 → 阳性/阴性都用。
* 若模型没有任何 cross-attention 层（例如 A5 消融），脚本直接跳过并记日志。
* 只读 checkpoint，不训练。产物写 ``--out_dir``。

USAGE
-----
    python tools/pathway_patching.py --smoke
    python tools/pathway_patching.py --seeds 1 --out_dir tmp/pp
    python tools/pathway_patching.py --out_dir reports/pathway_patching

OUTPUTS
-------
``<out_dir>/patching_by_shard.csv``   每 (shard, corrupted 类型, 通路) 一行聚合
``<out_dir>/residual_flow.csv``       每 (shard, 分支, 层) 一行
``<out_dir>/SUMMARY.json``
``<out_dir>/REPORT.md``
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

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

PATHWAYS: Tuple[str, ...] = ("P_to_P", "L_to_P", "L_to_L", "P_to_L")
ALL_TAG = "ALL"

CORRUPTION_KINDS: Tuple[str, ...] = ("ligand_swap", "protein_swap")


# ---------------------------------------------------------------------------
# Patching controller
# ---------------------------------------------------------------------------
class Patcher:
    """在 4 个 cross-attention 位置上注入 corrupted 激活。

    只支持 ``models.py`` 现有的 forward 结构（query/key/value 走 keyword 参数）。
    结构一变，``_hook`` 里的 role 映射就是错的 —— 构造时会校验层数与参数名。
    """

    def __init__(self, model) -> None:
        self.model = model
        self.active = False
        self.pathways: Set[str] = set()
        self.store: Dict[str, torch.Tensor] = {}
        self.handles: List[object] = []
        self._register()

    # -- 注册 ---------------------------------------------------------------
    def _register(self) -> None:
        for i, layer in enumerate(self.model.protein_cross_attn):
            self.handles.append(layer.register_forward_pre_hook(
                self._hook("protein_cross", i), with_kwargs=True))
        for i, layer in enumerate(self.model.ligand_cross_attn):
            self.handles.append(layer.register_forward_pre_hook(
                self._hook("ligand_cross", i), with_kwargs=True))

    def _hook(self, branch: str, index: int):
        def hook(_module, args, kwargs):
            if not self.active or not self.store:
                return None
            if kwargs is None:
                return None
            changed = False
            if branch == "protein_cross":
                if index == 0 and "P_to_P" in self.pathways and "protein_x" in self.store:
                    kwargs["query"] = self.store["protein_x"]
                    changed = True
                if "L_to_P" in self.pathways and "ligand_x" in self.store:
                    kwargs["key"] = self.store["ligand_x"]
                    kwargs["value"] = self.store["ligand_x"]
                    changed = True
            else:
                if index == 0 and "L_to_L" in self.pathways and "ligand_x" in self.store:
                    kwargs["query"] = self.store["ligand_x"]
                    changed = True
                if "P_to_L" in self.pathways and "protein_x" in self.store:
                    kwargs["key"] = self.store["protein_x"]
                    kwargs["value"] = self.store["protein_x"]
                    changed = True
            return (args, kwargs) if changed else None

        return hook

    def close(self) -> None:
        for h in self.handles:
            h.remove()                     # type: ignore[attr-defined]
        self.handles.clear()


def cross_layer_count(model) -> int:
    return len(model.protein_cross_attn) + len(model.ligand_cross_attn)


# ---------------------------------------------------------------------------
# 残差流记账
# ---------------------------------------------------------------------------
class ResidualBook:
    """记录每个注意力层的 in/out 张量，batch 内折算成逐样本标量后清空。"""

    def __init__(self, model) -> None:
        self._in: Dict[str, torch.Tensor] = {}
        self._out: Dict[str, torch.Tensor] = {}
        self.handles: List[object] = []
        spec = [
            ("protein_self", model.protein_self_attn),
            ("ligand_self", model.ligand_self_attn),
            ("protein_cross", model.protein_cross_attn),
            ("ligand_cross", model.ligand_cross_attn),
        ]
        for branch, layers in spec:
            for i, layer in enumerate(layers):
                key = f"{branch}_{i}"
                # with_kwargs=True：self-attn 用位置参数调用（args=(x, mask)），
                # cross-attn 用关键字参数调用（kwargs={'query':..}），两种都要覆盖。
                self.handles.append(layer.register_forward_pre_hook(
                    self._pre(key), with_kwargs=True))
                self.handles.append(layer.register_forward_hook(self._post(key)))

    def _pre(self, key: str):
        def hook(_m, args, kwargs):
            t = None
            if kwargs and "query" in kwargs:
                t = kwargs["query"]
            elif kwargs and "x" in kwargs:
                t = kwargs["x"]
            elif args:
                t = args[0]
            if t is not None:
                self._in[key] = t.detach()
        return hook

    def _post(self, key: str):
        def hook(_m, _i, out):
            self._out[key] = (out[0] if isinstance(out, tuple) else out).detach()
        return hook

    def collect(self, pmask: torch.Tensor, lmask: torch.Tensor) -> List[dict]:
        rows: List[dict] = []
        for key, t_in in self._in.items():
            t_out = self._out.get(key)
            if t_out is None:
                continue
            branch = key.rsplit("_", 1)[0]
            layer = int(key.rsplit("_", 1)[1])
            mask = pmask if "protein" in branch else lmask
            a = C.pool(t_in, mask)                       # (B, D)
            b = C.pool(t_out, mask)
            na = a.norm(dim=1)
            nb = b.norm(dim=1)
            d = (b - a).norm(dim=1)
            cos = (a * b).sum(dim=1) / (na * nb).clamp(min=1e-9)
            rows.append({
                "branch": branch, "layer": layer,
                "norm_in": na.cpu().numpy().astype(np.float32),
                "norm_out": nb.cpu().numpy().astype(np.float32),
                "rel_delta": (d / na.clamp(min=1e-9)).cpu().numpy().astype(np.float32),
                "cos_in_out": cos.cpu().numpy().astype(np.float32),
            })
        self._in.clear()
        self._out.clear()
        return rows

    def close(self) -> None:
        for h in self.handles:
            h.remove()                     # type: ignore[attr-defined]
        self.handles.clear()


# ---------------------------------------------------------------------------
# corrupted 配对
# ---------------------------------------------------------------------------
def matched_permutation(mask_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """按 mask 逐位相同分组，组内循环平移一位。

    返回 ``(perm, matched)``：``perm[i]`` 是第 i 行的 donor 行号；
    ``matched[i]`` 为 False 表示该行找不到同 mask 的 donor（组内只 1 行），
    该行不进入统计。自配对（组内只有 1 行）时 ``perm[i] = i``。
    """
    n = mask_np.shape[0]
    perm = np.arange(n, dtype=np.int64)
    matched = np.zeros(n, dtype=bool)
    groups: Dict[bytes, List[int]] = {}
    for i in range(n):
        groups.setdefault(np.ascontiguousarray(mask_np[i]).tobytes(), []).append(i)
    for idx in groups.values():
        if len(idx) < 2:
            continue
        arr = np.asarray(idx, dtype=np.int64)
        perm[arr] = np.roll(arr, 1)
        matched[arr] = True
    return perm, matched


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="通路级 activation patching + 残差流记账",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--runs_root", default=C.DEFAULT_RUNS_ROOT)
    p.add_argument("--split", default=C.DEFAULT_SPLIT)
    p.add_argument("--run_pattern", default=None)
    p.add_argument("--feature_cache", default=C.DEFAULT_FEATURE_CACHE)
    p.add_argument("--dataset_path", default=C.DEFAULT_DATASET)
    p.add_argument("--out_dir", default="reports/pathway_patching")
    p.add_argument("--seeds", default="1,2,3,4,5")
    p.add_argument("--n_rows", type=int, default=1024, help="每个 shard 采样的 val 行数")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--kinds", default="ligand_swap,protein_swap",
                   help="逗号分隔；可选 ligand_swap / protein_swap")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--gpu_fraction", type=float, default=0.35)
    p.add_argument("--sample_rng", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    return p


def run_shard(shard: dict, args, cache, device, kinds: Sequence[str]):
    seed = int(shard["seed"])
    fold = int(shard["fold"])
    model, hidden = C.load_shard_model(shard, cache, device)
    if cross_layer_count(model) == 0:
        log(f"[skip] {shard['shard']}: 模型没有 cross-attention 层")
        return [], []

    val_rows = np.asarray(shard["val_rows"], dtype=np.int64)
    rng = np.random.default_rng(args.sample_rng + seed)
    if len(val_rows) > args.n_rows:
        val_rows = np.sort(rng.choice(val_rows, size=args.n_rows, replace=False))

    # 采集 clean 的中间张量（self-attn 之后、cross 之前）
    cap = C.Capture()
    p_self = model.protein_self_attn[-1] if len(model.protein_self_attn) else model.protein_projection
    l_self = model.ligand_self_attn[-1] if len(model.ligand_self_attn) else model.ligand_projection
    cap.add("protein_x", p_self).add("ligand_x", l_self)

    patcher = Patcher(model)
    book = ResidualBook(model)

    patch_rows: List[dict] = []
    resid_rows: List[dict] = []
    bar = ProgressBar(f"{shard['shard']}", len(val_rows),
                      interval=max(len(val_rows) // 5, 32))

    try:
        for rows in C.batch_slices(val_rows, args.batch_size):
            P, L, pm, lm = C.get_batch(cache, rows, device)
            b = len(rows)

            # --- clean -----------------------------------------------------
            cap.clear()
            patcher.active = False
            with torch.no_grad():
                logit_clean = model(P, L, pm, lm).squeeze(-1)
            clean_store = {k: v.clone() for k, v in cap.store.items()}

            # 残差流（clean 前向的 hook 已记录 in/out）
            for rec in book.collect(pm, lm):
                for j in range(b):
                    resid_rows.append({
                        "seed": seed, "fold": fold, "shard": shard["shard"],
                        "branch": rec["branch"], "layer": rec["layer"],
                        "norm_in": float(rec["norm_in"][j]),
                        "norm_out": float(rec["norm_out"][j]),
                        "rel_delta": float(rec["rel_delta"][j]),
                        "cos_in_out": float(rec["cos_in_out"][j]),
                    })

            for kind in kinds:
                # --- corrupted 输入 ---------------------------------------
                if kind == "ligand_swap":
                    perm, matched = matched_permutation(lm.cpu().numpy())
                    Px, Lx = P, L[torch.as_tensor(perm, device=device)]
                    pmx, lmx = pm, lm[torch.as_tensor(perm, device=device)]
                else:
                    perm, matched = matched_permutation(pm.cpu().numpy())
                    Px, Lx = P[torch.as_tensor(perm, device=device)], L
                    pmx, lmx = pm[torch.as_tensor(perm, device=device)], lm

                if matched.sum() == 0:
                    log(f"[warn] {shard['shard']} {kind}: 本 batch 无同 mask 配对，跳过")
                    continue

                cap.clear()
                patcher.active = False
                with torch.no_grad():
                    logit_corr = model(Px, Lx, pmx, lmx).squeeze(-1)
                corr_store = {k: v.clone() for k, v in cap.store.items()}

                d_corr = (logit_corr - logit_clean).cpu().numpy()
                mask_ok = matched & (np.abs(d_corr) > 1e-3)

                # --- patched ----------------------------------------------
                for pathway in list(PATHWAYS) + [ALL_TAG]:
                    patcher.pathways = (set(PATHWAYS) if pathway == ALL_TAG
                                        else {pathway})
                    patcher.store = corr_store
                    patcher.active = True
                    cap.clear()
                    with torch.no_grad():
                        logit_patch = model(P, L, pm, lm).squeeze(-1)
                    patcher.active = False
                    patcher.store = {}

                    d_patch = (logit_patch - logit_clean).cpu().numpy()
                    recovery = np.full(b, np.nan, dtype=np.float64)
                    np.divide(d_patch, d_corr, out=recovery, where=mask_ok)
                    for j in range(b):
                        patch_rows.append({
                            "seed": seed, "fold": fold, "shard": shard["shard"],
                            "kind": kind, "pathway": pathway,
                            "matched": bool(matched[j]),
                            "d_corr": float(d_corr[j]),
                            "d_patch": float(d_patch[j]),
                            "recovery": float(recovery[j]),
                        })
            bar.update(b)
    finally:
        bar.close()
        cap.close()
        patcher.close()
        book.close()
        del model
        torch.cuda.empty_cache()

    log(f"[done] {shard['shard']}  rows={len(patch_rows)}  resid={len(resid_rows)}")
    return patch_rows, resid_rows


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    use = df[(df["matched"]) & (df["recovery"].notna())]
    group = use.groupby(["kind", "pathway"])
    out = group.agg(
        n=("recovery", "size"),
        recovery_mean=("recovery", "mean"),
        recovery_median=("recovery", "median"),
        recovery_q25=("recovery", lambda s: float(np.percentile(s, 25))),
        recovery_q75=("recovery", lambda s: float(np.percentile(s, 75))),
        d_patch_abs_mean=("d_patch", lambda s: float(np.abs(s).mean())),
        d_corr_abs_mean=("d_corr", lambda s: float(np.abs(s).mean())),
    ).reset_index()

    # 跨 shard 一致性：每个 (kind, pathway) 的 shard 级中位数之离散度
    per_shard = (use.groupby(["kind", "pathway", "shard"])["recovery"]
                 .median().reset_index())
    spread = (per_shard.groupby(["kind", "pathway"])["recovery"]
              .agg(shard_median_mean="mean", shard_median_std="std",
                   n_shards="size").reset_index())
    return out.merge(spread, on=["kind", "pathway"], how="left")


def write_report(path: Path, summary: pd.DataFrame, resid: pd.DataFrame,
                 args, n_shards: int) -> None:
    lines = [
        "# 通路级 activation patching + 残差流记账",
        "",
        f"> 由 `tools/pathway_patching.py` 生成。split = `{args.split}`，"
        f"shards = {n_shards}，每 shard 采样 {args.n_rows} 行。",
        "> 只读 checkpoint，不训练。",
        "",
        "## 1. 通路恢复率（recovery）",
        "",
        "`recovery = Δ_patch / Δ_corrupted`：把该通路换成 corrupted 激活后，",
        "logit 朝 corrupted 方向移动了多少。≈1 表示该通路承载几乎全部效应。",
        "",
    ]
    if summary.empty:
        lines.append("_无有效行。_")
    else:
        for kind in sorted(summary["kind"].unique()):
            sub = summary[summary["kind"] == kind]
            lines.append(f"### corrupted = `{kind}`")
            lines.append("")
            lines.append("| 通路 | n | recovery 中位 | 均值 | IQR | shard 中位 SD |")
            lines.append("|---|---:|---:|---:|---|---:|")
            for _, r in sub.iterrows():
                iqr = f"[{r['recovery_q25']:.3f}, {r['recovery_q75']:.3f}]"
                lines.append(
                    f"| `{r['pathway']}` | {int(r['n'])} | {r['recovery_median']:.3f} "
                    f"| {r['recovery_mean']:.3f} | {iqr} | {r['shard_median_std']:.3f} |")
            lines.append("")

        all_rows = summary[summary["pathway"] == ALL_TAG]
        if len(all_rows):
            lines.append("**自校验**：`ALL` 行的 recovery 中位数为 "
                         + "、".join(f"`{r['kind']}` = {r['recovery_median']:.3f}"
                                     for _, r in all_rows.iterrows())
                         + "。若显著偏离 1，说明 4 条通路没有覆盖全部信息流。")
            lines.append("")

    lines += [
        "## 2. 残差流记账",
        "",
        "`rel_delta = ‖out−in‖/‖in‖`：该层改动了多少。接近 0 等价于恒等映射。",
        "",
    ]
    if resid.empty:
        lines.append("_无有效行。_")
    else:
        agg = (resid.groupby(["branch", "layer"])
               .agg(rel_delta=("rel_delta", "mean"),
                    cos_in_out=("cos_in_out", "mean"),
                    norm_in=("norm_in", "mean")).reset_index())
        lines.append("| 分支 | 层 | rel_delta | cos(in,out) | ‖in‖ |")
        lines.append("|---|---:|---:|---:|---:|")
        for _, r in agg.iterrows():
            lines.append(f"| `{r['branch']}` | {int(r['layer'])} | "
                         f"{r['rel_delta']:.4f} | {r['cos_in_out']:.4f} | "
                         f"{r['norm_in']:.2f} |")
        lines.append("")

    lines += [
        "## 3. 读这个表的红线",
        "",
        "- `recovery` 是**局部线性化**下的量：patching 改的是中间张量，下游是非线性的",
        "  LN 与 MLP，所以 recovery 可以 >1 或 <0，**不能**读作「占比」这个字面意思，",
        "  只能读作「朝 corrupted 方向移动了多少」。",
        "- `ligand_swap` 与 `protein_swap` 的配对率不同（蛋白长度分布更散），",
        "  两列的 n 不可直接比。",
        "- 若 `ALL` 的 recovery 显著小于 1，**单通路读数不得引用**。",
        "- 这不是「信息量」，只是**因果敏感性**；bit 记账见 `reports/info_theory/`。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()
    if args.smoke:
        args.n_rows = min(args.n_rows, 128)
        args.seeds = "1"
    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]
    for k in kinds:
        if k not in CORRUPTION_KINDS:
            raise SystemExit(f"未知 corrupted 类型 {k}；可选 {CORRUPTION_KINDS}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = C.resolve_device(args.gpu, args.device, args.gpu_fraction)
    cache = C.get_feature_cache(args.feature_cache)
    shards = C.shards_for(args.runs_root, args.split, args.run_pattern,
                          C.seed_list(args.seeds))
    log(f"shards = {len(shards)}，kinds = {kinds}")

    t0 = time.time()
    all_patch: List[dict] = []
    all_resid: List[dict] = []
    for shard in shards:
        pr, rr = run_shard(shard, args, cache, device, kinds)
        all_patch.extend(pr)
        all_resid.extend(rr)
    log(f"全部前向完成，用时 {time.time() - t0:.1f}s")

    if not all_patch:
        raise SystemExit("没有采集到任何 patching 行")

    df = pd.DataFrame(all_patch)
    df.to_csv(out_dir / "patching_by_shard.csv", index=False)
    summary = summarise(df)
    summary.to_csv(out_dir / "patching_summary.csv", index=False)

    resid = pd.DataFrame(all_resid)
    if len(resid):
        resid.to_csv(out_dir / "residual_flow.csv", index=False)

    payload = {
        "config": {
            "split": args.split, "runs_root": args.runs_root,
            "n_rows_per_shard": args.n_rows, "batch_size": args.batch_size,
            "kinds": kinds, "pathways": list(PATHWAYS) + [ALL_TAG],
            "n_shards": len(shards),
        },
        "matched_fraction": {
            kind: float(df[df["kind"] == kind]["matched"].mean())
            for kind in kinds
        },
        "summary": summary.to_dict(orient="records"),
        "residual_flow": (
            resid.groupby(["branch", "layer"])
            .agg(rel_delta=("rel_delta", "mean"),
                 cos_in_out=("cos_in_out", "mean"),
                 norm_in=("norm_in", "mean"))
            .reset_index().to_dict(orient="records")
            if len(resid) else []
        ),
    }
    C.write_json(out_dir / "SUMMARY.json", payload)
    write_report(out_dir / "REPORT.md", summary, resid, args, len(shards))

    print()
    print(summary.to_string(index=False))
    print(f"\n写出 → {out_dir}")


if __name__ == "__main__":
    main()
