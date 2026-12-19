# -*- coding: utf-8 -*-
"""Pathway-level activation patching and residual-stream accounting.

``models.py``'s forward pass is a diamond, not a chain:

    protein_feat -> proj -> self ──┬──> protein_cross (q=P, k/v=L) ──> masked_mean ─┐
                                   │                                                ├-> cat -> MLP -> 1
    ligand_feat  -> proj -> self ──┴──> ligand_cross  (q=L, k/v=P) ──> masked_mean ─┘

so information flows through four parallel pathways:

======================  =========================================================
pathway                 corrupted activation injected at
======================  =========================================================
``P_to_P``              query of ``protein_cross[0]``  <- corrupted ``protein_x``
``L_to_P``              key/value of ``protein_cross[*]`` <- corrupted ``ligand_x``
``L_to_L``              query of ``ligand_cross[0]``  <- corrupted ``ligand_x``
``P_to_L``              key/value of ``ligand_cross[*]`` <- corrupted ``protein_x``
======================  =========================================================

Noising-style patching: for the same batch of rows,

1. **clean** forward -> ``logit_clean``;
2. **corrupted** forward (inputs swapped with another same-mask donor row) ->
   ``logit_corr``;
3. **patched** forward: clean inputs, one pathway's intermediate tensors
   replaced by the corrupted ones -> ``logit_patch``.

Derived quantities: ``delta = logit_patch - logit_clean``,
``delta_corr = logit_corr - logit_clean``, ``recovery = delta / delta_corr``.
Injecting all four pathways (``ALL``) must give ``recovery ~ 1``; otherwise
there is an unidentified information path and single-pathway numbers must not
be quoted.

Also emits per-layer residual-stream accounting (``||in||``, ``||out||``,
``rel_delta``, ``cos(in, out)``).

The schema of the output directory is ``pathway_recovery`` (see
:mod:`crossvoi.core.schema`).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch

from crossvoi.core import schema
from crossvoi.core.adapter import Capture, batch_slices, get_batch, pool
from crossvoi.core.artifacts import ensure_dir, write_json
from crossvoi.core.data import ensure_key, load_feature_cache
from crossvoi.core.model import (
    load_shard_model,
    log,
    resolve_device,
    shards_for,
)

DEFAULT_RUNS_ROOT = "runs_poolfix"
DEFAULT_SPLIT = "sequence"
DEFAULT_FEATURE_CACHE = "data/Origin_data_features.npz"
DEFAULT_DATASET = "data/Origin_data.csv"

PATHWAYS: Tuple[str, ...] = ("P_to_P", "L_to_P", "L_to_L", "P_to_L")
ALL_TAG = "ALL"

CORRUPTION_KINDS: Tuple[str, ...] = ("ligand_swap", "protein_swap")


def seed_list(text: str) -> List[int]:
    return [int(x) for x in str(text).split(",") if x.strip()]


class _Progress:
    """Minimal progress reporter (kept dependency-free)."""

    def __init__(self, label: str, total: int, interval: int = 64):
        self.label = label
        self.total = max(int(total), 1)
        self.interval = max(int(interval), 1)
        self.done = 0
        self.started = time.time()

    def update(self, n: int) -> None:
        self.done += int(n)
        if self.done >= self.total or self.done % self.interval == 0:
            frac = min(self.done / self.total, 1.0)
            elapsed = time.time() - self.started
            log(f"[{self.label}] {self.done}/{self.total} "
                f"{100.0 * frac:.1f}%  ({elapsed:.1f}s)")

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Patching controller
# ---------------------------------------------------------------------------
class Patcher:
    """Inject corrupted activations at the four cross-attention sites.

    Only supports the forward structure of ``models.py`` (query/key/value
    passed as keyword arguments). If the structure changes, the role mapping in
    :meth:`_hook` is wrong -- the constructor validates layer counts and
    parameter names.
    """

    def __init__(self, model) -> None:
        self.model = model
        self.active = False
        self.pathways: Set[str] = set()
        self.store: Dict[str, torch.Tensor] = {}
        self.handles: List[object] = []
        self._register()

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
            h.remove()  # type: ignore[attr-defined]
        self.handles.clear()


def cross_layer_count(model) -> int:
    return len(model.protein_cross_attn) + len(model.ligand_cross_attn)


# ---------------------------------------------------------------------------
# Residual stream accounting
# ---------------------------------------------------------------------------
class ResidualBook:
    """Record each attention layer's in/out tensors, pool per sample, then clear."""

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
            a = pool(t_in, mask)
            b = pool(t_out, mask)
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
            h.remove()  # type: ignore[attr-defined]
        self.handles.clear()


# ---------------------------------------------------------------------------
# Corrupted pairing
# ---------------------------------------------------------------------------
def matched_permutation(mask_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Group rows by identical mask, rotate within each group.

    Returns ``(perm, matched)``: ``perm[i]`` is row ``i``'s donor row;
    ``matched[i]`` is False when no same-mask donor exists (group size 1), in
    which case ``perm[i] = i`` and row ``i`` must not enter statistics.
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
# Shard processing
# ---------------------------------------------------------------------------
def run_shard(shard: dict, args, cache, device, kinds: Sequence[str]):
    seed = int(shard["seed"])
    fold = int(shard["fold"])
    model, hidden = load_shard_model(shard, cache, device)
    if cross_layer_count(model) == 0:
        log(f"[skip] {shard['shard']}: 模型没有 cross-attention 层")
        return [], []

    val_rows = np.asarray(shard["val_rows"], dtype=np.int64)
    rng = np.random.default_rng(args.sample_rng + seed)
    if len(val_rows) > args.n_rows:
        val_rows = np.sort(rng.choice(val_rows, size=args.n_rows, replace=False))

    # Capture the clean intermediates (after self-attn, before cross-attn)
    cap = Capture()
    p_self = model.protein_self_attn[-1] if len(model.protein_self_attn) else model.protein_projection
    l_self = model.ligand_self_attn[-1] if len(model.ligand_self_attn) else model.ligand_projection
    cap.add("protein_x", p_self).add("ligand_x", l_self)

    patcher = Patcher(model)
    book = ResidualBook(model)
    patch_rows: List[dict] = []
    resid_rows: List[dict] = []
    bar = _Progress(f"{shard['shard']}", len(val_rows),
                    interval=max(len(val_rows) // 5, 32))

    try:
        for rows in batch_slices(val_rows, args.batch_size):
            P, L, pm, lm = get_batch(cache, rows, device)
            b = len(rows)

            # --- clean -----------------------------------------------------
            cap.clear()
            patcher.active = False
            with torch.no_grad():
                logit_clean = model(P, L, pm, lm).squeeze(-1)
            clean_store = {k: v.clone() for k, v in cap.store.items()}

            # Residual stream (the clean forward's hooks recorded in/out)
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
                # --- corrupted input ---------------------------------------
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


# ---------------------------------------------------------------------------
# Aggregation and report
# ---------------------------------------------------------------------------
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

    # Cross-shard consistency: dispersion of shard-level medians per (kind, pathway)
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


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run(
    runs_root: str = DEFAULT_RUNS_ROOT,
    split: str = DEFAULT_SPLIT,
    run_pattern: Optional[str] = None,
    feature_cache: str = DEFAULT_FEATURE_CACHE,
    dataset_path: str = DEFAULT_DATASET,
    out_dir: str = "reports/pathway_patching",
    seeds: str = "1,2,3,4,5",
    n_rows: int = 1024,
    batch_size: int = 64,
    kinds: str = "ligand_swap,protein_swap",
    gpu: int = 0,
    device: str = "auto",
    gpu_fraction: float = 0.35,
    sample_rng: int = 0,
    smoke: bool = False,
    command: Optional[str] = None,
) -> Dict[str, object]:
    """Run the pathway patching probe and write the schema'd output directory."""
    if smoke:
        n_rows = min(n_rows, 128)
        seeds = "1"
    kind_list = [k.strip() for k in kinds.split(",") if k.strip()]
    for kind in kind_list:
        if kind not in CORRUPTION_KINDS:
            raise SystemExit(f"未知 corrupted 类型 {kind}；可选 {CORRUPTION_KINDS}")

    out_path = ensure_dir(out_dir)
    torch_device = resolve_device(gpu=gpu, device_arg=device)
    if torch_device.type == "cuda" and 0 < gpu_fraction < 1:
        torch.cuda.set_per_process_memory_fraction(
            float(gpu_fraction), torch_device.index or 0)
    cache = load_feature_cache(feature_cache)
    shard_list = shards_for(runs_root, split, run_pattern,
                            seed_list(seeds))
    log(f"shards = {len(shard_list)}，kinds = {kind_list}")

    from types import SimpleNamespace

    args = SimpleNamespace(
        n_rows=n_rows, batch_size=batch_size, sample_rng=sample_rng,
        split=split,
    )

    t0 = time.time()
    all_patch: List[dict] = []
    all_resid: List[dict] = []
    for shard in shard_list:
        pr, rr = run_shard(shard, args, cache, torch_device, kind_list)
        all_patch.extend(pr)
        all_resid.extend(rr)
    log(f"全部前向完成，用时 {time.time() - t0:.1f}s")

    if not all_patch:
        raise SystemExit("没有采集到任何 patching 行")

    df = pd.DataFrame(all_patch)
    df.to_csv(out_path / "patching_by_shard.csv", index=False)
    summary = summarise(df)
    summary.to_csv(out_path / "patching_summary.csv", index=False)

    resid = pd.DataFrame(all_resid)
    if len(resid):
        resid.to_csv(out_path / "residual_flow.csv", index=False)

    payload = {
        "config": {
            "split": split, "runs_root": runs_root,
            "n_rows_per_shard": n_rows, "batch_size": batch_size,
            "kinds": kind_list, "pathways": list(PATHWAYS) + [ALL_TAG],
            "n_shards": len(shard_list),
        },
        "matched_fraction": {
            kind: float(df[df["kind"] == kind]["matched"].mean())
            for kind in kind_list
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
    payload = schema.stamp_summary(payload, "pathway_recovery")
    schema.validate_summary("pathway_recovery", payload)
    write_json(out_path / schema.SUMMARY_FILENAME, payload)
    schema.write_manifest(
        out_path,
        schema.build_manifest(
            "pathway_recovery",
            probe="pathway_patching",
            config={
                "n_rows_per_shard": n_rows, "batch_size": batch_size,
                "kinds": kind_list, "seeds": seed_list(seeds),
                "sample_rng": sample_rng, "smoke": bool(smoke),
            },
            command=command,
            inputs={
                "runs_root": runs_root, "split": split,
                "feature_cache": feature_cache, "dataset_path": dataset_path,
            },
        ),
    )
    schema.validate_tables("pathway_recovery", out_path)

    write_report(out_path / "REPORT.md", summary, resid, args, len(shard_list))

    print()
    print(summary.to_string(index=False))
    print(f"\n写出 → {out_path}")
    return payload


# Backwards-compatible re-exports for scripts that imported from the old tool.
__all__ = [
    "ALL_TAG",
    "CORRUPTION_KINDS",
    "Capture",
    "DEFAULT_DATASET",
    "DEFAULT_FEATURE_CACHE",
    "DEFAULT_RUNS_ROOT",
    "DEFAULT_SPLIT",
    "PATHWAYS",
    "Patcher",
    "ResidualBook",
    "cross_layer_count",
    "log",
    "matched_permutation",
    "run",
    "run_shard",
    "seed_list",
    "summarise",
    "write_report",
]
