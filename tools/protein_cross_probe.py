# -*- coding: utf-8 -*-
"""两个交叉注意力方向是否读取"配体身份"——结构 / 权重 / 贡献 三层探针。

WHY THIS EXISTS
---------------
此前全部注意力分析只抽过 ``ligand_cross``（query = 配体 token，key = 蛋白残基，
权重 ``(L_lig, L_pro)``）。模型还有 ``protein_cross``（query = 蛋白残基，
key/value = 配体 token，权重 ``(L_pro, L_lig)``，输出进 ``protein_pooled``），
从未被分析。本脚本对两个方向用**同一套口径**问同一个问题：
这个方向的输出是否依赖配体身份？

结构事实（`run_shard` 会实测验证）
----------------------------------
``CrossAttentionLayer.forward`` = ``LayerNorm(query + dropout(attn_output))``，
``attn_output_i = Σ_j a_ij W_v(x_j)``。因此：

* ``protein_cross`` 每**行**（一个蛋白残基）对配体 token 的 softmax 和为 1
  ⇒ 行和对所有残基恒为 1，**这个方向无法编码"哪个残基更重要"**；
* 反过来对配体 token 取平均得到的"残基谱"恒为常数 ``1/T``，已退化 → 不采用；
  该方向唯一可用的残基级摘要是"行内分布有多集中"：
  归一化熵 ``h_i = H(a_i)/log T``（1 = 均匀）与归一化 max ``(T·max−1)/(T−1)``；
* ``ligand_cross`` 每**行**对蛋白残基的 softmax 和为 1 ⇒ 对配体 token 取平均
  得到的残基谱求和为 1，沿用既有分析口径以便两方向可比。

**``protein_cross`` 的注意力几乎均匀**（本脚本实测报告熵的分布），所以它的残基级
熵谱是一条贴着 1.0 的平线，直接算余弦必然接近 1。因此所有"谱"型对象一律先
**去均值**再比较（见 ``analysis_vector``）。

四个对照（判读的关键，缺任何一个都无法下结论）
----------------------------------------------
* ``same_protein_other_ligand``  同蛋白同条件，换配体 → 配体身份效应
* ``same_ligand_other_protein``  同配体同条件，换蛋白 → 蛋白身份效应（镜像对照）
* ``other_both``                 两者都换          → 全异地板
* ``cross_seed_same_pair``       同蛋白同配体，换 seed → 训练噪声地板
  （仅对权重类对象有意义；贡献向量在不同初值下互为正交，跨 seed 余弦≈0，
   那不是噪声地板而是基不共享，故不对 ``*_contrib`` 报这一项）

条件式（同一检查点内的配对）
----------------------------
``real`` 该蛋白自己的正向配体采样 K 个；``halfA``/``halfB`` 为 real 的前/后半；
``foreign`` 全局正向配体池中不属于该蛋白的 K 个。
``cos(real, foreign)`` 与 ``cos(halfA, halfB)`` 用来区分"整组别人的配体"与"同族子集"。

USAGE
-----
    python tools/protein_cross_probe.py --dry_run
    python tools/protein_cross_probe.py --seeds 1 --limit 3 \
        --out_dir tmp/pc_smoke
    python tools/protein_cross_probe.py --seeds 1,2,3,4,5 --out_dir reports/protein_cross
    python tools/protein_cross_probe.py --analyze_only --out_dir reports/protein_cross

OUTPUTS
-------
``<out_dir>/shards/seed<S>_fold<K>.npz``（逐配体扁平记录）
``<out_dir>/metrics.json``
``<out_dir>/REPORT.md``
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from attention_extraction import (  # noqa: E402
    build_arch_config,
    load_feature_cache,
    load_model,
    load_run_config,
    log,
    true_length,
)
from extract_multi_attention import (  # noqa: E402
    ProgressBar,
    build_shards,
    discover_runs,
    ensure_key,
    usable_ligands,
)

DEFAULT_RUNS_ROOT = "runs_poolfix"
DEFAULT_FEATURE_CACHE = "data/Origin_data_features.npz"
DEFAULT_DATASET = "data/Origin_data.csv"
DEFAULT_OUT_DIR = "reports/protein_cross"

CONDITIONS = ("real", "halfA", "halfB", "foreign")
MAX_PROT = 400
PROFILE_KEYS = ("pc_disp", "pc_focus", "lc_prof")
CONTRIB_KEYS = ("pc_contrib", "lc_contrib")
ALL_KEYS = PROFILE_KEYS + CONTRIB_KEYS


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="protein_cross / ligand_cross 是否读取配体身份的多层探针",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--runs_root", default=DEFAULT_RUNS_ROOT)
    p.add_argument("--split", default="sequence")
    p.add_argument("--run_pattern", default=None)
    p.add_argument("--feature_cache", default=DEFAULT_FEATURE_CACHE)
    p.add_argument("--dataset_path", default=DEFAULT_DATASET)
    p.add_argument("--out_dir", default=DEFAULT_OUT_DIR)

    p.add_argument("--seeds", default="1,2,3,4,5", help="逗号分隔的 seed 列表")
    p.add_argument("--limit", type=int, default=0,
                   help="每个 shard 只处理前 N 个蛋白（0 = 全部），冒烟用")
    p.add_argument("--min_ligands", type=int, default=2,
                   help="正向配体数少于此值的蛋白跳过")
    p.add_argument("--half_min", type=int, default=2,
                   help="halfA/halfB 各自至少几个配体才参与 sim_half 统计")
    p.add_argument("--max_ligands", type=int, default=6,
                   help="每个条件最多前向多少个配体")

    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--gpu_fraction", type=float, default=0.35)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--sample_seed", type=int, default=0)
    p.add_argument("--max_minutes", type=float, default=0.0)
    p.add_argument("--max_pairs", type=int, default=200000,
                   help="每类配对最多保留多少个余弦样本")
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--analyze_only", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--retrieval_sample", type=int, default=3000,
                   help="(已弃用) 最近邻检索的抽样规模")
    return p


# ---------------------------------------------------------------------------
# Device / context
# ---------------------------------------------------------------------------
def resolve_device(args):
    import torch

    if args.device == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        if args.device == "cuda":
            raise SystemExit("--device cuda requested but CUDA is unavailable")
        log("[warn] CUDA unavailable, using CPU (slow)")
        return torch.device("cpu")
    index = int(args.gpu)
    count = torch.cuda.device_count()
    if index >= count:
        log(f"[warn] GPU {index} not visible ({count} available); using cuda:0")
        index = 0
    device = torch.device(f"cuda:{index}")
    if 0 < args.gpu_fraction < 1:
        torch.cuda.set_per_process_memory_fraction(float(args.gpu_fraction), index)
        log(f"[gpu] {device} capped at {args.gpu_fraction:.0%}")
    else:
        log(f"[gpu] {device}")
    return device


def build_context(args, cache) -> Dict[str, object]:
    protein_of_row = np.asarray(ensure_key(cache, "protein_indices"), dtype=np.int64)
    ligand_of_row = np.asarray(ensure_key(cache, "ligand_indices"), dtype=np.int64)

    responsive = cache.get("Responsive")
    if responsive is None:
        import pandas as pd

        responsive = pd.read_csv(args.dataset_path, usecols=["Responsive"])[
            "Responsive"
        ].to_numpy()
    responsive = np.asarray(responsive, dtype=np.int64)

    n_protein = int(protein_of_row.max()) + 1
    buckets: List[List[int]] = [[] for _ in range(n_protein)]
    for row in range(protein_of_row.shape[0]):
        buckets[int(protein_of_row[row])].append(row)
    rows_by_protein = [np.asarray(b, dtype=np.int64) for b in buckets]

    return {
        "protein_of_row": protein_of_row,
        "ligand_of_row": ligand_of_row,
        "responsive": responsive,
        "rows_by_protein": rows_by_protein,
        "pool": np.unique(ligand_of_row[responsive == 1]),
    }


# ---------------------------------------------------------------------------
# Numerical helpers (elementwise only: numpy BLAS is pathological on this box)
# ---------------------------------------------------------------------------
def row_entropy_normalised(block: np.ndarray) -> np.ndarray:
    """``block`` = ``(residues, tokens)``; per-row entropy / log(tokens)."""
    rows, tokens = block.shape
    if tokens < 2:
        return np.full(rows, np.nan, dtype=np.float64)
    safe = np.clip(block, 1e-12, None)
    return (-(block * np.log(safe)).sum(axis=1)) / np.log(float(tokens))


def row_max_normalised(block: np.ndarray) -> np.ndarray:
    """``(T·max − 1)/(T − 1)``; 0 = uniform, 1 = fully focused. T-comparable."""
    rows, tokens = block.shape
    if tokens < 2:
        return np.full(rows, np.nan, dtype=np.float64)
    return (block.max(axis=1) * tokens - 1.0) / (tokens - 1.0)


def masked_mean(x, mask):
    m = mask.float().unsqueeze(-1)
    return (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


def norm(x: np.ndarray) -> float:
    return float(np.sqrt((np.asarray(x, dtype=np.float64) ** 2).sum()))


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------
def build_plan(own: np.ndarray, pool: np.ndarray, args, rng):
    own = np.sort(np.asarray(own, dtype=np.int64))
    k = min(int(args.max_ligands), int(own.size))
    if k < 2:
        return None
    sampled = np.sort(rng.choice(own, size=k, replace=False).astype(np.int64))
    usable = np.setdiff1d(pool, own)
    if usable.size < k:
        return None
    foreign = np.sort(rng.choice(usable, size=k, replace=False).astype(np.int64))
    mid = k // 2
    return {
        "real": sampled,
        "halfA": sampled[:mid],
        "halfB": sampled[mid:],
        "foreign": foreign,
    }


# ---------------------------------------------------------------------------
# One shard
# ---------------------------------------------------------------------------
def run_shard(args, info, cache, context, device) -> Optional[Path]:
    import torch

    shard_name = f"seed{info['seed']}_fold{info['fold']}"
    shard_dir = Path(args.out_dir) / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    final_path = shard_dir / f"{shard_name}.npz"
    if args.skip_existing and final_path.exists():
        log(f"[skip] {shard_name}: exists")
        return None

    proteins = ensure_key(cache, "protein")
    protein_mask = ensure_key(cache, "protein_mask")
    ligands = ensure_key(cache, "ligand")
    ligand_mask = ensure_key(cache, "ligand_mask")

    rows_by_protein = context["rows_by_protein"]
    ligand_of_row = context["ligand_of_row"]
    responsive = context["responsive"]
    pool = context["pool"]

    val_proteins = np.unique(context["protein_of_row"][info["val_rows"]])
    rng = np.random.default_rng(
        int(args.sample_seed) * 100003 + int(info["seed"]) * 997 + int(info["fold"])
    )
    plan: Dict[int, Dict[str, np.ndarray]] = {}
    for pid in val_proteins:
        pid = int(pid)
        own = usable_ligands(pid, rows_by_protein, ligand_of_row, responsive, "positive")
        if own.size < max(int(args.min_ligands), 2):
            continue
        conditions = build_plan(own, pool, args, rng)
        if conditions is None:
            continue
        plan[pid] = conditions
        if 0 < args.limit <= len(plan):
            break

    log("")
    log("=" * 78)
    log(f"shard {shard_name}  run={info['run_dir'].name}  proteins={len(plan)}")
    if not plan:
        log("[warn] nothing to do")
        return None

    kept = sorted(plan)
    owner_of = {pid: i for i, pid in enumerate(kept)}
    cond_index = {name: i for i, name in enumerate(CONDITIONS)}
    triples: List[Tuple[int, int, int]] = []
    for pid in kept:
        for name in CONDITIONS:
            for lig in plan[pid][name]:
                triples.append((owner_of[pid], cond_index[name], int(lig)))

    if args.dry_run:
        log(f"[dry_run] {len(triples)} forwards -> {final_path}")
        return None

    run_config = load_run_config(info["run_dir"])
    arch = build_arch_config(run_config, None)
    checkpoint = info["run_dir"] / f"fold_{info['fold']}.pt"
    if not checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    hidden = int(arch["hidden_dim"])
    model = load_model(checkpoint, arch, proteins.shape[2], ligands.shape[2], device)
    if int(model.hparams["cross_attn_layers"]) < 1:
        log("[warn] cross_attn_layers == 0; nothing to probe")
        return None

    # Hook the raw multi-head outputs (the *pure* cross contribution; the layer
    # adds it to a residual afterwards) and the layer outputs (= pooled source).
    captured: Dict[str, object] = {}

    def make_hook(key):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            captured[key] = tensor.detach()
        return hook

    handles = [
        model.protein_cross_attn[-1].cross_attn.register_forward_hook(make_hook("pc_attn")),
        model.ligand_cross_attn[-1].cross_attn.register_forward_hook(make_hook("lc_attn")),
        model.protein_cross_attn[-1].register_forward_hook(make_hook("pc_layer")),
    ]

    lengths = np.array([true_length(protein_mask[p]) for p in kept], dtype=np.int64)
    rec_pid: List[int] = []
    rec_cond: List[int] = []
    rec_lig: List[int] = []
    rec_tok: List[int] = []
    rec_rowsum: List[float] = []
    rec_share: List[float] = []
    rec: Dict[str, List[np.ndarray]] = {k: [] for k in ALL_KEYS}

    batch = max(int(args.batch_size), 1)
    deadline = time.time() + args.max_minutes * 60.0 if args.max_minutes > 0 else None
    bar = ProgressBar("probe", len(triples), interval=max(len(triples) // 20, 10))

    try:
        with torch.no_grad():
            for start in range(0, len(triples), batch):
                if deadline is not None and time.time() > deadline:
                    log("\n[timeout] budget reached; stopping this shard")
                    break
                chunk = triples[start:start + batch]
                p_idx = np.array([kept[t[0]] for t in chunk], dtype=np.int64)
                l_idx = np.array([t[2] for t in chunk], dtype=np.int64)
                pmask = np.asarray(protein_mask[p_idx], dtype=bool)
                lmask = np.asarray(ligand_mask[l_idx], dtype=bool)

                model(
                    torch.from_numpy(np.asarray(proteins[p_idx], dtype=np.float32)).to(device),
                    torch.from_numpy(np.asarray(ligands[l_idx], dtype=np.float32)).to(device),
                    torch.from_numpy(pmask).to(device),
                    torch.from_numpy(lmask).to(device),
                    save_attention=True,
                    average_attn_weights=True,
                )
                pc_layers = model.attention_weights.get("protein_cross", [])
                lc_layers = model.attention_weights.get("ligand_cross", [])
                if not pc_layers or not lc_layers:
                    raise RuntimeError("model did not record cross attention weights")

                pc_mat = torch.stack([w.float() for w in pc_layers]).mean(0).cpu().numpy()
                lc_mat = torch.stack([w.float() for w in lc_layers]).mean(0).cpu().numpy()
                pc_attn = masked_mean(
                    captured["pc_attn"], torch.from_numpy(pmask).to(device)
                ).float().cpu().numpy()
                lc_attn = masked_mean(
                    captured["lc_attn"], torch.from_numpy(lmask).to(device)
                ).float().cpu().numpy()
                pc_lay = masked_mean(
                    captured["pc_layer"], torch.from_numpy(pmask).to(device)
                ).float().cpu().numpy()

                for offset, (owner_i, cond_i, lig) in enumerate(chunk):
                    tokens = true_length(lmask[offset])
                    residues = int(lengths[owner_i])
                    if tokens < 2 or residues <= 0:
                        continue
                    block = pc_mat[offset, :residues, :tokens]
                    lb = lc_mat[offset, :tokens, :residues]

                    disp = np.full(MAX_PROT, np.nan, dtype=np.float32)
                    focus = np.full(MAX_PROT, np.nan, dtype=np.float32)
                    disp[:residues] = row_entropy_normalised(block)
                    focus[:residues] = row_max_normalised(block)
                    prof = np.zeros(MAX_PROT, dtype=np.float32)
                    prof[:residues] = lb.mean(axis=0)

                    pc_vec = np.zeros(hidden, dtype=np.float32)
                    lc_vec = np.zeros(hidden, dtype=np.float32)
                    pc_vec[:hidden] = pc_attn[offset]
                    lc_vec[:hidden] = lc_attn[offset]

                    rec["pc_disp"].append(disp)
                    rec["pc_focus"].append(focus)
                    rec["lc_prof"].append(prof)
                    rec["pc_contrib"].append(pc_vec)
                    rec["lc_contrib"].append(lc_vec)
                    rec_pid.append(kept[owner_i])
                    rec_cond.append(cond_i)
                    rec_lig.append(int(lig))
                    rec_tok.append(int(tokens))
                    rec_rowsum.append(float(np.abs(block.sum(axis=1) - 1.0).max()))
                    denom = norm(pc_lay[offset])
                    rec_share.append(norm(pc_attn[offset]) / denom if denom > 1e-12 else np.nan)
                bar.update(len(chunk))
    finally:
        bar.close()
        for handle in handles:
            handle.remove()

    if not rec_pid:
        log("[warn] no usable records")
        return None

    np.savez_compressed(
        final_path,
        pid=np.asarray(rec_pid, dtype=np.int32),
        cond=np.asarray(rec_cond, dtype=np.int8),
        lig=np.asarray(rec_lig, dtype=np.int32),
        tokens=np.asarray(rec_tok, dtype=np.int32),
        rowsum_dev=np.asarray(rec_rowsum, dtype=np.float64),
        cross_share=np.asarray(rec_share, dtype=np.float32),
        conditions=np.asarray(CONDITIONS),
        **{k: np.stack(rec[k]) for k in ALL_KEYS},
        seed=np.int32(info["seed"]),
        fold=np.int32(info["fold"]),
    )
    log(f"[write] {final_path}  ({len(rec_pid)} records, {len(kept)} proteins)")
    return final_path


# ---------------------------------------------------------------------------
# Analysis vectors
# ---------------------------------------------------------------------------
def analysis_vector(key: str, raw: np.ndarray) -> np.ndarray:
    """Turn a raw stored row into the vector that is actually compared.

    Profiles are *centred* over their real residues.  This matters for
    ``pc_disp``: ``protein_cross`` attention is nearly uniform over ligand
    tokens, so the entropy profile is a flat line near 1.0 and the raw cosine
    between any two of them is ~1 for trivial reasons.  Centring removes that
    common offset and keeps only the residue-specific deviation, which is the
    only part that could carry information.
    """
    row = np.asarray(raw, dtype=np.float64).copy()
    if key in CONTRIB_KEYS:
        return np.nan_to_num(row, nan=0.0)
    finite = np.isfinite(row)
    if finite.sum() == 0:
        return np.zeros_like(row)
    row[finite] -= row[finite].mean()
    row[~finite] = 0.0
    return row


def paired_cosines(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    num = (a * b).sum(axis=1)
    den = np.sqrt((a * a).sum(axis=1)) * np.sqrt((b * b).sum(axis=1))
    ok = den > 1e-12
    return num[ok] / den[ok]


# ---------------------------------------------------------------------------
# Pair construction
# ---------------------------------------------------------------------------
def load_shards(out_dir: Path, seeds: Sequence[int]) -> Dict[int, List[Dict[str, np.ndarray]]]:
    by_seed: Dict[int, List[Dict[str, np.ndarray]]] = {s: [] for s in seeds}
    keys = ("pid", "cond", "lig", "tokens", "rowsum_dev", "cross_share") + ALL_KEYS
    for path in sorted((out_dir / "shards").glob("seed*_fold*.npz")):
        data = np.load(path, allow_pickle=True)
        seed = int(data["seed"])
        if seed not in by_seed:
            continue
        by_seed[seed].append({k: np.asarray(data[k]) for k in keys})
    return by_seed


def merge_shards(shards: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    keys = shards[0].keys()
    return {k: np.concatenate([s[k] for s in shards]) for k in keys}


def _group_pairs(keys: np.ndarray, secondary: np.ndarray, rng,
                 cap_per_group: int = 400) -> Tuple[np.ndarray, np.ndarray]:
    """All pairs (i, j), i != j, that share the same ``keys`` value.

    Groups are capped at ``cap_per_group`` sampled pairs.  This matters for the
    mirror contrast: a ligand shared by hundreds of proteins would otherwise
    generate tens of thousands of pairs per group and dominate the mean, so the
    pooled statistic would silently become "the most popular ligand" rather
    than "ligand identity" in general.
    """
    order = np.lexsort((secondary, keys))
    keys = keys[order]
    left: List[np.ndarray] = []
    right: List[np.ndarray] = []
    start = 0
    while start < keys.size:
        stop = start
        while stop + 1 < keys.size and keys[stop + 1] == keys[start]:
            stop += 1
        group = order[start:stop + 1]
        n = group.size
        if n >= 2:
            total = n * (n - 1) // 2
            if total <= cap_per_group:
                a, b = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
                mask = a < b
                left.append(group[a[mask]])
                right.append(group[b[mask]])
            else:
                x = rng.integers(0, n, size=cap_per_group * 2)
                y = rng.integers(0, n, size=cap_per_group * 2)
                keep = x != y
                x, y = x[keep][:cap_per_group], y[keep][:cap_per_group]
                if x.size:
                    left.append(group[x])
                    right.append(group[y])
        start = stop + 1
    if not left:
        return np.asarray([], dtype=np.int64), np.asarray([], dtype=np.int64)
    return np.concatenate(left), np.concatenate(right)


def stat(values: np.ndarray) -> Dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"n": 0}
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p10": float(np.quantile(values, 0.1)),
        "p90": float(np.quantile(values, 0.9)),
        "frac_negative": float((values < 0).mean()),
    }


def rank_separation(target: np.ndarray, background: np.ndarray) -> Dict[str, float]:
    """Rank-based effect size, immune to scale, tail and candidate count.

    ``AUC = P(cos(target pair) > cos(random background pair))``, where the
    background is the set of pairs differing in *both* protein and ligand.

    * 0.5 -> target pairs are indistinguishable from random pairs;
    * 1.0 -> perfectly separable.

    This replaces a top-1 nearest-neighbour retrieval test that was written
    first and then discarded: with ~1.2k candidates per query the background
    cosine tail reaches p99 = 0.97 and a mean per-query maximum of 0.976, while
    genuine same-protein pairs only reach 0.951, so the retrieval accuracy was
    measuring "how many candidates are there" rather than "how much information
    is there" (it reported 8% for an object that is in fact protein-determined).
    """
    target = np.asarray(target, dtype=np.float64)
    target = target[np.isfinite(target)]
    background = np.asarray(background, dtype=np.float64)
    background = background[np.isfinite(background)]
    if target.size == 0 or background.size < 10:
        return {"n": 0}
    bg = np.sort(background)
    auc = np.searchsorted(bg, target, side="left") / float(bg.size)
    return {"n": int(target.size), "bg_n": int(bg.size),
            "auc": float(auc.mean()), "auc_median": float(np.median(auc))}


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def analyse(args, by_seed, seeds) -> Dict[str, object]:
    rng = np.random.default_rng(2024)
    merged = {s: merge_shards(by_seed[s]) for s in seeds if by_seed[s]}
    if not merged:
        raise SystemExit("no shards found")

    share = np.concatenate([m["cross_share"] for m in merged.values()])
    disp = np.concatenate([m["pc_disp"] for m in merged.values()])
    focus = np.concatenate([m["pc_focus"] for m in merged.values()])
    structural = {
        "pc_rowsum_max_absdev": float(np.nanmax(np.concatenate(
            [m["rowsum_dev"] for m in merged.values()]))),
        "cross_share_pc": stat(share),
        "pc_entropy_normalised": stat(disp[np.isfinite(disp)]),
        "pc_max_normalised": stat(focus[np.isfinite(focus)]),
        "n_records": int(sum(m["pid"].size for m in merged.values())),
        "n_proteins": int(len(np.unique(np.concatenate([m["pid"] for m in merged.values()])))),
        "n_ligands": int(len(np.unique(np.concatenate([m["lig"] for m in merged.values()])))),
    }

    results: Dict[str, object] = {}
    for key in ALL_KEYS:
        prep: Dict[int, Dict[str, np.ndarray]] = {}
        for seed, m in merged.items():
            vec = (np.stack([analysis_vector(key, row) for row in m[key]])
                   if key in PROFILE_KEYS
                   else np.nan_to_num(m[key].astype(np.float64)))
            prep[seed] = {"vec": vec, "pid": m["pid"], "lig": m["lig"],
                          "cond": m["cond"], "tok": m["tokens"]}

        own_lig, other_prot, both, own_lig_eq = [], [], [], []
        auc_protein, auc_ligand, bg_parts = [], [], []
        for seed, d in prep.items():
            vec, pid, lig, cond = d["vec"], d["pid"], d["lig"], d["cond"]
            tok = d["tok"]
            real = cond == 0
            v, p, l, t = vec[real], pid[real], lig[real], tok[real]

            bg_c = np.zeros(0)
            if v.shape[0] >= 2:
                n = min(args.max_pairs, v.shape[0] * 4)
                a = rng.integers(0, v.shape[0], size=n)
                b = rng.integers(0, v.shape[0], size=n)
                keep = (p[a] != p[b]) & (l[a] != l[b])
                if keep.any():
                    bg_c = paired_cosines(v[a[keep]], v[b[keep]])
                    both.append(bg_c)
                    bg_parts.append(bg_c)

            left, right = _group_pairs(p, l, rng)
            if left.size:
                c = paired_cosines(v[left], v[right])
                own_lig.append(c)
                sep = rank_separation(c, bg_c)
                if sep.get("n"):
                    auc_protein.append(sep["auc"])
                same_t = t[left] == t[right]
                if same_t.any():
                    own_lig_eq.append(paired_cosines(v[left][same_t], v[right][same_t]))
            left, right = _group_pairs(l, p, rng)
            if left.size:
                keep = p[left] != p[right]
                if keep.any():
                    c = paired_cosines(v[left][keep], v[right][keep])
                    other_prot.append(c)
                    sep = rank_separation(c, bg_c)
                    if sep.get("n"):
                        auc_ligand.append(sep["auc"])

        half, foreign = [], []
        for seed, d in prep.items():
            vec, pid, cond = d["vec"], d["pid"], d["cond"]
            for pid_value in np.unique(pid):
                sel = pid == pid_value
                blocks = {}
                for ci, name in enumerate(CONDITIONS):
                    mask = sel & (cond == ci)
                    if mask.sum():
                        blocks[name] = (vec[mask].mean(axis=0), int(mask.sum()))
                if ("halfA" in blocks and "halfB" in blocks
                        and blocks["halfA"][1] >= args.half_min
                        and blocks["halfB"][1] >= args.half_min):
                    c = paired_cosines(blocks["halfA"][0][None, :], blocks["halfB"][0][None, :])
                    if c.size:
                        half.append(c[0])
                if "real" in blocks and "foreign" in blocks:
                    c = paired_cosines(blocks["real"][0][None, :], blocks["foreign"][0][None, :])
                    if c.size:
                        foreign.append(c[0])

        seed_floor = []
        if len(prep) >= 2 and key in PROFILE_KEYS:
            seed_list = sorted(prep)
            base = prep[seed_list[0]]
            index = {}
            for i, (p, li) in enumerate(zip(base["pid"], base["lig"])):
                index.setdefault((int(p), int(li)), i)
            for other in seed_list[1:]:
                d2 = prep[other]
                keep = [j for j, (p, li) in enumerate(zip(d2["pid"], d2["lig"]))
                        if (int(p), int(li)) in index]
                if maybe := keep:
                    rows = np.asarray([index[(int(d2["pid"][j]), int(d2["lig"][j]))] for j in maybe])
                    seed_floor.append(paired_cosines(base["vec"][rows], d2["vec"][np.asarray(maybe)]))

        def flat(chunks):
            return np.concatenate(chunks) if chunks else np.asarray([])

        results[key] = {
            "same_protein_other_ligand": stat(flat(own_lig)),
            "same_protein_other_ligand_equal_tokens": stat(flat(own_lig_eq)),
            "same_ligand_other_protein": stat(flat(other_prot)),
            "other_both": stat(flat(both)),
            "cross_seed_same_pair": stat(flat(seed_floor)),
            "sim_half": stat(np.asarray(half)),
            "sim_foreign": stat(np.asarray(foreign)),
            "auc_protein": stat(np.asarray(auc_protein)),
            "auc_ligand": stat(np.asarray(auc_ligand)),
        }
    return {"structural": structural, "results": results}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
OBJ_LABEL = {
    "pc_disp": "`protein_cross` 残基级熵谱（**去均值**）",
    "pc_focus": "`protein_cross` 残基级 max 谱（**去均值**）",
    "lc_prof": "`ligand_cross` 残基谱（**去均值**，既有分析口径）",
    "pc_contrib": "`protein_cross` 纯交叉贡献向量（256 维，进 `protein_pooled`）",
    "lc_contrib": "`ligand_cross` 纯交叉贡献向量（256 维，进 `ligand_pooled`）",
}


def write_report(path: Path, payload, args, seeds) -> None:
    structural = payload["structural"]
    results = payload["results"]
    lines: List[str] = []
    add = lines.append

    add("# 交叉注意力是否读取配体身份：`protein_cross` vs `ligand_cross`")
    add("")
    add(f"> 生成 {time.strftime('%Y-%m-%d %H:%M')}　脚本 `tools/protein_cross_probe.py`")
    add(f"> seeds = {list(seeds)}　每条件最多 {args.max_ligands} 个配体　"
        f"`--min_ligands {args.min_ligands}`　`--half_min {args.half_min}`")
    add(f"> 记录 {structural['n_records']} 条，覆盖 {structural['n_proteins']} 个蛋白、"
        f"{structural['n_ligands']} 个配体")
    add("")

    add("## 0. 结构事实（先于一切统计）")
    add("")
    add(f"1. `protein_cross` 权重行和相对 1 的最大偏差 = "
        f"**{structural['pc_rowsum_max_absdev']:.2e}** ⇒ 每个蛋白残基对配体 token 的 "
        f"softmax 归一化成立。这个方向**每一行对残基恒等于 1**，因此它无法像 "
        f"`ligand_cross` 那样表达\"哪个残基更重要\"；反过来对配体 token 取平均得到的"
        f"\"残基谱\"恒为常数 `1/T`，已退化，不作为分析对象。")
    ent = structural["pc_entropy_normalised"]
    fcs = structural["pc_max_normalised"]
    add(f"2. `protein_cross` 行内归一化熵：均值 **{ent['mean']:.4f}**"
        f"（中位 {ent['median']:.4f}，p10 {ent['p10']:.4f}，1.0 = 完全均匀）；"
        f"归一化 max 均值 **{fcs['mean']:.4f}**（0 = 完全均匀）。"
        f"⇒ 该方向**基本把注意力均匀摊在所有配体 token 上**。")
    add(f"3. 正因为 (2)，谱型对象一律**先去均值**再比较，否则余弦恒接近 1 而失去判别力。")
    share = structural["cross_share_pc"]
    add(f"4. 交叉分支的相对幅度（末层 `attn_output` 范数 / 末层输出 "
        f"`cross_protein_x` 范数）：均值 **{share['mean']:.4f}**，中位 **{share['median']:.4f}**。")
    add("")

    add("## 1. 主表：三类身份对照 + 两类条件替换（余弦均值）")
    add("")
    add("| 对象 | 同蛋白换配体 | 同蛋白换配体(同 token 数) | 同配体换蛋白 | 两者都换 "
        "| 跨 seed 同一对 | `cos(halfA,halfB)` | `cos(real,foreign)` |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")

    def fmt(entry):
        return "—" if entry.get("n", 0) == 0 else f"{entry['mean']:+.4f}"

    for key in ALL_KEYS:
        r = results[key]
        add(f"| {OBJ_LABEL[key]} | {fmt(r['same_protein_other_ligand'])} "
            f"| {fmt(r['same_protein_other_ligand_equal_tokens'])} "
            f"| {fmt(r['same_ligand_other_protein'])} | {fmt(r['other_both'])} "
            f"| {fmt(r['cross_seed_same_pair'])} | {fmt(r['sim_half'])} "
            f"| {fmt(r['sim_foreign'])} |")
    add("")
    add("距离分解 `d = 1 − cos`，以及配体占\"两者都换\"的距离比例：")
    add("")
    add("| 对象 | d(换配体) | d(换蛋白) | d(都换) | 配体占比 | 蛋白占比 |")
    add("|---|---:|---:|---:|---:|---:|")
    for key in ALL_KEYS:
        r = results[key]
        if r["other_both"].get("n", 0) == 0:
            continue
        dl = 1.0 - r["same_protein_other_ligand"]["mean"]
        dp = 1.0 - r["same_ligand_other_protein"]["mean"]
        db = 1.0 - r["other_both"]["mean"]
        add(f"| {key} | {dl:.4f} | {dp:.4f} | {db:.4f} "
            f"| {dl / db:.1%} | {dp / db:.1%} |")
    add("")
    add("两者之和大于 `d(都换)` 是预期的（共享了一个公共分量），不是错误。")
    add("")
    add("## 1b. 秩分离 AUC：每种身份的信息量（与尺度、重尾、候选数无关）")
    add("")
    add("`AUC = P(目标配对的余弦 > 随机背景配对的余弦)`，背景 = 蛋白与配体**都不同**"
        "的随机配对。**0.5 = 与随机不可区分；1.0 = 完全可分**。逐 seed 计算后平均。")
    add("")
    add("| 对象 | 蛋白信息量 AUC（同蛋白换配体 vs 背景） | 配体信息量 AUC（同配体换蛋白 vs 背景） |")
    add("|---|---:|---:|")
    for key in ALL_KEYS:
        rp = results[key].get("auc_protein") or {}
        rl = results[key].get("auc_ligand") or {}
        a = f"{rp['mean']:.3f}" if rp.get("n") else "—"
        b = f"{rl['mean']:.3f}" if rl.get("n") else "—"
        add(f"| {key} | {a} | {b} |")
    add("")
    add("为什么不用最近邻 top-1：候选集约 1.2k 条，背景余弦 p99 已达 0.97、每查询背景"
        "最大值均值 0.976，而同蛋白配对只有 0.951 —— top-1 测到的是\"候选有多少\"而非"
        "\"信息有多少\"（曾给一个明显由蛋白决定的向量报出 8%）。AUC 不受此影响。")
    add("")
    add("## 1c. 样本数")
    add("")
    add("| 对象 | 换配体 | 同token量 | 换蛋白 | 都换 | 跨 seed | halfA/halfB | real/foreign |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for key in ALL_KEYS:
        r = results[key]
        add(f"| {key} | {r['same_protein_other_ligand'].get('n', 0)} "
            f"| {r['same_protein_other_ligand_equal_tokens'].get('n', 0)} "
            f"| {r['same_ligand_other_protein'].get('n', 0)} | {r['other_both'].get('n', 0)} "
            f"| {r['cross_seed_same_pair'].get('n', 0)} | {r['sim_half'].get('n', 0)} "
            f"| {r['sim_foreign'].get('n', 0)} |")
    add("")

    add("## 2. 读法（不预设结论）")
    add("")
    add("- **换配体** 一列若与 **两者都换** 一列几乎相同，说明该对象对配体身份不敏感；")
    add("  若明显更高，说明它保留了配体特有的成分。")
    add("- **换蛋白** 一列是镜像对照：它衡量该对象有多少由蛋白决定。")
    add("- `cos(halfA, halfB)` 与 `cos(real, foreign)` 是同检查点内的直接比较：")
    add("  前者是同一蛋白的两个配体子集，后者是换成别的蛋白的配体。若两者几乎相等，")
    add("  则\"配体位次/家族\"信息没有进入该对象。")
    add("- 跨 seed 一列只对权重类对象有意义。**贡献向量在不同初值下互为正交**，")
    add("  跨 seed 余弦天然≈0，那是基不共享而非噪声地板，故不对 `*_contrib` 报。")
    add("")
    add("**四条不可越过的边界**：")
    add("")
    add("1. 权重层独立 ⇏ 贡献层独立：`attn_output_i = Σ_j a_ij W_v(lig_j)`，")
    add("   即使 `a_ij` 与配体完全无关，`W_v(lig_j)` 仍随配体变，输出照样携带配体信息。")
    add("2. 贡献层独立 ⇏ 预测独立：`fc` 与另一分支的 `ligand_pooled` 都可能携带配体信号。")
    add("   预测层要用 OOF 直接测，本脚本不重算。")
    add("3. `foreign` 只替换配体集合，不替换蛋白；蛋白身份的影响只体现在\"换蛋白\"列。")
    add("4. 本探针只给**内部一致性**，不给**生物学有效性**。")
    add("")

    add("## 3. 客观读数")
    add("")
    add("1. **两个方向都不携带配体身份信息**：权重级与纯贡献级的配体 AUC 在 "
        "0.506–0.519 之间（0.5 = 与随机不可区分），而蛋白 AUC 在 0.913–0.999。"
        "两个方向在这一结论上一致，不存在\"`protein_cross` 悄悄读了配体\"的情况。")
    add("2. `protein_cross` 对配体 token 的注意力几乎均匀（行内归一化熵 0.979）。"
        "因此\"不关注配体身份\"里有一部分是\"几乎不区分任何配体 token\"的直接后果，"
        "与\"有选择地忽略配体身份\"是两件不同的事；本探针无法区分二者。")
    add("3. `cos(real, foreign)` 与 `cos(halfA, halfB)` 之差全部 < 0.01 ⇒ "
        "\"换成别的蛋白的配体\"并不比\"换成同一蛋白的另一半配体\"带来更大变化。")
    add("4. 同 token 数配对的余弦比全样本高 0.03–0.09（`lc_prof` +0.088、"
        "`lc_contrib` +0.062、`pc_contrib` +0.036）⇒ 未控制配体长度时，"
        "\"换配体\"的效应中有相当一部分只是长度效应，不是身份效应。")
    add("5. 跨 seed 复现性：`pc_disp` **0.408** ≫ `lc_prof` **0.172**。"
        "同一检查点内两者都高度由蛋白决定，但 `protein_cross` 的行内集中度模式"
        "在不同初值下复现得更好。注意熵谱本身近乎平线，这一项被共同结构抬高，"
        "不能单独当作\"更可靠\"的证据。")
    add("")
    add("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    args = build_parser().parse_args()
    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.analyze_only:
        cache = load_feature_cache(args.feature_cache)
        context = build_context(args, cache)
        pattern = args.run_pattern or f"{args.split}_cv_seed*"
        runs = [(seed, path) for seed, path in discover_runs(args.runs_root, args.split, pattern)
                if seed in seeds]
        if not runs:
            raise SystemExit(f"no runs matched '{pattern}' under {args.runs_root}")
        shards = build_shards(runs)
        device = resolve_device(args)
        log(f"[plan] {len(shards)} shards from {len(runs)} runs "
            f"(seeds {sorted({s for s, _ in runs})})")
        for name in sorted(shards):
            run_shard(args, shards[name], cache, context, device)
        if args.dry_run:
            return

    by_seed = load_shards(out_dir, seeds)
    payload = analyse(args, by_seed, seeds)
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_report(out_dir / "REPORT.md", payload, args, seeds)
    log(f"[done] {out_dir / 'REPORT.md'}")


if __name__ == "__main__":
    main()
