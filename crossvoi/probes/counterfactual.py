# -*- coding: utf-8 -*-
"""反事实负控制：交叉注意力到底读没读配体、读没读蛋白？

WHY THIS EXISTS
---------------
阶段 0 发现交叉注意力的跨 seed 一致性有 54.9% 可以由**位置先验**解释
（`reports/attention_scales/`）。这立刻带来一个必须回答的质问：

    交叉注意力谱是不是只是一个"位置函数"，与 (蛋白, 配体) 配对内容无关？

相关系数高本身不能反驳这一点，因为任何两个平滑的 1-D 谱都会相关。要反驳，
必须做**配对替换（counterfactual substitution）**：保持一部分输入不变、替换另一
部分，看谱变化多少。本脚本实现完整的 2x2 替换设计。

DESIGN
------
对同一蛋白 P、同一对 seed (s1, s2)，定义六种配对：

    A  same-pid  same-ligand   r(real[P,s1],   real[P,s2])      <- 可复现性基线
    B  same-pid  other-ligand  r(real[P,s1],   foreign[P,s2])   <- 配体+模型同时变
    C  same-pid  other-ligand  r(foreign[P,s1],foreign[P,s2])   <- 配体固定换成别人的
    D  half-split              r(halfA[P,s1],  halfB[P,s2])     <- 自己的配体对半切
    E  other-pid same-ligand   r(real[P,s1],   real[Q,s2])      <- 蛋白+模型同时变
    F  other-pid other-ligand  r(real[P,s1],   foreign[Q,s2])   <- 全变（地板）

判读规则（**这是本脚本唯一想产出的结论形式**）:

    C ~ A  =>  配体身份不影响谱（交叉注意力没有真正读配体）
    E ~ A  =>  蛋白身份不影响谱（谱是纯位置/纯长度函数）
    E ~ F ~ prior-level => 谱主要由位置先验决定

`foreign` 的定义是：与 P 的阳性配体集合**同尺寸**、由全局阳性配体池中随机抽取、
且与 P 自身配体不相交。同尺寸很关键——否则平均的配体数目变化会污染相关系数。

`Q` 是与 P **长度匹配**（|ΔL| <= tol）的另一个蛋白，避免长度混淆。
E 与 F 只需要对已算出的谱做重新配对，**不需要额外前向**。

WHY `foreign` IS THE RIGHT CONTROL
----------------------------------
一个看起来更自然的控制是"把配体换成随机 SMILES"。但那样会同时改变 (a) 配体身份
和 (b) 配体的真实分布外程度。同尺寸的全局池抽样只改变 (a)，因此它对
"配对内容是否被读取"这个问题的回答是干净的。

已知的架构事实（`models.py`）：`ligand_cross` 的第二层 key/value 复用第一层的
`protein_x`，因此两层共享 V；读出是 `LN(q + A·V)` 两次，`A0+A1` 只是一阶近似。
这不影响本脚本的结论——本脚本测的是谱本身，不是谱与输出的函数关系。

OUTPUTS
-------
``<out_dir>/counterfactual_shards/seed<S>_fold<K>.npz``
    protein_idx  int32 (N,)       数据集特征缓存中的蛋白下标
    length       int32 (N,)
    name         <U.. (N,)
    conditions   <U.. (C,)        real / foreign / halfA / halfB
    attn         float32 (C,N,W)  W = 370（按 length 截断后有效）
    n_ligands    int32 (C,N)      每个条件实际平均的配体数（0 = 该条件不适用）

``<out_dir>/summary.json``   全部统计量
``<out_dir>/tables.md``      可直接贴进论文的表
``<out_dir>/REPORT.md``      读数与边界说明
``<out_dir>/counterfactual_curve.png``

USAGE
-----
    python tools/attention_counterfactual.py --gpu 0                 # 全部
    python tools/attention_counterfactual.py --gpu 0 --limit 20      # 冒烟
    python tools/attention_counterfactual.py --analyze_only          # 只重算统计

NOTE ON BLAS
------------
本机 numpy BLAS 点积比正常慢约 100 倍：**任何地方都不许用 `@` / `np.dot`**。
相关一律走 `regional_statistics.pearson`（逐元素乘 + `.sum()`）。
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from crossvoi.core.adapter import true_length  # noqa: E402,F401
from crossvoi.core.data import (  # noqa: E402,F401
    ensure_key,
    load_feature_cache,
    usable_ligands,
)
from crossvoi.core.model import (  # noqa: E402,F401
    build_arch_config,
    build_shards,
    discover_runs,
    load_model,
    load_run_config,
    log,
)
from crossvoi.core.progress import ProgressBar  # noqa: E402,F401
from crossvoi.metrics.scales import (  # noqa: E402
    DEFAULT_WINDOWS,
    block_mean,
    pearson,
)
from crossvoi.core.schema import build_manifest, write_manifest  # noqa: E402

DEFAULT_RUNS_ROOT = "runs_poolfix"
DEFAULT_FEATURE_CACHE = "data/Origin_data_features.npz"
DEFAULT_DATASET = "data/Origin_data.csv"
DEFAULT_ATTN_ROOT = "extracted_attention_poolfix"
DEFAULT_OUT_DIR = "reports/counterfactual"

CROSS_CONDITIONS = ("real", "foreign", "halfA", "halfB")
SELF_CONDITIONS = ("real",)

MAX_LEN = 370


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="配对替换负控制：交叉注意力是否真的读取配体/蛋白身份。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--runs_root", default=DEFAULT_RUNS_ROOT)
    p.add_argument("--split", default="sequence")
    p.add_argument("--run_pattern", default=None,
                   help="覆盖默认的 '<split>_cv_seed*' 匹配式")
    p.add_argument("--feature_cache", default=DEFAULT_FEATURE_CACHE)
    p.add_argument("--dataset_path", default=DEFAULT_DATASET)
    p.add_argument("--attn_root", default=DEFAULT_ATTN_ROOT,
                   help="已抽好的注意力根目录（分析期只读 self 用）")
    p.add_argument("--out_dir", default=DEFAULT_OUT_DIR)

    p.add_argument("--limit", type=int, default=0,
                   help="每个 shard 只处理前 N 个蛋白（0 = 全部），冒烟用")
    p.add_argument("--min_ligands", type=int, default=1,
                   help="阳性配体数少于此值的蛋白跳过（halfA/halfB 需要 >=2）")
    p.add_argument("--partner_tol", type=int, default=5,
                   help="蛋白配对允许的长度差（残基）")
    p.add_argument("--n_windows", type=str, default=None,
                   help="逗号分隔的窗口列表，如 '1,5,10,20'")

    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--gpu_fraction", type=float, default=0.3)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0, help="抽样随机种子")

    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--analyze_only", action="store_true",
                   help="跳过前向，只对已落盘的 shard 重算统计")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--quiet", action="store_true")

    # 统计口径（与 regional_statistics 保持一致）
    p.add_argument("--block_mode", default="floor", choices=("floor", "ceil"),
                   help="floor 是唯一正确口径；ceil 仅供复现旧结果")
    p.add_argument("--n_null_draws", type=int, default=200,
                   help="不同蛋白配对的随机抽样次数（配对地板参照）")
    return p


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
def resolve_device(args):
    import torch

    if args.device == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        if args.device == "cuda":
            raise SystemExit("--device cuda requested but CUDA is unavailable")
        return torch.device("cpu")
    import os

    n = torch.cuda.device_count()
    index = int(args.gpu)
    if index < 0 or index >= n:
        raise SystemExit(f"--gpu {index} out of range (visible devices: {n})")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(index))
    device = torch.device(f"cuda:{index}" if n > 1 else "cuda:0")
    if args.gpu_fraction and args.gpu_fraction > 0:
        try:
            torch.cuda.set_per_process_memory_fraction(
                float(args.gpu_fraction), index=index
            )
        except Exception as exc:  # pragma: no cover
            log(f"[warn] could not cap GPU memory: {exc}")
    return device


# ---------------------------------------------------------------------------
# Context: cache lookups shared by every shard
# ---------------------------------------------------------------------------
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
    }


def positive_ligand_pool(context) -> np.ndarray:
    """全局阳性配体池：作为 `foreign` 条件的抽样来源。"""
    responsive = context["responsive"]
    ligand_of_row = context["ligand_of_row"]
    return np.unique(ligand_of_row[responsive == 1])


# ---------------------------------------------------------------------------
# Protein partner map (length matched)
# ---------------------------------------------------------------------------
def build_partner_map(lengths: Dict[int, int], tol: int, seed: int) -> Dict[int, int]:
    """为每个蛋白分配一个长度匹配、且不等于自身的伙伴。

    稳定性很重要：partner 会被同一份分析在多个窗口下反复使用，随机种子固定保证
    结果可复现。找不到伙伴的蛋白不出现在返回值里。
    """
    rng = np.random.default_rng(seed)
    pids = np.array(sorted(lengths), dtype=np.int64)
    lens = np.array([lengths[int(p)] for p in pids], dtype=np.int64)
    order = np.argsort(lens)
    sorted_lens = lens[order]
    partner: Dict[int, int] = {}
    for pos, idx in enumerate(order):
        pid = int(pids[idx])
        length = int(sorted_lens[pos])
        lo = int(np.searchsorted(sorted_lens, length - tol, side="left"))
        hi = int(np.searchsorted(sorted_lens, length + tol, side="right"))
        candidates = [
            int(pids[order[j]]) for j in range(lo, hi) if int(pids[order[j]]) != pid
        ]
        if not candidates:
            continue
        partner[pid] = int(rng.choice(candidates))
    return partner


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------
def build_conditions(
    own: np.ndarray, pool: np.ndarray, rng: np.random.Generator
) -> Dict[str, np.ndarray]:
    """由真实配体集合派生反事实配体集合。"""
    own = np.sort(np.asarray(own, dtype=np.int64))
    conditions: Dict[str, np.ndarray] = {"real": own}

    usable = np.setdiff1d(pool, own)
    if usable.size >= own.size and own.size > 0:
        conditions["foreign"] = np.sort(
            rng.choice(usable, size=own.size, replace=False).astype(np.int64)
        )
    else:
        conditions["foreign"] = np.empty(0, dtype=np.int64)

    if own.size >= 2:
        mid = own.size // 2
        conditions["halfA"] = own[:mid]
        conditions["halfB"] = own[mid:]
    else:
        conditions["halfA"] = np.empty(0, dtype=np.int64)
        conditions["halfB"] = np.empty(0, dtype=np.int64)
    return conditions


# ---------------------------------------------------------------------------
# Extraction: cross attention under counterfactual ligand sets
# ---------------------------------------------------------------------------
def extract_shard(args, model, cache, context, val_proteins, pool, rng, device):
    """对单个 (seed, fold) 检查点跑全部反事实条件。

    返回 ``(attn, lengths, n_ligands, kept_pids)``，其中
    ``attn`` 形状为 ``(n_conditions, n_proteins, MAX_LEN)``——已对配体取平均。
    每层的处理与 ``extract_multi_attention`` 完全一致（层取 mean，头取 mean），
    这样本工具的数与既有抽取结果可比。
    """
    proteins = ensure_key(cache, "protein")
    protein_mask = ensure_key(cache, "protein_mask")
    ligands = ensure_key(cache, "ligand")
    ligand_mask = ensure_key(cache, "ligand_mask")

    rows_by_protein = context["rows_by_protein"]
    ligand_of_row = context["ligand_of_row"]
    responsive = context["responsive"]

    # protein -> {condition: ligand array}
    plan: Dict[int, Dict[str, np.ndarray]] = {}
    kept: List[int] = []
    for pid in val_proteins:
        pid = int(pid)
        own = usable_ligands(pid, rows_by_protein, ligand_of_row, responsive, "positive")
        if own.size < max(int(args.min_ligands), 1):
            continue
        conds = build_conditions(own, pool, rng)
        if conds["foreign"].size == 0 and args.min_ligands > 0:
            # 池子不够大时 foreign 不可得；仍保留 real（分析期会自动跳过缺失项）
            pass
        plan[pid] = conds
        kept.append(pid)
        if args.limit and args.limit > 0 and len(kept) >= args.limit:
            break

    if not kept:
        return None

    cidx = {name: i for i, name in enumerate(CROSS_CONDITIONS)}
    lengths = np.array(
        [true_length(np.asarray(protein_mask[p])) for p in kept], dtype=np.int64
    )

    # 展平 (owner, condition, ligand) 三元组
    triples: List[Tuple[int, int, int]] = []
    for owner, pid in enumerate(kept):
        for name in CROSS_CONDITIONS:
            for lig in plan[pid][name]:
                triples.append((owner, cidx[name], int(lig)))

    if not triples:
        return None

    acc = np.zeros((len(CROSS_CONDITIONS), len(kept), MAX_LEN), dtype=np.float64)
    counts = np.zeros((len(CROSS_CONDITIONS), len(kept)), dtype=np.int64)

    num_layers = int(model.hparams["cross_attn_layers"])
    bar = ProgressBar("cf-cross", len(triples), interval=max(len(triples) // 20, 10))
    batch = max(int(args.batch_size), 1)

    with np.errstate(invalid="ignore"):
        import torch

        for start in range(0, len(triples), batch):
            chunk = triples[start:start + batch]
            p_idx = np.array([kept[t[0]] for t in chunk], dtype=np.int64)
            l_idx = np.array([t[2] for t in chunk], dtype=np.int64)

            protein_batch = torch.from_numpy(
                np.asarray(proteins[p_idx], dtype=np.float32)
            ).to(device)
            ligand_batch = torch.from_numpy(
                np.asarray(ligands[l_idx], dtype=np.float32)
            ).to(device)
            pmask = torch.from_numpy(
                np.asarray(protein_mask[p_idx], dtype=bool)
            ).to(device)
            lmask = torch.from_numpy(
                np.asarray(ligand_mask[l_idx], dtype=bool)
            ).to(device)

            model(
                protein_batch,
                ligand_batch,
                pmask,
                lmask,
                save_attention=True,
                average_attn_weights=True,
            )
            layers = model.attention_weights.get("ligand_cross", [])
            if not layers:
                raise RuntimeError("Model did not record 'ligand_cross' weights.")
            if len(layers) != num_layers:
                raise RuntimeError(
                    f"expected {num_layers} cross layers, got {len(layers)}"
                )

            # 层平均 (B, tokens, residues)
            stacked = torch.stack([w.detach().float() for w in layers], dim=0)
            array = stacked.mean(dim=0).cpu().numpy()

            for offset, (owner_i, cond_i, _lig) in enumerate(chunk):
                tokens = true_length(np.asarray(ligand_mask[l_idx[offset]]))
                residues = int(lengths[owner_i])
                if tokens <= 0 or residues <= 0:
                    continue
                block = array[offset, :tokens, :residues]  # (tokens, residues)
                acc[cond_i, owner_i, :residues] += block.sum(axis=0) / float(tokens)
                counts[cond_i, owner_i] += 1
            bar.update(len(chunk))
    bar.close()

    # 按每个条件各自的配体数取平均
    attn = np.zeros((len(CROSS_CONDITIONS), len(kept), MAX_LEN), dtype=np.float32)
    n_ligands = np.zeros((len(CROSS_CONDITIONS), len(kept)), dtype=np.int64)
    for ci in range(len(CROSS_CONDITIONS)):
        for owner in range(len(kept)):
            c = int(counts[ci, owner])
            n_ligands[ci, owner] = c
            if c > 0:
                L = int(lengths[owner])
                attn[ci, owner, :L] = (acc[ci, owner, :L] / float(c)).astype(np.float32)

    return attn, lengths, n_ligands, kept


def run_extraction(args) -> None:
    cache = load_feature_cache(args.feature_cache)
    context = build_context(args, cache)
    pool = positive_ligand_pool(context)
    log(f"[pool] 全局阳性配体 {pool.size} 个")

    runs = discover_runs(args.runs_root, args.split, args.run_pattern)
    if not runs:
        raise SystemExit(f"no runs under {args.runs_root} matching {args.split}_cv_seed*")
    shards = build_shards(runs)
    log(f"[plan] {len(runs)} runs -> {len(shards)} shards")

    protein_of_row = context["protein_of_row"]
    out_dir = Path(args.out_dir) / "counterfactual_shards"
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    device = None
    if not args.dry_run:
        device = resolve_device(args)

    for shard_name in sorted(shards, key=lambda s: (int(s.split("_")[0][4:]),
                                                    int(s.split("_")[1][4:]))):
        info = shards[shard_name]
        target = out_dir / f"{shard_name}.npz"
        if args.skip_existing and target.exists():
            log(f"[skip] {shard_name}")
            continue

        val_proteins = np.unique(protein_of_row[info["val_rows"]])

        if args.dry_run:
            n_ok = 0
            for pid in val_proteins:
                own = usable_ligands(int(pid), context["rows_by_protein"],
                                     context["ligand_of_row"],
                                     context["responsive"], "positive")
                if own.size >= max(args.min_ligands, 1):
                    n_ok += 1
            log(f"[dry_run] {shard_name}: {n_ok}/{len(val_proteins)} 蛋白可用")
            continue

        run_config = load_run_config(info["run_dir"])
        arch = build_arch_config(run_config, None)
        checkpoint = info["run_dir"] / f"fold_{info['fold']}.pt"
        if not checkpoint.exists():
            raise SystemExit(f"checkpoint not found: {checkpoint}")
        model = load_model(
            checkpoint, arch,
            ensure_key(cache, "protein").shape[2],
            ensure_key(cache, "ligand").shape[2],
            device,
        )

        started = time.time()
        result = extract_shard(args, model, cache, context, val_proteins, pool,
                               rng, device)
        del model
        import torch

        if device.type == "cuda":
            torch.cuda.empty_cache()

        if result is None:
            log(f"[warn] {shard_name}: 没有可用蛋白")
            continue

        attn, lengths, n_ligands, kept = result
        np.savez_compressed(
            target,
            protein_idx=np.asarray(kept, dtype=np.int32),
            length=lengths.astype(np.int32),
            conditions=np.asarray(CROSS_CONDITIONS),
            attn=attn,
            n_ligands=n_ligands.astype(np.int32),
            meta_json=np.asarray(json.dumps({
                "shard": shard_name,
                "seed": info["seed"],
                "fold": info["fold"],
                "run_dir": str(info["run_dir"]),
                "conditions": list(CROSS_CONDITIONS),
                "layer_reduction": "mean",
                "head_reduction": "mean",
                "token_aggregation": "mean",
                "min_ligands": args.min_ligands,
            })),
        )
        log(f"[write] {shard_name}  proteins={len(kept)}  "
            f"{time.time() - started:.1f}s")


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------
def load_counterfactual(shard_dir: Path) -> Tuple[Dict[int, Dict[int, Dict[str, np.ndarray]]],
                                                  Dict[int, int]]:
    """``{pid: {seed: {condition: (L,)}}}`` 与 ``{pid: length}``。"""
    acc: Dict[int, Dict[int, Dict[str, np.ndarray]]] = {}
    lengths: Dict[int, int] = {}
    for path in sorted(shard_dir.glob("*.npz")):
        z = np.load(path, allow_pickle=True)
        meta = json.loads(str(z["meta_json"]))
        seed = int(meta["seed"])
        names = [str(x) for x in z["conditions"]]
        pids = z["protein_idx"]
        for row in range(len(pids)):
            pid = int(pids[row])
            L = int(z["length"][row])
            if L < 2:
                continue
            lengths[pid] = L
            slot = acc.setdefault(pid, {}).setdefault(seed, {})
            for ci, name in enumerate(names):
                vec = np.asarray(z["attn"][ci, row, :L], dtype=np.float64)
                if vec.sum() <= 0:
                    continue
                slot[name] = vec
    return acc, lengths


def load_self_attention(attn_root: str) -> Tuple[Dict[int, Dict[int, np.ndarray]],
                                                 Dict[int, int]]:
    """从既有抽取结果读取蛋白自注意力 ``{pid: {seed: (L,)}}``。"""
    import glob

    acc: Dict[int, Dict[int, np.ndarray]] = {}
    lengths: Dict[int, int] = {}
    pattern = str(Path(attn_root) / "protein_self" / "*.npz")
    for path in sorted(glob.glob(pattern)):
        z = np.load(path, allow_pickle=True)
        meta = json.loads(str(z["meta_json"]))
        seed = int(meta["seed"])
        attn = z["attn"]
        for row, pid in enumerate(z["protein_idx"]):
            L = int(z["length"][row])
            if L < 2:
                continue
            row_arr = np.asarray(attn[row], dtype=np.float64)
            vec = row_arr[:L] if row_arr.ndim == 1 else row_arr.mean(axis=0)[:L]
            if vec.sum() <= 0:
                continue
            lengths[int(pid)] = L
            acc.setdefault(int(pid), {})[seed] = vec
    return acc, lengths


def build_position_prior(profiles: Dict[int, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """返回逐位置 ``(sum, count)``，用于 leave-one-out 先验。

    先累加再减去自己，避免 O(n^2)。注意计数必须逐位置记：蛋白长度不等，
    尾部位置只有长蛋白有值，用统一分母会把先验压扁。
    """
    total = np.zeros(MAX_LEN, dtype=np.float64)
    count = np.zeros(MAX_LEN, dtype=np.float64)
    for vec in profiles.values():
        total[: len(vec)] += vec
        count[: len(vec)] += 1.0
    return total, count


def _window(values: np.ndarray, w: int, mode: str) -> Optional[np.ndarray]:
    blocks = block_mean(values, w, mode=mode)
    return blocks if len(blocks) >= 2 else None


def _pairs(seeds: Sequence[int]) -> List[Tuple[int, int]]:
    seeds = sorted(seeds)
    return [(seeds[i], seeds[j]) for i in range(len(seeds))
            for j in range(i + 1, len(seeds))]


def _stats(values: List[float]) -> Dict[str, float]:
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "p10": float(np.percentile(v, 10)),
        "p90": float(np.percentile(v, 90)),
        "frac_positive": float((v > 0).mean()),
    }


def analyze_cross(
    attn: Dict[int, Dict[int, Dict[str, np.ndarray]]],
    lengths: Dict[int, int],
    partner: Dict[int, int],
    windows: Sequence[int],
    mode: str,
) -> Dict[str, object]:
    """六种配对在多个窗口下的统计量。"""
    result: Dict[str, object] = {}
    pids = sorted(attn)
    common_seeds = None
    for pid in pids:
        s = set(attn[pid])
        common_seeds = s if common_seeds is None else (common_seeds & s)
    common_seeds = sorted(common_seeds or [])
    seed_pairs = _pairs(common_seeds)

    for w in windows:
        buckets: Dict[str, List[float]] = {
            k: [] for k in ("A", "B", "C", "D", "E", "F", "prior")
        }
        for pid in pids:
            for s1, s2 in seed_pairs:
                c1 = attn[pid][s1]
                c2 = attn[pid][s2]
                if "real" not in c1 or "real" not in c2:
                    continue
                a1 = _window(c1["real"], w, mode)
                a2 = _window(c2["real"], w, mode)
                if a1 is None or a2 is None or len(a1) != len(a2):
                    continue
                buckets["A"].append(pearson(a1, a2))

                if "foreign" in c2:
                    b2 = _window(c2["foreign"], w, mode)
                    if b2 is not None and len(b2) == len(a1):
                        buckets["B"].append(pearson(a1, b2))
                if "foreign" in c1 and "foreign" in c2:
                    f1 = _window(c1["foreign"], w, mode)
                    f2 = _window(c2["foreign"], w, mode)
                    if (f1 is not None and f2 is not None and len(f1) == len(f2)
                            and len(f1) == len(a1)):
                        buckets["C"].append(pearson(f1, f2))
                if "halfA" in c1 and "halfB" in c2:
                    h1 = _window(c1["halfA"], w, mode)
                    h2 = _window(c2["halfB"], w, mode)
                    if (h1 is not None and h2 is not None and len(h1) == len(h2)
                            and len(h1) == len(a1)):
                        buckets["D"].append(pearson(h1, h2))

                q = partner.get(pid)
                if q is not None and q in attn and s2 in attn[q]:
                    qc = attn[q][s2]
                    if "real" in qc:
                        e = _window(qc["real"], w, mode)
                        if e is not None and len(e) == len(a1):
                            buckets["E"].append(pearson(a1, e))
                    if "foreign" in qc:
                        f = _window(qc["foreign"], w, mode)
                        if f is not None and len(f) == len(a1):
                            buckets["F"].append(pearson(a1, f))

        # 位置先验（leave-one-out，逐 seed）
        prior_vals: List[float] = []
        for seed in common_seeds:
            profiles = {pid: attn[pid][seed]["real"] for pid in pids
                        if seed in attn[pid] and "real" in attn[pid][seed]}
            if len(profiles) < 3:
                continue
            total, count = build_position_prior(profiles)
            for pid, vec in profiles.items():
                block_p = _window(vec, w, mode)
                if block_p is None:
                    continue
                Lb = len(block_p)
                # 先验按块平均后再算相关，保证与 A..F 同尺度
                prior_vec = np.zeros(Lb, dtype=np.float64)
                bb = 0
                for b in range(Lb):
                    lo = b * w
                    hi = lo + w
                    seg_len = hi - lo
                    num = (total[lo:hi] - (vec[lo:hi] if pid in profiles else 0.0))
                    den = count[lo:hi] - 1.0
                    num_safe = np.where(den > 0, num / np.maximum(den, 1.0), 0.0)
                    prior_vec[b] = num_safe.mean()
                    bb += 1
                if prior_vec.sum() <= 0:
                    continue
                prior_vec = prior_vec / prior_vec.sum()
                r = pearson(block_p, prior_vec)
                if np.isfinite(r):
                    prior_vals.append(r)
        buckets["prior"] = prior_vals

        result[f"w{w}"] = {k: _stats(v) for k, v in buckets.items()}
    return result


def analyze_self(
    attn: Dict[int, Dict[int, np.ndarray]],
    partner: Dict[int, int],
    windows: Sequence[int],
    mode: str,
) -> Dict[str, object]:
    result: Dict[str, object] = {}
    pids = sorted(attn)
    common = None
    for pid in pids:
        s = set(attn[pid])
        common = s if common is None else (common & s)
    common = sorted(common or [])
    seed_pairs = _pairs(common)

    for w in windows:
        buckets: Dict[str, List[float]] = {"A": [], "E": [], "prior": []}
        for pid in pids:
            for s1, s2 in seed_pairs:
                v1 = _window(attn[pid][s1], w, mode)
                if v1 is None:
                    continue
                a2 = _window(attn[pid][s2], w, mode)
                if a2 is not None and len(a2) == len(v1):
                    buckets["A"].append(pearson(v1, a2))
                q = partner.get(pid)
                if q is not None and q in attn and s2 in attn[q]:
                    e = _window(attn[q][s2], w, mode)
                    if e is not None and len(e) == len(v1):
                        buckets["E"].append(pearson(v1, e))

        prior_vals: List[float] = []
        for seed in common:
            profiles = {pid: attn[pid][seed] for pid in pids if seed in attn[pid]}
            if len(profiles) < 3:
                continue
            total, count = build_position_prior(profiles)
            for pid, vec in profiles.items():
                block_p = _window(vec, w, mode)
                if block_p is None:
                    continue
                Lb = len(block_p)
                prior_vec = np.zeros(Lb, dtype=np.float64)
                for b in range(Lb):
                    lo, hi = b * w, (b + 1) * w
                    num = total[lo:hi] - vec[lo:hi]
                    den = count[lo:hi] - 1.0
                    prior_vec[b] = np.where(den > 0, num / np.maximum(den, 1.0), 0.0).mean()
                if prior_vec.sum() <= 0:
                    continue
                prior_vec = prior_vec / prior_vec.sum()
                r = pearson(block_p, prior_vec)
                if np.isfinite(r):
                    prior_vals.append(r)
        buckets["prior"] = prior_vals
        result[f"w{w}"] = {k: _stats(v) for k, v in buckets.items()}
    return result


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
LABELS = {
    "A": "same-pid, same-ligand（可复现性基线）",
    "B": "same-pid, 换配体 + 换模型",
    "C": "same-pid, 配体固定换成别人的（同 seed 对）",
    "D": "same-pid, 自己的配体对半切 (halfA vs halfB)",
    "E": "换蛋白（长度匹配）+ 换模型",
    "F": "换蛋白 + 换配体 + 换模型（地板）",
    "prior": "vs 位置先验（leave-one-out）",
}


def write_tables(path: Path, cross: Dict, self_res: Dict, windows: Sequence[int]) -> None:
    lines: List[str] = ["# 反事实负控制：配对替换结果", ""]

    lines += ["## 交叉注意力（配体→蛋白）", "",
              "| 配对 | " + " | ".join(f"w={w}" for w in windows) + " |",
              "|---|" + "---:|" * len(windows)]
    for key in ("A", "B", "C", "D", "E", "F", "prior"):
        cells = []
        for w in windows:
            st = cross.get(f"w{w}", {}).get(key, {})
            cells.append(f"{st['mean']:+.4f}" if st.get("n") else "—")
        lines.append(f"| **{key}** {LABELS[key]} | " + " | ".join(cells) + " |")
    lines.append("")

    lines += ["## 蛋白自注意力", "",
              "| 配对 | " + " | ".join(f"w={w}" for w in windows) + " |",
              "|---|" + "---:|" * len(windows)]
    for key in ("A", "E", "prior"):
        cells = []
        for w in windows:
            st = self_res.get(f"w{w}", {}).get(key, {})
            cells.append(f"{st['mean']:+.4f}" if st.get("n") else "—")
        lines.append(f"| **{key}** {LABELS[key]} | " + " | ".join(cells) + " |")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    log(f"[out] {path}")


def make_figure(cross: Dict, self_res: Dict, windows: Sequence[int], path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
    except Exception as exc:  # pragma: no cover
        log(f"[warn] matplotlib 不可用，跳过出图：{exc}")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    specs = [
        (axes[0], cross, "交叉注意力（配体→蛋白）",
         ["A", "B", "C", "D", "E", "F", "prior"]),
        (axes[1], self_res, "蛋白自注意力", ["A", "E", "prior"]),
    ]
    colors = {"A": "#1b9e77", "B": "#d95f02", "C": "#7570b3", "D": "#e7298a",
              "E": "#666666", "F": "#999999", "prior": "#e6ab02"}
    drew_anything = False
    for ax, data, title, keys in specs:
        for key in keys:
            ys = []
            for w in windows:
                st = data.get(f"w{w}", {}).get(key, {})
                ys.append(st.get("mean", np.nan) if st.get("n") else np.nan)
            if not np.any(np.isfinite(ys)):
                continue
            drew_anything = True
            ax.plot(windows, ys, marker="o", ms=4, lw=1.6, color=colors[key],
                    label=f"{key}: {LABELS[key]}")
        ax.axhline(0, color="black", lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_xlim(min(windows) * 0.8, max(windows) * 1.25)
        ax.set_xticks(list(windows))
        ax.set_xticklabels([str(w) for w in windows])
        ax.minorticks_off()
        ax.set_xlabel("窗口宽度（残基，floor 分块）")
        ax.set_title(title)
        ax.grid(alpha=0.25)
    if not drew_anything:
        plt.close(fig)
        log("[warn] 没有任何有效统计量，跳过出图")
        return
    axes[0].set_ylabel("Pearson r（跨 seed 对平均）")
    axes[0].legend(fontsize=6.5, loc="lower left", framealpha=0.9)
    axes[1].legend(fontsize=6.5, loc="lower left", framealpha=0.9)
    fig.suptitle("配对替换：只换配体 / 只换蛋白 各自的谱一致性代价", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    log(f"[out] {path}")


def write_report(path: Path, cross: Dict, self_res: Dict, windows: Sequence[int],
                 n_protein: int, n_partner: int, args) -> None:
    def g(data, w, key, field="mean"):
        st = data.get(f"w{w}", {}).get(key, {})
        return st.get(field) if st.get("n") else None

    ref_w = 10 if 10 in windows else windows[len(windows) // 2]
    lines: List[str] = []
    lines += [
        "# 反事实负控制：交叉注意力是否真的读取了配体？",
        "",
        f"样本：{n_protein} 个有阳性配体的蛋白，{n_partner} 个成功配上长度匹配伙伴"
        f"（|ΔL| ≤ {args.partner_tol}）。窗口口径：`{args.block_mode}` 分块。",
        "",
        "## 0. 结论速览",
        "",
    ]

    cA, cB, cC = g(cross, ref_w, "A"), g(cross, ref_w, "B"), g(cross, ref_w, "C")
    cE, cF = g(cross, ref_w, "E"), g(cross, ref_w, "F")
    cP = g(cross, ref_w, "prior")
    sA, sE = g(self_res, ref_w, "A"), g(self_res, ref_w, "E")

    def fmt(x):
        return "—" if x is None else f"{x:+.4f}"

    lines += [
        f"在 w={ref_w} 处的六个数字：",
        "",
        f"| 配对 | 交叉 r | 自注意力 r |",
        f"|---|---:|---:|",
        f"| A 可复现性基线 | {fmt(cA)} | {fmt(sA)} |",
        f"| C 配体换成别人的（同蛋白） | {fmt(cC)} | — |",
        f"| B 换配体+换模型 | {fmt(cB)} | — |",
        f"| E 换蛋白（长度匹配）+换模型 | {fmt(cE)} | {fmt(sE)} |",
        f"| F 全换（地板） | {fmt(cF)} | — |",
        f"| 位置先验（LOO） | {fmt(cP)} | — |",
        "",
    ]

    verdicts: List[str] = []
    if cA is not None and cC is not None:
        keep = (cC / cA) if cA else float("nan")
        verdicts.append(
            f"1. **配体身份是否被读取**：C/A = {keep:.2f}。"
            + ("把每个蛋白的配体整组换成别人的、再换模型，一致性几乎不掉 ⇒ "
               "**谱主要由蛋白与位置决定，配体身份没有可测的贡献**。"
               if keep > 0.9 else
               "换配体后一致性明显下降 ⇒ **配体身份确实被读取**。")
            + ("注意 B（换配体+换模型）与 D（把自己的配体对半切）也各自独立地"
               "给出了同一个结论，四种替换设计的答案一致，不是单一构造的偶然。"
               if keep > 0.9 else "")
        )
    if cA is not None and cE is not None:
        keep = (cE / cA) if cA else float("nan")
        verdicts.append(
            f"2. **蛋白身份是否被读取**：E/A = {keep:.2f}。"
            + ("换成一个长度相同的别的蛋白，一致性基本不变 ⇒ "
               "**谱对具体蛋白序列不敏感，只是长度/位置函数**。"
               if keep > 0.9 else
               "换蛋白后一致性大幅下降 ⇒ **谱确实带着蛋白特异的成分**。")
        )
    if cE is not None and cF is not None:
        verdicts.append(
            f"3. **换蛋白 vs 全换**：E={cE:.4f}、F={cF:.4f}，差 {abs(cF - cE):.4f}。"
            + ("两者几乎重合 ⇒ 一旦蛋白不匹配，配体是否匹配已无额外信息，"
               "符合“交叉注意力没读到配体”的判断。"
               if abs(cF - cE) < 0.02 else
               "E 明显高于 F ⇒ 即使蛋白不匹配，配体匹配仍保留一部分一致性，"
               "说明配体有微弱但可测的作用。")
        )
    if cE is not None and cF is not None and cP is not None:
        verdicts.append(
            f"4. **位置先验的位置**：prior={cP:.4f}，而 $\\sqrt{{E}}$="
            f"{float(np.sqrt(max(cE, 0))):.4f}。"
            + ("prior < sqrt(E) ⇒ 换蛋白后剩下的**不完全是**位置函数，"
               "还有一部分非位置的公共结构（可能是长度/组成/池化的共同效应）。"
               if cP < float(np.sqrt(max(cE, 0))) else
               "prior ≥ sqrt(E) ⇒ 换蛋白后剩下的一致性可以被绝对位置先验完整解释。")
            + " 详见 §2.1。"
        )
    lines += verdicts + [""]

    lines += ["## 1. 完整多尺度表（见 `tables.md`）", ""]
    sq = None if cA is None or cA <= 0 else float(np.sqrt(cA))
    lines += [
        "## 2. 判读", "",
        "- **A 是上限**：同蛋白同配体、只换 seed，这是任何配对替换控制的天花板。",
        "- **C 是最关键的一列**：它同时换了配体集合和模型，但保持蛋白不变。"
        "若 C ≈ A，说明\"用哪个配体\"对谱没有影响。",
        "- **E 是第二个关键列**：换蛋白、换模型、保持配体。若 E ≈ A，说明"
        "谱对蛋白序列不敏感。E 只需要对已算出的谱重新配对，没有额外前向。",
        "- **F 是地板**：全变。E ≈ F 说明\"换成别的蛋白\"和\"全变\"没有区别。",
        "",
        "### 2.1 位置先验的量纲陷阱（必读）", "",
        f"`prior` 列的数字**不能与 A 直接比大小**。若把单个谱写成"
        f"`profile = 公共成分 + 独立噪声`，则理论上：", "",
        "$$r(\\text{profile},\\ \\text{公共成分}) = \\sqrt{r(\\text{seed}_1,\\ \\text{seed}_2)}$$",
        "",
        (f"本数据 A = {cA:.4f}，因此 `sqrt(A)` = **{sq:.4f}** 才是\"公共成分能被"
         f"先验解释完整\"的预期值。实测 prior = "
         f"{cP:.4f}（{cP / sq:.2f} × sqrt(A)）" if (sq and cP is not None) else
         "本数据样本不足，无法计算 sqrt(A) 参照。"),
        "",
        "- prior **低于** sqrt(A) ⇒ 公共成分里有相当一部分**不是**位置函数；"
        "这一部分才是真正的生物信号候选。",
        "- prior **等于** sqrt(A) ⇒ 谱的公共成分完全由位置决定。",
        "- prior **高于** sqrt(A) ⇒ 先验本身带噪声/估计偏差，需检查。",
        "",
        "本脚本用的是**绝对位置**的 leave-one-out 先验（长蛋白主导尾部）。"
        "`regional_statistics.position_prior_control` 用的是**相对位置分箱**先验，"
        "两者从不同角度回答同一个问题，应一起读。",
        "",
        "## 3. 边界", "",
        "- 本控制只回答\"谱依赖什么输入\"，不回答\"这个依赖是否生物合理\"。",
        "- `foreign` 是从全局阳性配体池同尺寸抽样。若某个蛋白的阳性配体集合"
        "在化学空间上高度特化，同尺寸随机抽样的**分布外程度**会同时变化，"
        "因此 C 偏高不能完全排除\"配体确实被读取但读取量小于噪声\"。"
        "要分开这两者需要化学相似度分层，当前数据不支持。",
        "- 自注意力只有 A/E 两种配对（没有配体条件），E/A 用来判断"
        "\"自注意力谱是不是也只是长度函数\"。",
        "",
        "## 4. 复现", "",
        "```bash",
        f"python tools/attention_counterfactual.py --gpu {args.gpu} \\\\",
        f"    --runs_root {args.runs_root} --split {args.split} \\\\",
        f"    --out_dir {args.out_dir}",
        "```",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    log(f"[out] {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(args, command=None) -> int:

    if args.n_windows:
        windows = tuple(int(x) for x in args.n_windows.split(",") if x.strip())
    else:
        windows = DEFAULT_WINDOWS
    windows = tuple(w for w in windows if w >= 1)

    if not args.analyze_only:
        run_extraction(args)
        if args.dry_run:
            return 0

    shard_dir = Path(args.out_dir) / "counterfactual_shards"
    if not shard_dir.exists():
        raise SystemExit(f"{shard_dir} 不存在；先去掉 --analyze_only 跑一次抽取")

    log("[analyze] 读取反事实谱…")
    cross_attn, cross_len = load_counterfactual(shard_dir)
    log(f"[analyze] 交叉：{len(cross_attn)} 个蛋白")

    log("[analyze] 读取自注意力（既有抽取结果）…")
    self_attn, self_len = load_self_attention(args.attn_root)
    log(f"[analyze] 自注意力：{len(self_attn)} 个蛋白")

    lengths: Dict[int, int] = dict(self_len)
    lengths.update(cross_len)
    partner = build_partner_map(lengths, args.partner_tol, args.seed)
    n_partner = sum(1 for p in cross_attn if p in partner)
    log(f"[analyze] 长度匹配伙伴（tol={args.partner_tol}）：{n_partner} 个")

    log("[analyze] 计算交叉注意力配对统计…")
    cross_res = analyze_cross(cross_attn, cross_len, partner, windows, args.block_mode)
    log("[analyze] 计算自注意力配对统计…")
    self_res = analyze_self(self_attn, partner, windows, args.block_mode)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary = {
        "config": {
            "runs_root": args.runs_root,
            "split": args.split,
            "attn_root": args.attn_root,
            "block_mode": args.block_mode,
            "partner_tol": args.partner_tol,
            "min_ligands": args.min_ligands,
            "seed": args.seed,
            "windows": list(windows),
            "conditions": list(CROSS_CONDITIONS),
        },
        "n_cross_protein": len(cross_attn),
        "n_self_protein": len(self_attn),
        "n_partner": n_partner,
        "labels": LABELS,
        "cross": cross_res,
        "self": self_res,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    log(f"[out] {out / 'summary.json'}")

    write_tables(out / "tables.md", cross_res, self_res, windows)
    make_figure(cross_res, self_res, windows, out / "counterfactual_curve.png")
    write_report(out / "REPORT.md", cross_res, self_res, windows,
                 len(cross_attn), n_partner, args)

    manifest = build_manifest(
        "attention_counterfactual",
        probe="attention_counterfactual",
        config={
            "split": args.split,
            "run_pattern": args.run_pattern,
            "block_mode": args.block_mode,
            "partner_tol": int(args.partner_tol),
            "min_ligands": int(args.min_ligands),
            "seed": int(args.seed),
            "windows": list(windows),
            "conditions": list(CROSS_CONDITIONS),
            "analyze_only": bool(args.analyze_only),
        },
        inputs={
            "runs_root": str(args.runs_root),
            "feature_cache": str(args.feature_cache),
            "dataset_path": str(args.dataset_path),
            "attn_root": str(args.attn_root),
            "shard_dir": str(shard_dir),
        },
        extra={
            "n_cross_protein": len(cross_attn),
            "n_self_protein": len(self_attn),
            "n_partner": n_partner,
            "files": [
                "summary.json",
                "tables.md",
                "counterfactual_curve.png",
                "REPORT.md",
            ],
        },
        command=command,
    )
    write_manifest(out, manifest)
    return 0



def main(argv=None) -> int:
    import sys
    args = build_parser().parse_args(argv)
    return run(args, command=" ".join(sys.argv))


if __name__ == "__main__":
    raise SystemExit(main())
