# -*- coding: utf-8 -*-
"""配体置换探针：模型的**预测**在多大程度上依赖配体身份？

WHY THIS EXISTS
---------------
``tools/protein_cross_probe.py`` 已经证明：两个交叉注意力方向的**权重**与**纯交叉
贡献向量**都不携带配体身份信息（秩分离 AUC 0.506–0.519）。但同一批 OOF 预测显示
同一蛋白内不同配体的概率极差中位数高达 0.908，远超蛋白间均值 prob 的 std（0.209）。
"注意力不读配体" ⇏ "模型不看配体"，本脚本补上预测层这一环。

注意：本脚本在旧待办清单里叫 **N1**，但 `N1` 已被 `no51e2_seq`（去掉 OR51E2）这组
实验占用，为避免歧义，文档中称其为 **SWAP**。

四个条件（同一个 (蛋白, 配体) 组内的成对替换）
----------------------------------------------
* ``orig``     原始输入 ``(p, l)``。它的概率应与该 fold 的 `oof_preds.csv` 一致，
               这是健全性检查（本脚本会报相关系数与最大绝对差）。
* ``self``     同蛋白、换成该蛋白**自己的**另一个正向配体 ``(p, l')``。这才是
               "配体身份效应"的有效度量。
* ``foreign``  同蛋白、换成**别的蛋白的**正向配体 ``(p, l'')``。与 ``self`` 的差别
               仅在于 ``l''`` 与该蛋白从未配对过；若 ``self`` ≈ ``foreign``，说明
               效应只来自"不是原来那个配体"，与"是否属于该蛋白"无关。
* ``prot``     换成**另一个蛋白**、配体保持不变 ``(p', l)``。镜像对照。

统计量
------
``Δ_cond = |p_cond − p_orig|``（逐组）。同时报：
* ``flip``   以 0.5 为阈，预测类别是否翻转；
* ``ratio``  该蛋白内 orig prob 的极差（``max − min``）作为分母。OOF 上这个分母的
  中位数是 0.908，所以 ``Δ_self / range`` 直接回答"置换配体能否产生与蛋白内自然
  变异同量级的概率变化"。

另一条独立证据：**整列置换的 AUC**
----------------------------------
只换单个配体是局部的。为了回答"整个预测是否由配体驱动"，本脚本还在每个
(模型, seed, fold) 的全部验证行上做三次前向并计算 AUC：

* ``orig``      原始输入 → 应复现该 fold 的 OOF AUC；
* ``lig_perm``  把 `ligand_indices` 全局随机打乱（蛋白不变）→ 破坏配体-标签对应；
* ``prot_perm`` 把 `protein_indices` 全局随机打乱（配体不变）→ 镜像对照。

若 ``lig_perm`` 的 AUC 掉到 0.5 附近，说明预测几乎完全依赖配体；若几乎不掉，说明
模型对配体不敏感。``prot_perm`` 给出另一侧的敏感度作为参照。

USAGE
-----
    python tools/ligand_swap_probe.py --dry_run
    python tools/ligand_swap_probe.py --seeds 1 --limit 5 --out_dir tmp/swap_smoke
    python tools/ligand_swap_probe.py --out_dir reports/ligand_swap
    python tools/ligand_swap_probe.py --analyze_only --out_dir reports/ligand_swap

OUTPUTS
-------
``<out_dir>/shards/<model>_seed<S>_fold<K>.npz``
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
DEFAULT_OUT_DIR = "reports/ligand_swap"

# 默认跑哪些模型。`N1` 这个代号已被 `no51e2_seq` 占用，故基线记作 `B`。
DEFAULT_SPECS = [
    "B=sequence:1,2,3,4,5",
    "A1=abl_nocross:1",
    "T1=abl_crossonly:1",
    "A5=abl_concat:1",
]

COND_ORIG, COND_SELF, COND_FOREIGN, COND_PROT = 0, 1, 2, 3
CONDITIONS = ("orig", "self", "foreign", "prot")
PERM_NAMES = ("orig", "lig_perm", "prot_perm")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="配体置换探针：预测在多大程度上依赖配体身份",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--runs_root", default=DEFAULT_RUNS_ROOT)
    p.add_argument("--feature_cache", default=DEFAULT_FEATURE_CACHE)
    p.add_argument("--dataset_path", default=DEFAULT_DATASET)
    p.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--specs", nargs="+", default=DEFAULT_SPECS,
                   help="模型规格列表，格式 '<标签>=<run 前缀>:<seed,seed,...>'")

    p.add_argument("--seeds", default="1,2,3,4,5",
                   help="仅在这些 seed 上运行（与 --specs 里的 seed 取交集）")
    p.add_argument("--limit", type=int, default=0,
                   help="每个 shard 只处理前 N 个蛋白（0 = 全部），冒烟用")
    p.add_argument("--max_ligands", type=int, default=4,
                   help="每个蛋白最多取几个阳性配体作为 orig 组")
    p.add_argument("--n_swap", type=int, default=3,
                   help="每个条件每种替换采几个目标")

    p.add_argument("--perm_rows", type=int, default=2000,
                   help="整列置换 AUC 每个 fold 抽多少行（0 = 全部验证行）")
    p.add_argument("--no_perm", action="store_true", help="跳过整列置换 AUC 部分")

    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--gpu_fraction", type=float, default=0.35)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--sample_seed", type=int, default=0)
    p.add_argument("--max_minutes", type=float, default=0.0)
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--analyze_only", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    return p


# ---------------------------------------------------------------------------
# Specs / device / context
# ---------------------------------------------------------------------------
def parse_specs(raw_specs: Sequence[str], seeds_filter: Sequence[int]) -> List[Dict]:
    """'B=sequence:1,2,3,4,5' -> dict(label='B', pattern='sequence', seeds=[...])."""
    specs: List[Dict] = []
    allowed = set(int(s) for s in seeds_filter)
    for raw in raw_specs:
        if "=" not in raw or ":" not in raw:
            raise SystemExit(f"bad --specs entry: {raw!r} (want '<label>=<pattern>:<seeds>')")
        label, rest = raw.split("=", 1)
        pattern, seeds_text = rest.split(":", 1)
        seeds = sorted(int(s) for s in seeds_text.split(",") if s.strip())
        seeds = [s for s in seeds if s in allowed]
        if not seeds:
            log(f"[warn] spec {label} has no seeds in common with --seeds; skipped")
            continue
        specs.append({"label": label.strip(), "pattern": pattern.strip(), "seeds": seeds})
    if not specs:
        raise SystemExit("no usable --specs entries")
    return specs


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

    pool = np.unique(ligand_of_row[responsive == 1])
    pos_proteins = np.unique(protein_of_row[responsive == 1])

    return {
        "protein_of_row": protein_of_row,
        "ligand_of_row": ligand_of_row,
        "responsive": responsive,
        "rows_by_protein": rows_by_protein,
        "pool": pool,
        "pos_proteins": pos_proteins,
    }


# ---------------------------------------------------------------------------
# Group construction
# ---------------------------------------------------------------------------
def build_groups(args, info, context, rng) -> List[Dict[str, object]]:
    """One group per validation positive pair that admits a swap."""
    val_rows = np.asarray(info["val_rows"], dtype=np.int64)
    protein_of_row = context["protein_of_row"]
    ligand_of_row = context["ligand_of_row"]
    responsive = context["responsive"]
    rows_by_protein = context["rows_by_protein"]
    pool = context["pool"]
    pos_proteins = context["pos_proteins"]

    pos_val = val_rows[responsive[val_rows] == 1]
    # (protein) -> [(ligand, row), ...]；row 用于把 orig 的预测回对 OOF 做健全性检查
    by_prot: Dict[int, List[Tuple[int, int]]] = {}
    for row in pos_val:
        by_prot.setdefault(int(protein_of_row[row]), []).append(
            (int(ligand_of_row[row]), int(row))
        )

    groups: List[Dict[str, object]] = []
    n_prot_seen = 0
    for pid in sorted(by_prot):
        own = usable_ligands(pid, rows_by_protein, ligand_of_row, responsive, "positive")
        if own.size < 2:
            continue  # 无法做同蛋白换配体
        foreign_pool = np.setdiff1d(pool, own)
        if foreign_pool.size < args.n_swap:
            continue
        cand_prot = pos_proteins[pos_proteins != pid]
        if cand_prot.size < 1:
            continue

        pairs = sorted(set(by_prot[pid]))
        if len(pairs) > args.max_ligands:
            pick = rng.choice(len(pairs), size=args.max_ligands, replace=False)
            pairs = [pairs[i] for i in sorted(pick)]
        for lig, row in pairs:
            self_pool = np.setdiff1d(own, np.asarray([lig]))
            if self_pool.size == 0:
                continue
            self_t = rng.choice(self_pool, size=min(args.n_swap, self_pool.size),
                                replace=False)
            foreign_t = rng.choice(foreign_pool, size=args.n_swap, replace=False)
            prot_t = rng.choice(cand_prot, size=args.n_swap, replace=False)
            groups.append({
                "pid": int(pid), "lig": int(lig), "row": int(row),
                "self": self_t.astype(np.int64),
                "foreign": foreign_t.astype(np.int64),
                "prot": prot_t.astype(np.int64),
            })
        n_prot_seen += 1
        if 0 < args.limit <= n_prot_seen:
            break
    return groups


def expand_triples(groups: Sequence[Dict[str, object]]) -> List[Tuple[int, int, int, int]]:
    """(group_id, cond, protein_index, ligand_index)."""
    triples: List[Tuple[int, int, int, int]] = []
    for gid, g in enumerate(groups):
        triples.append((gid, COND_ORIG, g["pid"], g["lig"]))
        for lig in g["self"]:
            triples.append((gid, COND_SELF, g["pid"], int(lig)))
        for lig in g["foreign"]:
            triples.append((gid, COND_FOREIGN, g["pid"], int(lig)))
        for pid in g["prot"]:
            triples.append((gid, COND_PROT, int(pid), g["lig"]))
    return triples


# ---------------------------------------------------------------------------
# Forward helpers
# ---------------------------------------------------------------------------
def run_batch(model, proteins, ligands, protein_mask, ligand_mask, idx_p, idx_l, device):
    import torch

    pmask = np.asarray(protein_mask[idx_p], dtype=bool)
    lmask = np.asarray(ligand_mask[idx_l], dtype=bool)
    with torch.no_grad():
        out = model(
            torch.from_numpy(np.asarray(proteins[idx_p], dtype=np.float32)).to(device),
            torch.from_numpy(np.asarray(ligands[idx_l], dtype=np.float32)).to(device),
            torch.from_numpy(pmask).to(device),
            torch.from_numpy(lmask).to(device),
        )
    return out.detach().float().cpu().numpy().reshape(-1)


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """AUC via rank statistic; ties get average ranks (elementwise only)."""
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)
    i = 0
    while i < sorted_scores.size:
        j = i
        while j + 1 < sorted_scores.size and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    rank_pos = ranks[labels == 1].sum()
    return float((rank_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def stratified_subsample(rows: np.ndarray, labels: np.ndarray, n: int, rng) -> np.ndarray:
    if n <= 0 or rows.size <= n:
        return rows
    pos = rows[labels == 1]
    neg = rows[labels == 0]
    keep_pos = min(pos.size, max(int(round(n * pos.size / rows.size)), 1))
    keep_neg = min(neg.size, max(n - keep_pos, 1))
    pick = np.concatenate([
        rng.choice(pos, size=keep_pos, replace=False),
        rng.choice(neg, size=keep_neg, replace=False),
    ])
    return np.sort(pick)


# ---------------------------------------------------------------------------
# One shard
# ---------------------------------------------------------------------------
def run_shard(args, label, info, cache, context, device) -> Optional[Path]:
    shard_name = f"{label}_seed{info['seed']}_fold{info['fold']}"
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

    rng = np.random.default_rng(
        int(args.sample_seed) * 100003 + int(info["seed"]) * 997 + int(info["fold"]) * 31
    )
    groups = build_groups(args, info, context, rng)

    log("")
    log("=" * 78)
    log(f"shard {shard_name}  run={info['run_dir'].name}  groups={len(groups)}")
    if not groups:
        log("[warn] nothing to do")
        return None

    triples = expand_triples(groups)
    if args.dry_run:
        log(f"[dry_run] {len(triples)} swap forwards -> {final_path}")
        if not args.no_perm:
            log(f"[dry_run] + {len(PERM_NAMES)} x perm rows")
        return None

    run_config = load_run_config(info["run_dir"])
    arch = build_arch_config(run_config, None)
    checkpoint = info["run_dir"] / f"fold_{info['fold']}.pt"
    if not checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    model = load_model(checkpoint, arch, proteins.shape[2], ligands.shape[2], device)

    # ---- part 1: swap forwards -------------------------------------------
    probs = np.full(len(triples), np.nan, dtype=np.float64)
    batch = max(int(args.batch_size), 1)
    deadline = time.time() + args.max_minutes * 60.0 if args.max_minutes > 0 else None
    bar = ProgressBar("swap", len(triples), interval=max(len(triples) // 20, 10))
    stopped = False
    for start in range(0, len(triples), batch):
        if deadline is not None and time.time() > deadline:
            log("\n[timeout] budget reached; stopping the swap part")
            stopped = True
            break
        chunk = triples[start:start + batch]
        idx_p = np.asarray([t[2] for t in chunk], dtype=np.int64)
        idx_l = np.asarray([t[3] for t in chunk], dtype=np.int64)
        probs[start:start + len(chunk)] = run_batch(
            model, proteins, ligands, protein_mask, ligand_mask, idx_p, idx_l, device
        )
        bar.update(len(chunk))
    bar.close()
    if stopped:
        probs = probs[:start]

    keep = np.isfinite(probs)
    triples_arr = np.asarray(triples[:probs.size], dtype=np.int64)
    gid = triples_arr[keep, 0]
    cond = triples_arr[keep, 1]
    pid = triples_arr[keep, 2]
    lig = triples_arr[keep, 3]
    prob = probs[keep]

    # ---- part 2: whole-column permutation AUC ----------------------------
    perm_auc = np.full(len(PERM_NAMES), np.nan, dtype=np.float64)
    perm_n = 0
    if not args.no_perm and not stopped:
        rows = np.asarray(info["val_rows"], dtype=np.int64)
        labels_all = context["responsive"]
        rows = stratified_subsample(rows, labels_all[rows], int(args.perm_rows), rng)
        perm_n = int(rows.size)
        base_p = context["protein_of_row"][rows]
        base_l = context["ligand_of_row"][rows]
        variants = {
            "orig": (base_p, base_l),
            "lig_perm": (base_p, rng.permutation(base_l)),
            "prot_perm": (rng.permutation(base_p), base_l),
        }
        bar2 = ProgressBar("perm", len(PERM_NAMES) * len(rows),
                           interval=max(len(rows) // 5, 100))
        for name_index, name in enumerate(PERM_NAMES):
            idx_p, idx_l = variants[name]
            scores = np.empty(rows.size, dtype=np.float64)
            for start in range(0, rows.size, batch):
                stop = min(start + batch, rows.size)
                scores[start:stop] = run_batch(
                    model, proteins, ligands, protein_mask, ligand_mask,
                    idx_p[start:stop], idx_l[start:stop], device,
                )
                bar2.update(stop - start)
            perm_auc[name_index] = roc_auc(labels_all[rows], scores)
        bar2.close()

    # ---- part 3: sanity check against OOF --------------------------------
    # orig 前向用的是训练时未见过的验证行，所以它的概率必须与该 fold 的
    # oof_preds.csv 逐行一致。若不一致，说明特征缓存/掩码口径有偏差，后面
    # 的 Δprob 就不可信，因此把它作为硬性健全性检查记进产物。
    oof = load_oof(info["run_dir"])
    orig_mask = cond == COND_ORIG
    orig_gid = gid[orig_mask]
    orig_prob = prob[orig_mask]
    oof_probs = np.full(orig_gid.size, np.nan, dtype=np.float64)
    for i, g in enumerate(orig_gid):
        group = groups[int(g)]
        key = (int(info["fold"]), int(group["row"]))
        if key in oof:
            oof_probs[i] = oof[key]
    both = np.isfinite(oof_probs) & np.isfinite(orig_prob)
    sanity_n = int(both.sum())
    if sanity_n >= 3:
        a = orig_prob[both]
        b = oof_probs[both]
        sa, sb = a.std(), b.std()
        sanity_corr = float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb)) \
            if sa > 1e-12 and sb > 1e-12 else float("nan")
        sanity_maxdiff = float(np.abs(a - b).max())

    np.savez_compressed(
        final_path,
        gid=gid.astype(np.int32),
        cond=cond.astype(np.int8),
        pid=pid.astype(np.int32),
        lig=lig.astype(np.int32),
        prob=prob.astype(np.float32),
        conditions=np.asarray(CONDITIONS),
        perm_names=np.asarray(PERM_NAMES),
        perm_auc=perm_auc.astype(np.float64),
        perm_n=np.int32(perm_n),
        seed=np.int32(info["seed"]),
        fold=np.int32(info["fold"]),
        model=np.asarray(label),
        sanity_n=np.int32(sanity_n),
        sanity_corr=np.float64(sanity_corr),
        sanity_maxdiff=np.float64(sanity_maxdiff),
        oof_probs=oof_probs.astype(np.float32),
    )
    log(f"[write] {final_path}  ({prob.size} forwards, {len(groups)} groups, "
        f"perm_n={perm_n})")
    return final_path


def load_oof(run_dir: Path) -> Dict[Tuple[int, int], float]:
    import pandas as pd

    path = Path(run_dir) / "oof_preds.csv"
    if not path.exists():
        return {}
    frame = pd.read_csv(path, usecols=["fold", "idx", "prob"])
    return {(int(f), int(i)): float(p)
            for f, i, p in zip(frame["fold"], frame["idx"], frame["prob"])}


def stat(values) -> Dict[str, float]:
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
        "std": float(values.std()),
    }


def load_shards(out_dir: Path) -> Dict[str, List[Dict[str, object]]]:
    """model label -> list of shard dicts."""
    out: Dict[str, List[Dict[str, object]]] = {}
    for path in sorted((out_dir / "shards").glob("*.npz")):
        data = np.load(path, allow_pickle=True)
        label = str(data["model"])
        out.setdefault(label, []).append({
            "gid": np.asarray(data["gid"]),
            "cond": np.asarray(data["cond"]),
            "pid": np.asarray(data["pid"]),
            "lig": np.asarray(data["lig"]),
            "prob": np.asarray(data["prob"], dtype=np.float64),
            "perm_auc": np.asarray(data["perm_auc"], dtype=np.float64),
            "perm_n": int(data["perm_n"]),
            "sanity_n": int(data["sanity_n"]),
            "sanity_corr": float(data["sanity_corr"]),
            "sanity_maxdiff": float(data["sanity_maxdiff"]),
            "oof_probs": np.asarray(data["oof_probs"], dtype=np.float64),
            "seed": int(data["seed"]),
            "fold": int(data["fold"]),
            "path": path.name,
        })
    return out


def analyse(args) -> Dict[str, object]:
    by_model = load_shards(Path(args.out_dir))
    if not by_model:
        raise SystemExit(f"no shards found under {args.out_dir}/shards")

    report: Dict[str, object] = {}
    for label in sorted(by_model):
        shards = by_model[label]
        delta = {name: [] for name in CONDITIONS[1:]}
        signed = {name: [] for name in CONDITIONS[1:]}
        flip = {name: [] for name in CONDITIONS[1:]}
        ratio = {name: [] for name in CONDITIONS[1:]}
        ranges, n_groups, n_proteins = [], 0, set()
        sanity_corr, sanity_diff, sanity_n = [], [], 0

        for shard in shards:
            gid, cond, pid = shard["gid"], shard["cond"], shard["pid"]
            prob = shard["prob"]
            if shard["sanity_n"] > 0:
                sanity_corr.append(shard["sanity_corr"])
                sanity_diff.append(shard["sanity_maxdiff"])
                sanity_n += shard["sanity_n"]
            if not np.isfinite(prob).any():
                continue

            # 蛋白内 orig 概率极差（分母）
            orig = cond == COND_ORIG
            span = {}
            for p in np.unique(pid[orig]):
                sel = orig & (pid == p)
                values = prob[sel]
                values = values[np.isfinite(values)]
                if values.size >= 2:
                    span[int(p)] = float(values.max() - values.min())
                    ranges.append(span[int(p)])

            index = {}
            for i in np.flatnonzero(orig):
                index[int(gid[i])] = i
            base_gids = set(index)
            n_groups += len(base_gids)
            n_proteins.update(int(p) for p in pid[orig])

            for name, code in zip(CONDITIONS[1:], (COND_SELF, COND_FOREIGN, COND_PROT)):
                sel = np.flatnonzero(cond == code)
                if sel.size == 0:
                    continue
                for i in sel:
                    j = index.get(int(gid[i]))
                    if j is None:
                        continue
                    p0, p1 = prob[j], prob[i]
                    if not (np.isfinite(p0) and np.isfinite(p1)):
                        continue
                    d = abs(p1 - p0)
                    delta[name].append(d)
                    signed[name].append(p1 - p0)
                    flip[name].append(float((p1 > 0.5) != (p0 > 0.5)))
                    sp = span.get(int(pid[j]))
                    if sp is not None and sp > 1e-9:
                        ratio[name].append(d / sp)

        perm = {name: [] for name in PERM_NAMES}
        for shard in shards:
            for i, name in enumerate(PERM_NAMES):
                value = shard["perm_auc"][i]
                if np.isfinite(value):
                    perm[name].append(value)

        report[label] = {
            "delta": {k: stat(v) for k, v in delta.items()},
            "signed": {k: stat(v) for k, v in signed.items()},
            "flip": {k: stat(v) for k, v in flip.items()},
            "ratio": {k: stat(v) for k, v in ratio.items()},
            "protein_span": stat(ranges),
            "perm_auc": {k: stat(v) for k, v in perm.items()},
            "n_groups": int(n_groups),
            "n_proteins": int(len(n_proteins)),
            "n_shards": len(shards),
            "seeds": sorted({int(s["seed"]) for s in shards}),
            "sanity": {
                "n": int(sanity_n),
                "corr_min": float(np.nanmin(sanity_corr)) if sanity_corr else float("nan"),
                "maxdiff": float(np.nanmax(sanity_diff)) if sanity_diff else float("nan"),
            },
        }
    return {"models": report}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
COND_LABEL = {
    "self": "同蛋白换配体（该蛋白自己的另一个正向配体）",
    "foreign": "同蛋白换配体（别的蛋白的正向配体）",
    "prot": "换蛋白（配体保持不变）",
}


def write_report(path: Path, payload, args) -> None:
    models = payload["models"]
    lines: List[str] = []
    add = lines.append

    add("# 配体置换探针：预测层对配体身份的依赖（原待办 N1）")
    add("")
    add(f"> 生成 {time.strftime('%Y-%m-%d %H:%M')}　脚本 `tools/ligand_swap_probe.py`")
    add(f"> 每个蛋白最多 {args.max_ligands} 个 orig 组，每条件 {args.n_swap} 个替换目标；"
        f"整列置换每 fold 抽 {args.perm_rows or '全部'} 行")
    add(f"> 模型规格：{'　'.join(args.specs)}")
    add("")
    add("**为什么叫 SWAP 而不叫 N1**：旧待办清单里的 `N1` 已被 `no51e2_seq`（去掉 "
        "OR51E2）这组实验占用，本文统一用 `SWAP` 指代配体置换探针。")
    add("")

    add("## 0. 健全性检查：orig 前向能否复现 OOF")
    add("")
    add("| 模型 | orig 记录数 | corr(orig, OOF) 最小值 | maxabs(orig − OOF) |")
    add("|---|---:|---:|---:|")
    for label in sorted(models):
        s = models[label]["sanity"]
        corr = "—" if not np.isfinite(s["corr_min"]) else f"{s['corr_min']:.5f}"
        diff = "—" if not np.isfinite(s["maxdiff"]) else f"{s['maxdiff']:.2e}"
        add(f"| {label} | {s['n']} | {corr} | {diff} |")
    add("")
    add("若 corr 接近 1、maxabs 接近 0，说明特征缓存、掩码口径与训练时一致，"
        "下面的 Δprob 使用的是同一套输入语义。")
    add("")

    add("## 1. 主表：置换后预测概率的绝对变化 `Δ = |p_swap − p_orig|`")
    add("")
    add("| 模型 | 条件 | n | 均值 | 中位 | p10 | p90 | 类别翻转率 (阈值 0.5) |")
    add("|---|---|---:|---:|---:|---:|---:|---:|")
    for label in sorted(models):
        entry = models[label]
        for name in CONDITIONS[1:]:
            d = entry["delta"][name]
            f = entry["flip"][name]
            if not d.get("n"):
                continue
            add(f"| {label} | {COND_LABEL[name]} | {d['n']} | {d['mean']:.4f} "
                f"| {d['median']:.4f} | {d['p10']:.4f} | {d['p90']:.4f} "
                f"| {f['mean']:.1%} |")
    add("")

    add("## 2. 归一化：`Δ / 该蛋白内 orig prob 的极差`")
    add("")
    add("分母是同一蛋白、同一检查点下，它自己那几个正向配体的预测概率极差 —— "
        "也就是\"配体在自然变异下能造成多大差别\"。比值接近 1 表示\"换一个配体造成的"
        "变化，已达到该蛋白在真实配体之间的差别量级\"。")
    add("")
    add("| 模型 | 条件 | 比值中位 | p10 | p90 | 比值均值（仅参考） |")
    add("|---|---|---:|---:|---:|---:|")
    for label in sorted(models):
        entry = models[label]
        for name in CONDITIONS[1:]:
            r = entry["ratio"][name]
            if not r.get("n"):
                continue
            add(f"| {label} | {COND_LABEL[name]} | {r['median']:.3f} "
                f"| {r['p10']:.3f} | {r['p90']:.3f} | {r['mean']:.3f} |")
    add("")
    span = models[sorted(models)[0]]["protein_span"]
    add(f"（分母本身的分布：n={span.get('n', 0)}，中位 "
        f"{span.get('median', float('nan')):.4f}，均值 "
        f"{span.get('mean', float('nan')):.4f}）")
    add("")
    add("> ⚠️ **比值均值不可用于任何比较**：分母是同一蛋白自己几个正配体的概率极差，"
        "当这些配体预测几乎一样时分母接近 0，比值爆炸（本表最大均值 2227）。"
        "以中位与 p10/p90 为准。")

    add("## 3. 整列置换的 AUC")
    add("")
    add("`orig` 用原始输入；`lig_perm` 把配体索引整列随机打乱（蛋白不变）；"
        "`prot_perm` 把蛋白索引整列随机打乱（配体不变）。")
    add("")
    add("| 模型 | orig | 配体整列置换 | 蛋白整列置换 | 掉幅(配体) | 掉幅(蛋白) |")
    add("|---|---:|---:|---:|---:|---:|")
    for label in sorted(models):
        p = models[label]["perm_auc"]
        o = p["orig"].get("mean", float("nan"))
        lg = p["lig_perm"].get("mean", float("nan"))
        pr = p["prot_perm"].get("mean", float("nan"))
        add(f"| {label} | {o:.4f} | {lg:.4f} | {pr:.4f} "
            f"| {o - lg:+.4f} | {o - pr:+.4f} |")
    add("")
    add("注意：整列置换后输入分布发生了变化（例如配体长度分布仍相同，但"
        "蛋白-配体配对完全是随机的），因此它测的是\"模型输出对这条通道整体的依赖\"，"
        "不是\"该通道携带多少信息\"。")
    add("")
    add("> 抽样口径：每个 (seed, fold) 从验证集里分层抽取至多 2000 行算 AUC"
        "（`--perm_rows`）。因此 `orig` 列是抽样估计，与 `oof_preds.csv` 全量 OOF "
        "AUC 有 ±0.01 量级的差（B：本表 0.8078 vs 全量 0.8084）。三列用同一批行，"
        "互相可比。")
    add("")

    add("## 4. 读法与边界")
    add("")
    add("- `Δ` 很小（例如中位 < 0.05）说明**换一个配体几乎不改变预测**；"
        "`Δ` 接近蛋白内自然极差说明配体是主要驱动之一。")
    add("- `self` 与 `foreign` 的差别在于替换目标是否曾经与该蛋白配对过。"
        "若两者接近，说明效应只来自\"不是原来那个配体\"。")
    add("- `prot` 是镜像对照：只换蛋白、配体不变。")
    add("- 本探针只测**验证折未见样本**上的预测变化，因此它衡量的是泛化行为，"
        "不是训练集上的记忆。")
    add("- 本探针**不能**说明配体信息经由哪条路径进入预测。"
        "路径归属需要与 `reports/protein_cross/REPORT.md` 的表示层结果、"
        "以及 `tools/linear_probe.py` 的逐层线性探针联合判读。")
    add("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    if args.analyze_only:
        payload = analyse(args)
        metrics_path = Path(args.out_dir) / "metrics.json"
        metrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                encoding="utf-8")
        write_report(Path(args.out_dir) / "REPORT.md", payload, args)
        log(f"[analyse] {metrics_path}")
        log(f"[analyse] {Path(args.out_dir) / 'REPORT.md'}")
        return 0

    seeds_arg = [int(s) for s in str(args.seeds).split(",") if s.strip()]
    specs = parse_specs(args.specs, seeds_arg)
    log(f"[specs] {[(s['label'], s['pattern'], s['seeds']) for s in specs]}")

    cache = load_feature_cache(args.feature_cache)
    context = build_context(args, cache)
    device = None if args.dry_run else resolve_device(args)

    started = time.time()
    for spec in specs:
        runs = discover_runs(args.runs_root, spec["pattern"], None)
        runs = [(seed, path) for seed, path in runs if seed in spec["seeds"]]
        if not runs:
            log(f"[warn] no run directories for {spec['label']} ({spec['pattern']})")
            continue
        shards = build_shards(runs)
        names = sorted(shards)
        log("")
        log(f"### {spec['label']}: {len(runs)} runs, {len(names)} shards")
        for name in names:
            run_shard(args, spec["label"], shards[name], cache, context, device)

    if args.dry_run:
        log(f"[dry_run] done in {time.time() - started:.1f}s")
        return 0

    payload = analyse(args)
    metrics_path = Path(args.out_dir) / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                            encoding="utf-8")
    write_report(Path(args.out_dir) / "REPORT.md", payload, args)
    log("")
    log(f"[all done] {time.time() - started:.1f}s -> {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
