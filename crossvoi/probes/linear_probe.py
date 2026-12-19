# -*- coding: utf-8 -*-
"""逐层线性探针：配体身份信息在哪一层还能被线性读出？（原待办 N2）

WHY THIS EXISTS
---------------
``reports/protein_cross/REPORT.md`` 已测出两个交叉注意力方向的**权重**与**纯交叉
贡献向量**都不携带配体身份（秩分离 AUC 0.506–0.519），而 ``tools/ligand_swap_probe.py``
测出**预测**对配体高度敏感（Δprob 中位约 0.19，类别翻转率约 34%）。两条结论并列，
中间缺一环：配体信息在**表示层**的哪一步进入 / 丢失。

余弦可分性只是线性可分性的一个受限形式（固定为缩放点积）。本脚本用**学到的线性
映射**重新问同一个问题，并把同一套指标跑遍从原始编码器输出到池化向量的每一层，
使层与层之间可比。

七个被探针的表示
----------------
| 名称 | 来源 | 维度 |
|---|---|---|
| `ligand_input` | ChemBERTa 输出，掩码平均（模型**未**触碰） | 384 |
| `ligand_x` | `ligand_projection` 输出，掩码平均 | 256 |
| `ligand_self` | 末层 `ligand_self_attn` 输出，掩码平均 | 256 |
| `cross_ligand_x` | 末层 `ligand_cross_attn` 输出（**池化前**），掩码平均 | 256 |
| `ligand_pooled` | 掩码平均池化结果（模型实际喂给 `fc` 的配体向量） | 256 |
| `cross_protein_x` | 末层 `protein_cross_attn` 输出（池化前），掩码平均 | 256 |
| `protein_pooled` | 蛋白侧池化结果 | 256 |

``ligand_input`` 是"理论上限"参照：如果连它都无法线性解码配体 ID，那么探针本身
（或标签定义）有问题，而不是模型丢了信息。``protein_pooled`` 是阳性对照。

三个指标
--------
1. **配体 ID top-1，随机 5 折（按行）**：允许利用蛋白身份这个捷径。
2. **配体 ID top-1，GroupKFold by protein**：测试折的蛋白在训练折里完全没出现过。
   此时只有当**同一配体也被其他蛋白共享**时才有意义；脚本会报覆盖率。
   (1) 与 (2) 的落差就是"蛋白身份捷径"贡献的大小。
3. **蛋白 ID top-1，随机 5 折**：同一探针的阳性对照，证明实现正确、且该层确实
   线性编码了身份。

分类器：Ridge 回归到 one-hot + argmax（闭式解，无收敛问题，在 256 维/2 千样本上
比 multinomial logistic 稳定）。每折用训练集的均值方差做标准化，``alpha=10``。

数据口径
--------
只用**阳性行**（2,319 行 / 542 蛋白 / 462 配体）。阴性行的配体标签同样真实，但混入
会让"配体 ID"与"是否响应"纠缠；本脚本把阴性留在 swap 探针里，这里只问身份。

每个 seed 的 5 个 fold checkpoint 合起来恰好覆盖全部行（每行只被一个 fold 的
checkpoint 处理），所以每个 seed 得到一套完整表示，5 个 seed 是 5 次独立重复。

注意：`sequence` 划分按序列聚类分折，**同一蛋白的所有行必然在同一 fold**，因此
"表示来自哪个 checkpoint"与"蛋白身份"完全共线。这也是为什么 GroupKFold by protein
的划分不能与 fold 交叉使用，脚本只用表示本身做重新分组。

USAGE
-----
    python tools/linear_probe.py --dry_run
    python tools/linear_probe.py --seeds 1 --out_dir tmp/lp_smoke
    python tools/linear_probe.py --out_dir reports/linear_probe
    python tools/linear_probe.py --analyze_only --out_dir reports/linear_probe

OUTPUTS
-------
``<out_dir>/shards/seed<S>_fold<K>.npz``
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

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from crossvoi.core.adapter import true_length  # noqa: E402,F401
from crossvoi.core.data import load_feature_cache  # noqa: E402,F401
from crossvoi.core.model import (  # noqa: E402,F401
    build_arch_config,
    load_model,
    load_run_config,
    log,
)
from crossvoi.probes.attention_extract import (  # noqa: E402
    ProgressBar,
    build_shards,
    discover_runs,
    ensure_key,
)
from crossvoi.core.schema import build_manifest, write_manifest  # noqa: E402

DEFAULT_RUNS_ROOT = "runs_poolfix"
DEFAULT_SPLIT = "sequence"
DEFAULT_FEATURE_CACHE = "data/Origin_data_features.npz"
DEFAULT_DATASET = "data/Origin_data.csv"
DEFAULT_OUT_DIR = "reports/linear_probe"

LAYERS = (
    "ligand_input",
    "ligand_x",
    "ligand_self",
    "cross_ligand_x",
    "ligand_pooled",
    "cross_protein_x",
    "protein_pooled",
)
LIGAND_LAYERS = ("ligand_input", "ligand_x", "ligand_self", "cross_ligand_x",
                 "ligand_pooled")
PROTEIN_LAYERS = ("cross_protein_x", "protein_pooled")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="逐层线性探针：配体身份在哪一层可线性读出",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--runs_root", default=DEFAULT_RUNS_ROOT)
    p.add_argument("--split", default=DEFAULT_SPLIT)
    p.add_argument("--run_pattern", default=None)
    p.add_argument("--feature_cache", default=DEFAULT_FEATURE_CACHE)
    p.add_argument("--dataset_path", default=DEFAULT_DATASET)
    p.add_argument("--out_dir", default=DEFAULT_OUT_DIR)

    p.add_argument("--seeds", default="1,2,3,4,5")
    p.add_argument("--limit", type=int, default=0,
                   help="每个 shard 只处理前 N 个蛋白（0 = 全部），冒烟用")
    p.add_argument("--alpha", type=float, default=10.0, help="Ridge 正则强度")
    p.add_argument("--n_folds", type=int, default=5, help="探针内部的交叉验证折数")

    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--gpu_fraction", type=float, default=0.35)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_minutes", type=float, default=0.0)
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--analyze_only", action="store_true")
    p.add_argument("--dry_run", action="store_true")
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
    return {
        "protein_of_row": protein_of_row,
        "ligand_of_row": ligand_of_row,
        "responsive": np.asarray(responsive, dtype=np.int64),
    }


def masked_mean_np(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    weight = mask.astype(np.float64)[..., None]
    denom = np.maximum(weight.sum(axis=1), 1.0)
    return (x * weight).sum(axis=1) / denom


# ---------------------------------------------------------------------------
# One shard
# ---------------------------------------------------------------------------
def run_shard(args, info, cache, context, device) -> Optional[Path]:
    seed, fold = int(info["seed"]), int(info["fold"])
    shard_name = f"seed{seed}_fold{fold}"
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
    responsive = context["responsive"]

    val_rows = np.asarray(info["val_rows"], dtype=np.int64)
    val_rows = val_rows[responsive[val_rows] == 1]  # 只保留阳性行
    if val_rows.size == 0:
        log(f"[warn] {shard_name}: no positive rows in this fold")
        return None
    if 0 < args.limit:
        keep_pid = np.unique(context["protein_of_row"][val_rows])[:args.limit]
        val_rows = val_rows[np.isin(context["protein_of_row"][val_rows], keep_pid)]

    pid = context["protein_of_row"][val_rows]
    lig = context["ligand_of_row"][val_rows]

    log("")
    log("=" * 78)
    log(f"shard {shard_name}  run={info['run_dir'].name}  "
        f"rows={val_rows.size}  proteins={len(np.unique(pid))}")

    if args.dry_run:
        log(f"[dry_run] {val_rows.size} forwards -> {final_path}")
        return None

    run_config = load_run_config(info["run_dir"])
    arch = build_arch_config(run_config, None)
    checkpoint = info["run_dir"] / f"fold_{fold}.pt"
    if not checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    hidden = int(arch["hidden_dim"])
    model = load_model(checkpoint, arch, proteins.shape[2], ligands.shape[2], device)

    import torch

    captured: Dict[str, object] = {}

    def make_hook(key):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            captured[key] = tensor.detach()
        return hook

    handles = [model.ligand_projection.register_forward_hook(make_hook("ligand_x"))]
    if len(model.ligand_self_attn) > 0:
        handles.append(model.ligand_self_attn[-1].register_forward_hook(
            make_hook("ligand_self")))
    if len(model.ligand_cross_attn) > 0:
        handles.append(model.ligand_cross_attn[-1].register_forward_hook(
            make_hook("cross_ligand_x")))
    if len(model.protein_cross_attn) > 0:
        handles.append(model.protein_cross_attn[-1].register_forward_hook(
            make_hook("cross_protein_x")))
    handles.append(model.classifier[0].register_forward_hook(
        make_hook("combined")))

    collected: Dict[str, List[np.ndarray]] = {name: [] for name in LAYERS}
    batch = max(int(args.batch_size), 1)
    deadline = time.time() + args.max_minutes * 60.0 if args.max_minutes > 0 else None
    bar = ProgressBar("probe", val_rows.size, interval=max(val_rows.size // 10, 20))

    kept_rows: List[int] = []
    try:
        for start in range(0, val_rows.size, batch):
            if deadline is not None and time.time() > deadline:
                log("\n[timeout] budget reached; stopping this shard")
                break
            rows = val_rows[start:start + batch]
            idx_p = context["protein_of_row"][rows]
            idx_l = context["ligand_of_row"][rows]
            pmask = np.asarray(protein_mask[idx_p], dtype=bool)
            lmask = np.asarray(ligand_mask[idx_l], dtype=bool)
            with torch.no_grad():
                model(
                    torch.from_numpy(np.asarray(proteins[idx_p],
                                                dtype=np.float32)).to(device),
                    torch.from_numpy(np.asarray(ligands[idx_l],
                                                dtype=np.float32)).to(device),
                    torch.from_numpy(pmask).to(device),
                    torch.from_numpy(lmask).to(device),
                )

            lm = torch.from_numpy(lmask).to(device)
            pm = torch.from_numpy(pmask).to(device)

            def pool(tensor, mask):
                m = mask.float().unsqueeze(-1)
                return ((tensor * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0))

            collected["ligand_input"].append(masked_mean_np(
                np.asarray(ligands[idx_l], dtype=np.float32), lmask).astype(np.float32))
            collected["ligand_x"].append(
                pool(captured["ligand_x"], lm).float().cpu().numpy())
            collected["ligand_self"].append(
                pool(captured.get("ligand_self", captured["ligand_x"]), lm)
                .float().cpu().numpy())
            collected["cross_ligand_x"].append(
                pool(captured.get("cross_ligand_x", captured["ligand_x"]), lm)
                .float().cpu().numpy())
            combined = captured["combined"].float().cpu().numpy()
            collected["ligand_pooled"].append(combined[:, hidden:])
            collected["cross_protein_x"].append(
                pool(captured.get("cross_protein_x", captured["ligand_x"]), pm)
                .float().cpu().numpy() if "cross_protein_x" in captured
                else np.zeros((len(rows), hidden), dtype=np.float32))
            collected["protein_pooled"].append(combined[:, :hidden])
            kept_rows.extend(int(r) for r in rows)
            bar.update(len(rows))
    finally:
        bar.close()
        for handle in handles:
            handle.remove()

    if not kept_rows:
        log("[warn] no rows collected")
        return None

    payload = {
        "pid": context["protein_of_row"][np.asarray(kept_rows)].astype(np.int32),
        "lig": context["ligand_of_row"][np.asarray(kept_rows)].astype(np.int32),
        "row": np.asarray(kept_rows, dtype=np.int32),
        "seed": np.int32(seed),
        "fold": np.int32(fold),
    }
    for name in LAYERS:
        payload[f"vec_{name}"] = np.concatenate(collected[name]).astype(np.float32)
    np.savez_compressed(final_path, **payload)
    log(f"[write] {final_path}  ({len(kept_rows)} rows)")
    return final_path


# ---------------------------------------------------------------------------
# Linear probe
# ---------------------------------------------------------------------------
def ridge_probe(X: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray,
                alpha: float) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form ridge to one-hot, returns (classes, predictions)."""
    Xtr = X[train].astype(np.float64)
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0) + 1e-8
    Xtr = (Xtr - mu) / sd
    Xte = (X[test].astype(np.float64) - mu) / sd

    classes, inverse = np.unique(y[train], return_inverse=True)
    target = np.zeros((train.size, classes.size), dtype=np.float64)
    target[np.arange(train.size), inverse] = 1.0

    # (D, D) system: W = (XᵀX + αI)⁻¹ XᵀY
    gram = np.zeros((Xtr.shape[1], Xtr.shape[1]), dtype=np.float64)
    for i in range(Xtr.shape[0]):           # elementwise outer product, no BLAS gemm
        gram += np.outer(Xtr[i], Xtr[i])
    gram += alpha * np.eye(gram.shape[0])
    cross = np.zeros((Xtr.shape[1], classes.size), dtype=np.float64)
    for c in range(classes.size):
        cross[:, c] = (Xtr * target[:, c][:, None]).sum(axis=0)
    weights = np.linalg.solve(gram, cross)
    scores = Xte @ weights
    return classes, classes[np.argmax(scores, axis=1)]


def kfold_indices(y: np.ndarray, n_folds: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(y.size)
    return [np.sort(part) for part in np.array_split(order, n_folds)]


def group_kfold_indices(groups: np.ndarray, n_folds: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    uniq = uniq[rng.permutation(uniq.size)]
    buckets: List[List[np.ndarray]] = [[] for _ in range(n_folds)]
    sizes = np.zeros(n_folds, dtype=np.int64)
    for g in uniq:
        target = int(np.argmin(sizes))
        rows = np.flatnonzero(groups == g)
        buckets[target].append(rows)
        sizes[target] += rows.size
    return [np.sort(np.concatenate(b)) if b else np.asarray([], dtype=np.int64)
            for b in buckets]


def evaluate(X: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: List[np.ndarray],
             alpha: float, restrict_to_known: bool,
             permute_seed: Optional[int] = None) -> Dict[str, float]:
    """top-1 accuracy over CV folds; optionally only on classes seen in training.

    ``permute_seed`` shuffles the labels row-wise *before* the same CV is run, giving
    the empirical null (chance level with this class distribution and this scorer).
    """
    if permute_seed is not None:
        y = y.copy()
        y = y[np.random.default_rng(permute_seed).permutation(y.size)]
    correct, total = 0, 0
    class_sizes: List[int] = []
    for i, test in enumerate(folds):
        train = np.concatenate([f for j, f in enumerate(folds) if j != i])
        if test.size == 0 or train.size == 0:
            continue
        classes, pred = ridge_probe(X, y, train, test, alpha)
        if restrict_to_known:
            known = np.isin(y[test], classes)
            if not known.any():
                continue
            correct += int((pred[known] == y[test][known]).sum())
            total += int(known.sum())
        else:
            correct += int((pred == y[test]).sum())
            total += int(test.size)
        class_sizes.append(int(classes.size))
    if total == 0:
        return {"n": 0}
    return {
        "n": int(total),
        "top1": correct / total,
        "chance": float(np.mean([1.0 / c for c in class_sizes])) if class_sizes else float("nan"),
        "n_classes": int(np.mean(class_sizes)) if class_sizes else 0,
    }

def shared_ligand_mask(lig: np.ndarray, pid: np.ndarray) -> np.ndarray:
    """Rows whose ligand appears with >= 2 distinct proteins (the GroupKFold pool)."""
    pairs = np.unique(np.stack([lig, pid], axis=1), axis=0)
    uni, cnt = np.unique(pairs[:, 0], return_counts=True)
    shared = uni[cnt >= 2]
    if shared.size == 0:
        return np.zeros(lig.shape, dtype=bool)
    return np.isin(lig, shared)


def analyse(args, by_seed: Dict[int, Dict[str, np.ndarray]],
            seeds: Sequence[int]) -> Dict[str, object]:
    results: Dict[str, Dict[str, object]] = {name: {} for name in LAYERS}
    coverage: Dict[str, float] = {}

    for name in LAYERS:
        lig_random, lig_random_shared, lig_group, prot_random = [], [], [], []
        lig_null = []

        for seed in seeds:
            if seed not in by_seed:
                continue
            data = by_seed[seed]
            X = data[f"vec_{name}"]
            if not np.isfinite(X).all():
                X = np.nan_to_num(X, nan=0.0)
            lig = data["lig"]
            pid = data["pid"]

            flat = kfold_indices(lig, args.n_folds, seed)
            r = evaluate(X, lig, pid, flat, args.alpha, restrict_to_known=False)
            if r.get("n"):
                lig_random.append(r)

            # Empirical null: same CV / same scorer, but with row-wise shuffled labels.
            r = evaluate(X, lig, pid, flat, args.alpha, restrict_to_known=False,
                         permute_seed=int(seed) + 1000)
            if r.get("n"):
                lig_null.append(r)

            # Same row subset as the grouped evaluation, but random folds:
            # this is the apples-to-apples baseline for the GroupKFold column.
            smask = shared_ligand_mask(lig, pid)
            if smask.sum() > args.n_folds:
                sflat = kfold_indices(lig[smask], args.n_folds, seed)
                r = evaluate(X[smask], lig[smask], pid[smask], sflat,
                             args.alpha, restrict_to_known=False)
                if r.get("n"):
                    lig_random_shared.append(r)

            grouped = group_kfold_indices(pid, args.n_folds, seed)
            r = evaluate(X, lig, pid, grouped, args.alpha, restrict_to_known=True)
            if r.get("n"):
                lig_group.append(r)
                coverage.setdefault("ligand_group", []).append(
                    r["n"] / float(lig.size))

            r = evaluate(X, pid, lig, flat, args.alpha, restrict_to_known=False)
            if r.get("n"):
                prot_random.append(r)

        def agg(items, key):
            values = np.asarray([i[key] for i in items], dtype=np.float64)
            values = values[np.isfinite(values)]
            if values.size == 0:
                return {"n": 0}
            return {"runs": int(values.size), "mean": float(values.mean()),
                    "std": float(values.std()), "min": float(values.min()),
                    "max": float(values.max())}

        results[name] = {
            "ligand_random": agg(lig_random, "top1"),
            "ligand_random_chance": agg(lig_random, "chance"),
            "ligand_random_n": int(np.mean([r["n"] for r in lig_random]))
            if lig_random else 0,
            "ligand_random_classes": agg(lig_random, "n_classes"),
            "ligand_random_shared": agg(lig_random_shared, "top1"),
            "ligand_random_shared_n": int(np.mean([r["n"] for r in lig_random_shared]))
            if lig_random_shared else 0,
            "ligand_null": agg(lig_null, "top1"),
            "ligand_group": agg(lig_group, "top1"),
            "ligand_group_chance": agg(lig_group, "chance"),
            "ligand_group_n": int(np.mean([r["n"] for r in lig_group]))
            if lig_group else 0,
            "ligand_group_classes": agg(lig_group, "n_classes"),
            "protein_random": agg(prot_random, "top1"),
            "protein_chance": agg(prot_random, "chance"),
            "protein_n": int(np.mean([r["n"] for r in prot_random]))
            if prot_random else 0,
        }

    return {"layers": results,
            "coverage": {k: float(np.mean(v)) for k, v in coverage.items()},
            "dims": {name: int(by_seed[seeds[0]][f"vec_{name}"].shape[1])
                     for name in LAYERS} if seeds and seeds[0] in by_seed else {},
            "n_rows": int(by_seed[seeds[0]]["lig"].size) if seeds and seeds[0] in by_seed else 0,
            "n_proteins": int(len(np.unique(by_seed[seeds[0]]["pid"])))
            if seeds and seeds[0] in by_seed else 0,
            "n_ligands": int(len(np.unique(by_seed[seeds[0]]["lig"])))
            if seeds and seeds[0] in by_seed else 0}


def load_shards(out_dir: Path, seeds: Sequence[int]) -> Dict[int, Dict[str, np.ndarray]]:
    by_seed: Dict[int, List[Dict[str, np.ndarray]]] = {s: [] for s in seeds}
    for path in sorted((out_dir / "shards").glob("seed*_fold*.npz")):
        data = np.load(path, allow_pickle=True)
        seed = int(data["seed"])
        if seed not in by_seed:
            continue
        entry = {"pid": np.asarray(data["pid"]), "lig": np.asarray(data["lig"]),
                 "row": np.asarray(data["row"])}
        for name in LAYERS:
            entry[f"vec_{name}"] = np.asarray(data[f"vec_{name}"], dtype=np.float64)
        by_seed[seed].append(entry)

    merged: Dict[int, Dict[str, np.ndarray]] = {}
    for seed, parts in by_seed.items():
        if not parts:
            continue
        keys = parts[0].keys()
        merged[seed] = {k: np.concatenate([p[k] for p in parts]) for k in keys}
        order = np.argsort(merged[seed]["row"])
        merged[seed] = {k: v[order] for k, v in merged[seed].items()}
    return merged


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
LAYER_LABEL = {
    "ligand_input": "`ligand_input`（ChemBERTa 输出，模型未触碰）",
    "ligand_x": "`ligand_x`（`ligand_projection` 之后）",
    "ligand_self": "`ligand_self`（末层 `ligand_self_attn` 之后）",
    "cross_ligand_x": "`cross_ligand_x`（末层 `ligand_cross_attn` 之后，池化前）",
    "ligand_pooled": "`ligand_pooled`（池化后，实际喂给 `fc`）",
    "cross_protein_x": "`cross_protein_x`（末层 `protein_cross_attn` 之后，池化前）",
    "protein_pooled": "`protein_pooled`（蛋白侧池化后）",
}


def write_report(path: Path, payload, args, seeds) -> None:
    layers = payload["layers"]
    lines: List[str] = []
    add = lines.append

    add("# 逐层线性探针：配体身份在哪一层可被线性读出（原待办 N2）")
    add("")
    add(f"> 生成 {time.strftime('%Y-%m-%d %H:%M')}　脚本 `tools/linear_probe.py`")
    add(f"> seeds = {list(seeds)}　Ridge `alpha={args.alpha}`　探针内部 {args.n_folds} 折")
    add(f"> 样本 {payload['n_rows']} 条阳性行　{payload['n_proteins']} 个蛋白　"
        f"{payload['n_ligands']} 个配体")
    add("")
    add("**为什么叫「线性探针」而不叫「N2」**：旧待办清单里的 `N2` 在本系列统一记作 "
        "`PROBE`，以免与实验代号混淆。")
    add("")

    def fmt(entry, key="mean"):
        return "—" if not entry.get(key) else f"{entry[key]:.4f}"

    dims = payload.get("dims", {})
    add("## 1. 主表：配体 ID 的线性可解码性")
    add("")
    add("| 层 | 维度 | 配体 ID top-1<br>（随机 5 折，全部行） | 标签置换零假设 | 倍数 | "
        "配体 ID top-1<br>（随机 5 折，仅共享配体行） | "
        "**配体 ID top-1**<br>（GroupKFold by protein） | 覆盖率 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name in LAYERS:
        r = layers[name]
        top1 = r["ligand_random"].get("mean")
        null = r["ligand_null"].get("mean")
        lift = (top1 / null) if (top1 and null) else float("nan")
        add(f"| {LAYER_LABEL[name]} | {dims.get(name, '—')} "
            f"| {fmt(r['ligand_random'])} | {fmt(r['ligand_null'])} | {lift:.1f}× "
            f"| {fmt(r['ligand_random_shared'])} "
            f"| {fmt(r['ligand_group'])} "
            f"| {(payload['coverage'].get('ligand_group') or 0):.1%} |")
    add("")
    add(f"样本数：随机 5 折（全部行）每折约 {layers[LAYERS[0]]['ligand_random_n']} 条；"
        f"随机 5 折（仅共享配体行）每折约 "
        f"{layers[LAYERS[0]]['ligand_random_shared_n']} 条；"
        f"GroupKFold 每折平均 {layers[LAYERS[0]]['ligand_group_n']} 条"
        "（只保留训练集中出现过的配体类别）。")
    add("")
    add("**第 4 列与第 5 列的差别就是「蛋白身份捷径」**：GroupKFold 让测试蛋白在"
        "训练集里完全不出现，只有该配体也被其他蛋白共享时才可能答对。但 GroupKFold "
        "的测试行被限制在「跨蛋白共享配体」这一子集里，而这批配体本身就是高频配体、"
        "更容易被认出，所以第 5 列**不能**直接和第 3 列比；第 4 列（同样的行子集、"
        "随机分折）才是第 5 列的对照基线。若第 5 列 ≈ 第 4 列，说明该层的配体可解码"
        "性不依赖蛋白身份捷径。")
    add("")
    add("**第 3 列为什么必须报**：462 个类、平均每类约 5 条、且每折总有一些类不在训练"
        "集里，`argmax` 的真空远高于 `1/批类数`。标签置换零假设（同一 CV、同一分类器、"
        "只把标签按行打乱）给出的是该分类器在这份数据上「什么都读不出」时的实测水平。"
        "第 2 列与第 3 列之比才是「表示里到底有多少身份信息」的干净倍数。")
    add("")

    add("## 2. 阳性对照：同一探针读蛋白 ID（随机 5 折）")
    add("")
    add("| 层 | 蛋白 ID top-1 | 随机基线 | 倍数 |")
    add("|---|---:|---:|---:|")
    for name in LAYERS:
        r = layers[name]
        chance = r["protein_chance"].get("mean") or float("nan")
        top1 = r["protein_random"].get("mean") or float("nan")
        ratio = top1 / chance if chance and np.isfinite(chance) else float("nan")
        add(f"| {LAYER_LABEL[name]} | {fmt(r['protein_random'])} "
            f"| {fmt(r['protein_chance'])} | {ratio:.1f}× |")
    add("")
    add("若各层蛋白 ID 都远高于随机基线，说明探针实现正确、表示确实线性编码身份；"
        "此时配体 ID 的读数才有意义。")
    add("")

    add("## 3. 逐步变化：每一步丢掉 / 拿到多少身份信息")
    add("")
    add("按模型前向顺序排列，`Δ` = 下一步 − 上一步（随机 5 折、全部行口径）。")
    add("")
    add("| 计算步 | 配体 ID | 配体 Δ | 蛋白 ID | 蛋白 Δ |")
    add("|---|---:|---:|---:|---:|")
    order = ["ligand_input", "ligand_x", "ligand_self", "cross_ligand_x",
             "ligand_pooled", "cross_protein_x", "protein_pooled"]
    prev_l = prev_p = None
    for name in order:
        r = layers[name]
        lig = r["ligand_random"].get("mean")
        prot = r["protein_random"].get("mean")
        dl = "—" if prev_l is None or lig is None else f"{lig - prev_l:+.4f}"
        dp = "—" if prev_p is None or prot is None else f"{prot - prev_p:+.4f}"
        add(f"| {LAYER_LABEL[name].split('（')[0]} | {fmt(r['ligand_random'])} | {dl} "
            f"| {fmt(r['protein_random'])} | {dp} |")
        if lig is not None:
            prev_l = lig
        if prot is not None:
            prev_p = prot
    add("")
    add("注：`ligand_pooled` → `cross_protein_x` 不是前向关系（两条并联分支），"
        "该行 Δ 无意义。")
    add("")

    add("## 4. 读法与边界")
    add("")
    add("- `ligand_input` 是**理论参照**：模型还没处理它。任何下游层的配体可解码性"
        "高于它都是不可能的（除了同一蛋白身份导致的捷径）。")
    add("- 配体层之间**递减**说明该步在丢弃配体身份；**不递减**说明身份被保留。")
    add("- GroupKFold 列的覆盖率取决于「有多少配体被 ≥2 个蛋白共享」"
        f"（本数据 240/462），覆盖率低时这一列的样本少、方差大。")
    add("- 本探针测的是**线性可解码性**。非线性可解码性（一个小 MLP 能读出但线性读"
        "不出）不在覆盖范围内；反过来，线性读不出是比余弦读不出更强的结论。")
    add("- 探针在 **验证折未见样本** 上取表示，因此读数是泛化表示的性质，不是训练集"
        "记忆。")
    add("- 本探针**不能**说明信息是否被下游使用。可解码 ≠ 被使用；"
        "这与 `reports/protein_cross/REPORT.md` 的「权重/贡献独立 ⇏ 预测独立」是同"
        "一条边界。")
    add("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(args, command=None) -> int:
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]

    if args.analyze_only:
        merged = load_shards(Path(args.out_dir), seeds)
        if not merged:
            raise SystemExit(f"no shards under {args.out_dir}/shards")
        payload = analyse(args, merged, seeds)
        (Path(args.out_dir) / "metrics.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        write_report(Path(args.out_dir) / "REPORT.md", payload, args, seeds)
        _write_manifest(args, payload, seeds, command)
        log(f"[analyse] {Path(args.out_dir) / 'REPORT.md'}")
        return 0

    cache = load_feature_cache(args.feature_cache)
    context = build_context(args, cache)
    device = None if args.dry_run else resolve_device(args)

    runs = discover_runs(args.runs_root, args.split, args.run_pattern)
    runs = [(seed, path) for seed, path in runs if seed in set(seeds)]
    if not runs:
        raise SystemExit("no run directories found")
    shards = build_shards(runs)

    started = time.time()
    for name in sorted(shards):
        run_shard(args, shards[name], cache, context, device)

    if args.dry_run:
        log(f"[dry_run] done in {time.time() - started:.1f}s")
        return 0

    merged = load_shards(Path(args.out_dir), seeds)
    payload = analyse(args, merged, seeds)
    (Path(args.out_dir) / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(Path(args.out_dir) / "REPORT.md", payload, args, seeds)
    log("")
    _write_manifest(args, payload, seeds, command)
    log(f"[all done] {time.time() - started:.1f}s")
    return 0



def _write_manifest(args, payload, seeds, command):
    manifest = build_manifest(
        "linear_probe",
        probe="linear_probe",
        config={
            "split": args.split,
            "run_pattern": args.run_pattern,
            "seeds": list(seeds),
            "alpha": float(args.alpha),
            "n_folds": int(args.n_folds),
            "analyze_only": bool(args.analyze_only),
        },
        inputs={
            "runs_root": str(args.runs_root),
            "feature_cache": str(args.feature_cache),
            "dataset_path": str(args.dataset_path),
        },
        extra={
            "n_rows": payload.get("n_rows"),
            "n_proteins": payload.get("n_proteins"),
            "n_ligands": payload.get("n_ligands"),
            "dims": payload.get("dims", {}),
            "files": ["metrics.json", "REPORT.md"],
        },
        command=command,
    )
    write_manifest(Path(args.out_dir), manifest)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return run(args, command=" ".join(sys.argv))


if __name__ == "__main__":
    raise SystemExit(main())
