# -*- coding: utf-8 -*-
"""表示采集与度量的公共层（**内部模块**，不是 CLI 工具）。

被三个新脚本复用：

    tools/pathway_patching.py       通路级 activation patching + 残差流记账
    tools/layerwise_information.py  逐层 (d_eff, I(Z_k;Y)) 轨迹
    tools/discriminative_rank.py    判别有效秩（标签信息分布在几个主方向上）

WHY A SHARED MODULE
-------------------
三个脚本都要做同一件容易做错的事：**按 fold 的 val 行取特征 → 前向 → 在指定位
置挂 hook → 按真实长度池化**。这一步里任何一个细节错（padding 没排除、行索引与
fold 不对应、hook 取到了 tuple 的第 0 项之外）都会产生"看起来合理"的假数字。
集中一处实现，只留一份。

度量方面**刻意不重新发明**：
  * ``effective_rank`` / ``mean_pairwise_cosine`` 直接 re-export
    ``tools/effective_rank.py`` 的实现；
  * ``mi_binormal`` / ``mi_binned`` / ``h_bin`` 直接 re-export
    ``tools/info_theory_probe.py`` 的实现。
理由：这两处已经过了报告核对。第二套定义迟早会漂移，而漂移过的数字在这个仓库里
已经出过两次事故（ceil 分块虚高、分位压窄 4.4×）。

只读：不写任何文件。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
_TOOLS = _ROOT / "tools"
for _p in (str(_ROOT), str(_TOOLS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from attention_extraction import (  # noqa: E402
    build_arch_config,
    load_feature_cache,
    load_model,
    load_run_config,
    log,
)
from extract_multi_attention import (  # noqa: E402
    build_shards,
    discover_runs,
    ensure_key,
)

# 度量：单一来源，不复制实现
from effective_rank import effective_rank, mean_pairwise_cosine  # noqa: E402,F401
from info_theory_probe import h_bin, mi_binned, mi_binormal  # noqa: E402,F401

DEFAULT_RUNS_ROOT = "runs_poolfix"
DEFAULT_SPLIT = "sequence"
DEFAULT_FEATURE_CACHE = "data/Origin_data_features.npz"
DEFAULT_DATASET = "data/Origin_data.csv"


# ---------------------------------------------------------------------------
# 设备
# ---------------------------------------------------------------------------
def resolve_device(gpu: int = 0, device_arg: str = "auto",
                   gpu_fraction: float = 0.35) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        if device_arg == "cuda":
            raise SystemExit("--device cuda requested but CUDA is unavailable")
        log("[warn] CUDA unavailable, using CPU (slow)")
        return torch.device("cpu")
    index = int(gpu)
    count = torch.cuda.device_count()
    if index >= count:
        log(f"[warn] GPU {index} not visible ({count} available); using cuda:0")
        index = 0
    device = torch.device(f"cuda:{index}")
    if 0 < gpu_fraction < 1:
        torch.cuda.set_per_process_memory_fraction(float(gpu_fraction), index)
        log(f"[gpu] {device} capped at {gpu_fraction:.0%}")
    else:
        log(f"[gpu] {device}")
    return device


# ---------------------------------------------------------------------------
# 运行 / 分片
# ---------------------------------------------------------------------------
def resolve_run_dir(runs_root: str, split: str, seed: int,
                    pattern: Optional[str] = None) -> Path:
    """按 seed 找运行目录；同 seed 多个时取排序最后（最新）的一个。"""
    runs = discover_runs(runs_root, split, pattern)
    hit = [d for s, d in runs if s == seed]
    if not hit:
        raise FileNotFoundError(
            f"{runs_root} 下找不到 {split} 的 seed {seed}（pattern={pattern or split + '_cv_seed*'}）")
    return hit[-1]


def shards_for(runs_root: str, split: str, pattern: Optional[str] = None,
               seeds: Optional[Sequence[int]] = None) -> List[Dict[str, object]]:
    """返回 [{'shard','seed','fold','run_dir','val_rows'}, ...]，按 (seed, fold) 排序。"""
    runs = discover_runs(runs_root, split, pattern)
    if seeds is not None:
        keep = {int(s) for s in seeds}
        runs = [(s, d) for s, d in runs if s in keep]
    if not runs:
        raise FileNotFoundError(f"{runs_root} 下没有匹配的运行目录")
    table = build_shards(runs)
    out = []
    for name in sorted(table, key=lambda k: (int(k.split("_")[0][4:]),
                                             int(k.split("_")[1][4:]))):
        body = table[name]
        out.append({"shard": name, **body})
    return out


def load_shard_model(shard: Dict[str, object], cache: Dict[str, object],
                     device: torch.device):
    """按 shard 加载 checkpoint，返回 (model, hidden_dim)。"""
    run_dir: Path = shard["run_dir"]           # type: ignore[assignment]
    fold = int(shard["fold"])                  # type: ignore[arg-type]
    run_config = load_run_config(run_dir)
    arch = build_arch_config(run_config, None)
    checkpoint = run_dir / f"fold_{fold}.pt"
    if not checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    protein_dim = int(ensure_key(cache, "protein").shape[2])
    ligand_dim = int(ensure_key(cache, "ligand").shape[2])
    model = load_model(checkpoint, arch, protein_dim, ligand_dim, device)
    return model, int(arch["hidden_dim"])


# ---------------------------------------------------------------------------
# 取数
# ---------------------------------------------------------------------------
def get_feature_cache(path: str = DEFAULT_FEATURE_CACHE) -> Dict[str, object]:
    return load_feature_cache(path)


def load_labels(cache: Dict[str, object], dataset_path: str = DEFAULT_DATASET) -> np.ndarray:
    resp = cache.get("Responsive")
    if resp is None:
        import pandas as pd

        resp = pd.read_csv(dataset_path, usecols=["Responsive"])["Responsive"].to_numpy()
    return np.asarray(resp, dtype=np.int64)


def batch_slices(rows: np.ndarray, batch_size: int) -> Iterable[np.ndarray]:
    for start in range(0, len(rows), batch_size):
        yield rows[start:start + batch_size]


def get_batch(cache: Dict[str, object], rows: np.ndarray,
              device: torch.device) -> Tuple[torch.Tensor, torch.Tensor,
                                             torch.Tensor, torch.Tensor]:
    """按行索引组装一个 batch：(P, L, protein_mask, ligand_mask)，全部在 device 上。

    ``rows`` 是全局行号；蛋白/配体特征通过 ``*_indices`` 去重索引。
    """
    pind = ensure_key(cache, "protein_indices")[rows]
    lind = ensure_key(cache, "ligand_indices")[rows]
    proteins = ensure_key(cache, "protein")
    ligands = ensure_key(cache, "ligand")
    pmask = ensure_key(cache, "protein_mask")
    lmask = ensure_key(cache, "ligand_mask")
    P = torch.as_tensor(np.asarray(proteins[pind], dtype=np.float32), device=device)
    L = torch.as_tensor(np.asarray(ligands[lind], dtype=np.float32), device=device)
    pm = torch.as_tensor(np.asarray(pmask[pind], dtype=bool), device=device)
    lm = torch.as_tensor(np.asarray(lmask[lind], dtype=bool), device=device)
    return P, L, pm, lm


def pool(tensor: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """(B, L, D) + (B, L) → (B, D)，只在有效位置求平均（与 models.py 同口径）。"""
    m = mask.float().unsqueeze(-1)
    return (tensor * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


def pool_np(feat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    w = mask.astype(np.float64)[..., None]
    return (feat * w).sum(axis=1) / np.maximum(w.sum(axis=1), 1.0)


# ---------------------------------------------------------------------------
# Hook 采集
# ---------------------------------------------------------------------------
class Capture:
    """在若干 nn.Module 上挂 forward hook，把输出张量存进字典。

    ``take`` 指定取返回 tuple 的第几项（注意力层返回 ``(x, weights)``，取 0）。
    """

    def __init__(self) -> None:
        self.store: Dict[str, torch.Tensor] = {}
        self.handles: List[object] = []

    def add(self, key: str, module: torch.nn.Module, take: int = 0) -> "Capture":
        def hook(_m, _i, out):
            self.store[key] = (out[take] if isinstance(out, tuple) else out).detach()

        self.handles.append(module.register_forward_hook(hook))
        return self

    def clear(self) -> None:
        self.store.clear()

    def close(self) -> None:
        for h in self.handles:
            h.remove()                     # type: ignore[attr-defined]
        self.handles.clear()

    def __enter__(self) -> "Capture":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
def auc_of(y: np.ndarray, score: np.ndarray) -> float:
    """AUROC；单类或缺样本时返回 NaN。"""
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y).astype(np.int64)
    score = np.asarray(score, dtype=np.float64)
    keep = np.isfinite(score)
    if keep.sum() < 2 or y[keep].min() == y[keep].max():
        return float("nan")
    return float(roc_auc_score(y[keep], score[keep]))


def safe_mi_binormal(auc: float, p1: float) -> float:
    if not np.isfinite(auc):
        return float("nan")
    return float(mi_binormal(float(np.clip(auc, 1e-6, 1 - 1e-6)), float(p1)))


def ridge_oof_scores(X: np.ndarray, y: np.ndarray, n_folds: int = 5,
                     alpha: float = 10.0, seed: int = 0,
                     groups: Optional[np.ndarray] = None) -> np.ndarray:
    """闭式 ridge 到 0/1 目标，返回样本外打分（长度 = len(y)）。

    X 每折用训练集均值方差标准化。分折方式由 ``groups`` 决定：

    * ``groups=None``（默认）：**行级随机**分折。问的是「表示里有没有标签信息」。
      但注意：行级分折下同一蛋白/同一配体会同时出现在训练与测试集，
      身份可被记忆 ⇒ AUC 会偏高，且**偏高幅度对蛋白、配体不对称**
      （本数据 42917 行 / 1205 蛋白 / 671 SMILES，平均 36 行每蛋白、
      64 行每配体）。因此**跨模态比较时必须用分组分折复核**。
    * ``groups`` 给定时：**分组**分折（``linear_probe.group_kfold_indices``），
      同一组只出现在一侧。这才是「能不能泛化到新的蛋白/配体」的口径。

    注意这里**用** 矩阵乘：``X^T X`` 是 (d,n)@(n,d)，对 d=1024, n=1638 只有
    ~1.7 GFLOP，BLAS 是唯一可行路径。``occlusion_attribution.py`` 里"避开 BLAS"
    那条经验针对的是**逐样本 1×D 小向量**（调用开销主导），不适用于此。
    """
    from linear_probe import group_kfold_indices, kfold_indices

    y = np.asarray(y).astype(np.int64)
    if groups is None:
        folds = kfold_indices(y, n_folds, seed)
    else:
        folds = group_kfold_indices(np.asarray(groups), n_folds, seed)
    scores = np.full(y.size, np.nan, dtype=np.float64)
    for i, test in enumerate(folds):
        train = np.concatenate([f for j, f in enumerate(folds) if j != i])
        if test.size == 0 or train.size == 0 or y[train].min() == y[train].max():
            continue
        # 与 linear_probe.ridge_probe 同口径（训练集标准化 + 闭式解），
        # 但回传连续打分而不是 argmax —— 这里要比 AUC，不是比分对率。
        Xtr = X[train].astype(np.float64)
        mu = Xtr.mean(axis=0)
        sd = Xtr.std(axis=0) + 1e-8
        Xtr = (Xtr - mu) / sd
        Xte = (X[test].astype(np.float64) - mu) / sd
        gram = Xtr.T @ Xtr
        gram += alpha * np.eye(gram.shape[0])
        cross = Xtr.T @ y[train].astype(np.float64)
        w = np.linalg.solve(gram, cross)
        scores[test] = Xte @ w
    return scores


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def seed_list(text: str) -> List[int]:
    return [int(x) for x in str(text).split(",") if x.strip()]
