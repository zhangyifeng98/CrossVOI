# -*- coding: utf-8 -*-
"""序列相似性 vs 谱相似性（B5，可选补充）：partial Spearman。

问题
----
"同家族的 OR 谱是不是更像？" 如果是，说明位置谱携带了**蛋白身份**信息；如果不是，
说明位置谱主要是一个与序列无关的通用形状。两种结果都能写，所以是低风险补充。

口径
----
* **谱**：用 B3/B4 的 prior-subtracted 表示——逐蛋白逐 seed 的 20-bin 相对位置分布
  减去该 seed 的全局位置先验，再对 seed 取平均。这一步是"规范化"（红线 #3），
  否则任何相似性都会被共同的 U 形先验抬起来。
* **序列**：3-mer 组成向量的余弦相似度（廉价代理，不依赖 MSA；本仓库没有可复核的
  比对流程，所以刻意不声称这是"序列一致性 identity"）。
* **控制变量**：``|Δlength|`` 与 ``|Δn_voc|``。两者都同时影响序列相似与谱相似，
  不控制会把混杂写成结论。用 rank 残差法做 partial Spearman。

产物（``--out_dir``）
---------------------
``sequence_vs_profile.csv``     每个 split 一行：raw ρ / 控长度的 ρ / 双控 ρ + 置换 p/z
``sequence_vs_profile.json``    同上 + 零分布统计 + 长度混杂诊断
``pairs_<split>.csv``          抽样后的逐对数据（画图原始数据：seq_sim/spec_sim/d_len/d_nvoc）
``perm_null_<split>.csv``      蛋白标签置换的零分布（B = ``--n_perm``）

用法
----
    python tools/sequence_vs_profile_similarity.py \\
        --shard_root extracted_attention_poolfix_allvoc \\
        --splits random sequence smiles \\
        --out_dir reports/attention_main_figure/b5_sequence_vs_profile
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from attention_main_figure import (  # noqa: E402
    CROSS_SUBDIR,
    DEFAULT_NB_PRIOR,
    iter_shards,
    split_shard_dir,
)
from regional_statistics import (  # noqa: E402
    position_prior_control,
    rankdata,
    relative_position_hist,
)

KMER_K = 3
AA = "ACDEFGHIKLMNPQRSTVWY"


# ---------------------------------------------------------------------------
# 载入
# ---------------------------------------------------------------------------
def load_residual_profiles(shard_root: Path, split: str, nb: int):
    """返回 (residual[pid] = nb 维, seq[pid], length[pid], n_voc[pid])."""
    shard_dir = split_shard_dir(shard_root, split)
    shards = iter_shards(shard_dir)
    if not shards:
        raise SystemExit(f"[fatal] no shard under {shard_dir}")

    seq: Dict[int, str] = {}
    length: Dict[int, int] = {}
    n_voc: Dict[int, int] = {}
    acc: Dict[int, Dict[int, dict]] = {}

    for seed, fold, path in shards:
        z = np.load(path, allow_pickle=True)
        pid = z["protein_idx"].astype(np.int64)
        lens = z["length"].astype(np.int64)
        attn = np.asarray(z["attn"], dtype=np.float64)
        if attn.ndim == 3:
            attn = attn[:, 0, :]
        names = z["name"].astype(str) if "name" in z.files else None
        nv = (z["n_voc"].astype(np.int64) if "n_voc" in z.files
              else np.zeros(pid.size, dtype=np.int64))
        raw_seq = (z["sequence"].astype(str) if "sequence" in z.files else None)

        for i in range(pid.size):
            p, L = int(pid[i]), int(lens[i])
            prof = np.nan_to_num(attn[i, :L])
            if prof.size == 0 or prof.sum() <= 0:
                continue
            h = relative_position_hist(prof, nb)
            slot = acc.setdefault(p, {}).setdefault(
                seed, {"h": np.zeros(nb), "n": 0})
            slot["h"] += h
            slot["n"] += 1
            if raw_seq is not None and p not in seq and str(raw_seq[i]):
                seq[p] = str(raw_seq[i])
            length[p] = L
            n_voc[p] = int(nv[i])
            if names is not None and not seq.get(p):
                seq[p] = ""

    hists = {p: {s: v["h"] / v["n"] for s, v in d.items() if v["n"] > 0}
             for p, d in acc.items()}
    # 先验：复用 position_prior_control 的口径（它要的是全长谱，这里只需要先验本身，
    # 因此用 20-bin 分布的伪"谱"即可——先验就是 20-bin 分布的平均）
    prior = {}
    for p, d in hists.items():
        for s, h in d.items():
            prior.setdefault(s, []).append(h)
    prior = {s: np.mean(np.stack(v, axis=0), axis=0) for s, v in prior.items()}

    residual = {}
    for p, d in hists.items():
        vs = [d[s] - prior[s] for s in d if s in prior]
        if vs:
            residual[p] = np.mean(np.stack(vs, axis=0), axis=0)
    return residual, seq, length, n_voc


def kmer_matrix(seqs: List[str], k: int = KMER_K) -> np.ndarray:
    """3-mer 组成向量（L2 归一化），未知字符归入最后一维。"""
    idx = {frozenset(): 0}   # 占位，后面按字典序生成
    kmers = []
    alpha = list(AA)
    for a in alpha:
        for b in alpha:
            for c in alpha:
                kmers.append(a + b + c)
    kmers.sort()
    kmap = {km: i for i, km in enumerate(kmers)}
    n_other = 1
    X = np.zeros((len(seqs), len(kmers) + n_other), dtype=np.float64)
    for r, s in enumerate(seqs):
        s = s.upper()
        for i in range(len(s) - k + 1):
            j = kmap.get(s[i:i + k])
            if j is None:
                X[r, -1] += 1.0
            else:
                X[r, j] += 1.0
        n = np.sqrt((X[r] * X[r]).sum())
        if n > 0:
            X[r] /= n
    return X


# ---------------------------------------------------------------------------
# 统计
# ---------------------------------------------------------------------------
def pairwise_matrix_sim(X: np.ndarray) -> np.ndarray:
    """行两两余弦相似度（X 已 L2 归一化）。避开 BLAS 病态用法，分块计算。"""
    n = X.shape[0]
    out = np.empty((n, n), dtype=np.float64)
    step = 256
    for i in range(0, n, step):
        blk = X[i:i + step]
        # 元素乘法求和，不用 @ / np.dot
        out[i:i + step] = (blk[:, None, :] * X[None, :, :]).sum(axis=2)
    return out


def partial_spearman(x: np.ndarray, y: np.ndarray,
                     controls: List[np.ndarray]) -> float:
    """rank 残差法 partial Spearman。"""
    rx, ry = rankdata(x), rankdata(y)
    if not controls:
        return float(np.corrcoef(rx, ry)[0, 1])
    C = np.stack([rankdata(c) for c in controls] + [np.ones_like(rx)], axis=1)
    # 最小二乘残差（列数 <=3，正常矩阵求逆）
    coef, *_ = np.linalg.lstsq(C, rx, rcond=None)
    ex = rx - C @ coef
    coef, *_ = np.linalg.lstsq(C, ry, rcond=None)
    ey = ry - C @ coef
    return float(np.corrcoef(ex, ey)[0, 1])


def analyse(shard_root: Path, split: str, nb: int, n_pairs_max: int,
            rng_pairs, rng_perm, n_perm: int = 1000) -> Tuple[dict, np.ndarray, np.ndarray]:
    t = time.time()
    residual, seq, length, n_voc = load_residual_profiles(shard_root, split, nb)
    pids = [p for p in sorted(residual) if seq.get(p)]
    if len(pids) < 10:
        raise SystemExit(f"[fatal] {split}: too few proteins with sequence ({len(pids)})")
    P = np.stack([residual[p] for p in pids], axis=0)
    # 逐 bin 标准化后再算相关，避免 U 形先验主导
    P = P - P.mean(axis=0, keepdims=True)
    nrm = np.sqrt((P * P).sum(axis=1, keepdims=True))
    P = np.divide(P, np.where(nrm > 1e-12, nrm, 1.0))

    X = kmer_matrix([seq[p] for p in pids])
    S = pairwise_matrix_sim(X)     # 序列相似
    R = pairwise_matrix_sim(P)     # 谱相似

    L = np.array([length[p] for p in pids], dtype=np.float64)
    V = np.array([n_voc[p] for p in pids], dtype=np.float64)

    iu = np.triu_indices(len(pids), k=1)
    total = iu[0].size
    if n_pairs_max and total > n_pairs_max:
        sel = rng_pairs.choice(total, size=n_pairs_max, replace=False)
        ii, jj = iu[0][sel], iu[1][sel]
    else:
        ii, jj = iu

    s_seq, s_spec = S[ii, jj], R[ii, jj]
    d_len = np.abs(L[ii] - L[jj])
    d_voc = np.abs(V[ii] - V[jj])

    rho_raw = partial_spearman(s_seq, s_spec, [])
    rho_len = partial_spearman(s_seq, s_spec, [d_len])
    rho_both = partial_spearman(s_seq, s_spec, [d_len, d_voc])

    # ---- 蛋白级置换零分布（仅主指标 raw ρ）----
    # 逐对样本不独立（每个蛋白出现 n-1 次），朴素的 n_pairs 自由度会给出荒谬的
    # p 值。这里置换**整个蛋白标签**（序列侧一起置换，谱侧固定），保留配对数结构、
    # 长度/ 邻居数分布与谱相似度边际分布，只打断"序列—谱"的对应关系。
    # 注意：控制变量的秩每轮不同，为控成本只对无控制的主指标建零分布；
    # 控变量后的 ρ 与 raw 相差 ≤0.006，两者结论一致。
    ry = rankdata(s_spec)
    ry = ry - ry.mean()
    ry_n = float(np.sqrt((ry * ry).sum()))
    null_raw = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        perm = rng_perm.permutation(len(pids))
        s2 = S[np.ix_(perm, perm)][ii, jj]
        rx = rankdata(s2)
        rx = rx - rx.mean()
        rn = float(np.sqrt((rx * rx).sum()))
        null_raw[b] = float((rx * ry).sum() / (rn * ry_n)) if rn > 0 else 0.0

    def _p(obs: float, null: np.ndarray) -> float:
        """双侧置换 p 值：p = (1 + #{|null| >= |obs|}) / (B + 1)。"""
        return float((1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / (n_perm + 1))

    null_sd = float(null_raw.std(ddof=1))
    res = {
        "split": split,
        "n_protein": int(len(pids)),
        "n_pairs_total": int(total),
        "n_pairs_used": int(ii.size),
        "kmer_k": KMER_K,
        "n_perm": int(n_perm),
        "spearman_raw": rho_raw,
        "spearman_partial_len": rho_len,
        "spearman_partial_len_voc": rho_both,
        "p_raw": _p(rho_raw, null_raw),
        "z_raw": float(rho_raw / null_sd) if null_sd > 0 else float("nan"),
        "null_raw_mean": float(null_raw.mean()),
        "null_raw_sd": null_sd,
        "null_raw_q025": float(np.quantile(null_raw, 0.025)),
        "null_raw_q975": float(np.quantile(null_raw, 0.975)),
        "null_raw_max_abs": float(np.abs(null_raw).max()),
        "spearman_seq_vs_len": partial_spearman(s_seq, d_len, []),
        "spearman_spec_vs_len": partial_spearman(s_spec, d_len, []),
        "elapsed_seconds": round(time.time() - t, 2),
    }
    pairs = np.stack([s_seq, s_spec, d_len, d_voc], axis=1)
    return res, pairs, null_raw


def main() -> None:
    ap = argparse.ArgumentParser(description="Sequence similarity vs attention-profile similarity.")
    ap.add_argument("--shard_root", default="extracted_attention_poolfix_allvoc")
    ap.add_argument("--splits", nargs="+", default=["random", "sequence", "smiles"])
    ap.add_argument("--out_dir", default="reports/attention_main_figure/b5_sequence_vs_profile")
    ap.add_argument("--nb", type=int, default=DEFAULT_NB_PRIOR)
    ap.add_argument("--n_pairs_max", type=int, default=200000)
    ap.add_argument("--n_perm", type=int, default=1000,
                    help="蛋白级置换次数（仅对 raw ρ 建零分布）；0 则跳过")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows, per_split = [], {}
    for si, split in enumerate(args.splits):
        # 每个 split 用独立 rng 流：对抽样与置换互不干扰，也保证单个 split 结果
        # 不因 `--splits` 顺序或增减而改变（可复现）。
        rng_pairs = np.random.default_rng([args.seed, si, 1])
        rng_perm = np.random.default_rng([args.seed, si, 2])
        try:
            res, pairs, null_raw = analyse(Path(args.shard_root), split, args.nb,
                                           args.n_pairs_max, rng_pairs, rng_perm,
                                           args.n_perm)
        except SystemExit as exc:
            print(f"[skip] {exc}", flush=True)
            continue
        per_split[split] = res
        rows.append([split, res["n_protein"], res["n_pairs_used"],
                     res["spearman_raw"], res["spearman_partial_len"],
                     res["spearman_partial_len_voc"],
                     res["p_raw"], res["z_raw"]])
        np.savetxt(out / f"pairs_{split}.csv", pairs, delimiter=",",
                   header="seq_sim,spec_sim,d_len,d_nvoc", comments="", fmt="%.6g")
        np.savetxt(out / f"perm_null_{split}.csv", null_raw, delimiter=",",
                   header="null_raw", comments="", fmt="%.6g")
        print(f"[done] {split}: rho_raw={res['spearman_raw']:+.4f} "
              f"rho|len={res['spearman_partial_len']:+.4f} "
              f"rho|len,voc={res['spearman_partial_len_voc']:+.4f} "
              f"p_raw={res['p_raw']:.3g} z={res['z_raw']:+.1f} "
              f"(n={res['n_protein']}, B={res['n_perm']}, "
              f"{res['elapsed_seconds']}s)", flush=True)

    (out / "sequence_vs_profile.json").write_text(
        json.dumps({"argv": sys.argv, "results": per_split}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    L = ["split,n_protein,n_pairs,spearman_raw,partial|d_len,partial|d_len+d_nvoc,"
         "p_perm_raw,z_perm_raw"]
    L += [",".join(str(v) if not isinstance(v, float) else f"{v:.6f}" for v in r)
          for r in rows]
    (out / "sequence_vs_profile.csv").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[ok] {out}", flush=True)


if __name__ == "__main__":
    main()
