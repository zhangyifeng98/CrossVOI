#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""配体编码器替换（ChemBERTa2 -> Morgan）在五个划分上的配对检验。

要回答的问题
------------
「配体侧的细粒度信息不重要」这件事，不能只靠注意力指纹讲（图 4a）。
还要证明**把配体表示整个换掉、下游性能不变**（图 4b）。

为什么不用随机森林那张表
------------------------
``reports/complexity_tradeoff/complexity_combos.csv`` 里已经有
「RF + AA-comp + Morgan」和「RF + AA-comp + ChemBERTa2」等格子，但那一套的
ΔAUROC 在五个划分上**符号来回翻**（AA-comp 上 +0.008 / −0.016 / +0.029 /
−0.036 / −0.006），ProtT5 上 ChemBERTa2 领先最多 0.12。那是「换模型 + 换表示」
两件事混在一起，不能用来支撑「配体不重要」。

这里换一个干净的口径：**同一个模型、同一批超参、同一折划分、同一个种子，
只把配体编码器从 ChemBERTa2 换成 Morgan 指纹**。这样 Δ 只归因于配体表示。

口径
----
* 条形数值 = **pooled out-of-fold AUROC**（与全文其它数字一致）。
* 误差棒   = **五折 AUROC 的标准差**（折间离散度，不是条本身的 SE）。
* 显著性   = 对同一批样本做**按簇**的配对 bootstrap（2000 次，95% 百分位）：
    - ``random``    簇 = 单样本（每行自身独立）
    - ``sequence``  簇 = ``Sequence``（受体）
    - ``smiles``    簇 = ``SMILES``（配体）
    - ``seqsim70``  簇 = ``Sequence``
    - ``ligsim70``  簇 = ``SMILES``
  与 ``tools/cv_report.py`` 的 ``GROUP_COLUMN_BY_SPLIT`` 完全一致。
  按单样本重采样会低估方差，因为同一受体/同一分子的行高度相关。

输出
----
``reports/ligand_encoder/ligand_encoder_swap.csv``

    split,n,morgan_auroc,morgan_fold_sd,chemberta_auroc,chemberta_fold_sd,
    delta,ci_lo,ci_hi,p_value,significant,n_clusters

用法
----
    python tools/ligand_encoder_swap.py
    python tools/ligand_encoder_swap.py --n_boot 5000
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "reports", "ligand_encoder")
DATASET = "data/Origin_data.csv"

SPLITS = ["random", "sequence", "smiles", "seqsim70", "ligsim70"]
SPLIT_LABEL = {
    "random": "random split",
    "sequence": "OR split",
    "smiles": "VOC split",
    "seqsim70": "OR-sim70 split",
    "ligsim70": "VOC-sim70 split",
}

# 主模型（配体 = ChemBERTa2），即 enc_morgan 的对照臂
BASE_GLOB = {
    "random": "random_cv_seed1",
    "sequence": "sequence_cv_seed1",
    "smiles": "smiles_cv_seed1",
    "seqsim70": "seqsim_t70_cv_seed1",
    "ligsim70": "ligsim_t70_cv_seed1",
}
# 配体换成 Morgan 指纹，其余完全相同
MORGAN_GLOB = {s: f"enc_morgan_{s}_cv_seed1" for s in SPLITS}

# 每个划分的独立观测单位（与 cv_report.GROUP_COLUMN_BY_SPLIT 一致）
GROUP_COLUMN = {
    "random": None,
    "sequence": "Sequence",
    "smiles": "SMILES",
    "seqsim70": "Sequence",
    "ligsim70": "SMILES",
}


def log(msg: str) -> None:
    print(f"[ligand_encoder_swap] {msg}", flush=True)


def latest(prefix: str) -> str:
    cands = [c for c in sorted(glob.glob(os.path.join(ROOT, "runs_poolfix",
                                                     prefix + "_*")))
             if os.path.isdir(c) and os.path.exists(os.path.join(c, "metrics.json"))]
    if not cands:
        raise FileNotFoundError(f"no run for {prefix}")
    return cands[-1]


def read_metrics(run_dir: str) -> dict:
    with open(os.path.join(run_dir, "metrics.json")) as fh:
        m = json.load(fh)
    return {
        "run": os.path.basename(run_dir),
        "auroc": float(m["pooled_oof_metrics"]["roc_auc"]),
        "auroc_sd": float(m["std_metrics"]["roc_auc"]),
        "auprc": float(m["pooled_oof_metrics"]["pr_auc"]),
        "auprc_sd": float(m["std_metrics"]["pr_auc"]),
        "n": int(m["pooled_oof_metrics"].get("n_oof", 0)),
    }


def load_oof(run_dir: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(run_dir, "oof_preds.csv"))
    return df.set_index("idx")[["label", "prob"]]


def cluster_codes(idx: np.ndarray, column: str | None,
                  frame: pd.DataFrame) -> np.ndarray:
    """idx -> 连续的簇编号；``None`` 表示每行自成一簇（random 划分）。"""
    if column is None:
        return np.arange(idx.size, dtype=np.int64)
    col = {c.lower(): c for c in frame.columns}[column.lower()]
    values = frame.loc[idx, col].astype(str).to_numpy()
    codes, _ = pd.factorize(values, sort=True)
    return codes.astype(np.int64)


def weighted_auc(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    """带权 AUROC，tie-aware（与 sklearn 的无权版本在 w≡1 时逐位一致）。"""
    order = np.argsort(p, kind="mergesort")
    ps, ys, ws = p[order], y[order], w[order]
    start = np.r_[0, np.flatnonzero(np.diff(ps) != 0) + 1]
    wneg = np.add.reduceat(ws * (1.0 - ys), start)
    wpos = np.add.reduceat(ws * ys, start)
    neg_before = np.cumsum(wneg) - wneg
    num = float(np.sum(wpos * (neg_before + 0.5 * wneg)))
    den = float(wpos.sum() * wneg.sum())
    return num / den if den > 0 else float("nan")


def weighted_ap(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    """带权 AUPRC（average precision），tie-aware、无插值。

    与 ``sklearn.metrics.average_precision_score(sample_weight=w)`` 同一个
    估计量：按分数降序把并列分数合并成一组，第 g 组的贡献 =
    ``wpos_g * cumpos_g / (cumw_g * W)``，也就是 recall 增量 × 该点的
    precision。``w ≡ 1`` 时与 sklearn 逐位一致（见 self-check）。
    """
    order = np.argsort(-p, kind="mergesort")
    ps, ys, ws = p[order], y[order], w[order]
    # bootstrap 的权重有大量 0（未被抽中的行）。必须先把它们剔掉，否则
    # 分数最高的一行若权重为 0，第一组的 cum_all 就是 0，整条 AP 变成 NaN。
    keep = ws > 0
    if not keep.all():
        ps, ys, ws = ps[keep], ys[keep], ws[keep]
    if ps.size == 0 or not ys.any():
        return float("nan")
    start = np.r_[0, np.flatnonzero(np.diff(ps) != 0) + 1]
    wpos = np.add.reduceat(ws * ys, start)
    wtot = np.add.reduceat(ws, start)
    cum_pos = np.cumsum(wpos)
    cum_all = np.cumsum(wtot)
    total = float(cum_pos[-1])
    if total <= 0.0:
        return float("nan")
    return float(np.sum(wpos * (cum_pos / cum_all)) / total)


def paired_boot(y, p_a, p_b, codes, n_boot, rng, metrics=None):
    """按簇配对 bootstrap：同一次重采样同时施加于两个模型。

    ``metrics`` 可以是若干个 ``(名字, 估计量)``，估计量为
    :func:`weighted_auc` 或 :func:`weighted_ap`。所有指标**共用同一批
    重采样**（同一条 ``w``），所以 ΔAUROC 与 ΔAUPRC 的可信区间是在同一组
    簇权重上算出来的，两条可以并列比较；分开抽两次会让两者互相独立、
    各自的区间也无法配对解释。
    """
    if metrics is None:
        metrics = (("auroc", weighted_auc),)
    n_groups = int(codes.max()) + 1
    ones = np.ones_like(y, dtype=float)
    point = {name: fn(y, p_a, ones) - fn(y, p_b, ones)
             for name, fn in metrics}
    draws = {name: np.empty(n_boot, dtype=float) for name, _ in metrics}
    kept = 0
    for _ in range(n_boot):
        multi = np.bincount(rng.integers(0, n_groups, n_groups),
                            minlength=n_groups).astype(float)
        w = multi[codes]
        if w.sum() == 0:
            continue
        ok = True
        vals = {}
        for name, fn in metrics:
            a = fn(y, p_a, w)
            b = fn(y, p_b, w)
            if not (np.isfinite(a) and np.isfinite(b)):
                ok = False
                break
            vals[name] = a - b
        if not ok:
            continue
        for name in draws:
            draws[name][kept] = vals[name]
        kept += 1

    out = {}
    for name in draws:
        d = draws[name][:kept]
        lo, hi = np.percentile(d, [2.5, 97.5])
        p_left = float(np.mean(d <= 0.0))
        p_right = float(np.mean(d >= 0.0))
        out[name] = {
            "delta": point[name],
            "ci_lo": float(lo),
            "ci_hi": float(hi),
            "p_value": min(1.0, 2.0 * min(p_left, p_right)),
            "significant": bool(lo > 0 or hi < 0),
            "n_used": kept,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261116)
    ap.add_argument("--out_dir", default="reports/ligand_encoder")
    a = ap.parse_args()

    frame = pd.read_csv(os.path.join(ROOT, DATASET))
    if "idx" in {c.lower() for c in frame.columns}:
        col = {c.lower(): c for c in frame.columns}["idx"]
        frame = frame.set_index(frame[col].astype(np.int64))
    log(f"dataset {DATASET}: {len(frame)} rows")

    rng = np.random.default_rng(a.seed)
    rows = []
    for split in SPLITS:
        t0 = time.time()
        d_m = latest(MORGAN_GLOB[split])
        d_b = latest(BASE_GLOB[split])
        m_m, m_b = read_metrics(d_m), read_metrics(d_b)
        a_oof, b_oof = load_oof(d_m), load_oof(d_b)
        idx = a_oof.index.intersection(b_oof.index)
        if idx.size != a_oof.index.size or idx.size != b_oof.index.size:
            raise RuntimeError(f"{split}: OOF rows do not align "
                               f"({a_oof.index.size} vs {b_oof.index.size})")
        A, B = a_oof.loc[idx], b_oof.loc[idx]
        if not np.array_equal(A["label"].to_numpy(), B["label"].to_numpy()):
            raise RuntimeError(f"{split}: labels differ between arms")

        codes = cluster_codes(idx.to_numpy(), GROUP_COLUMN[split], frame)
        boot = paired_boot(A["label"].to_numpy().astype(float),
                           A["prob"].to_numpy(float),
                           B["prob"].to_numpy(float),
                           codes, a.n_boot, rng,
                           metrics=(("auroc", weighted_auc),
                                    ("auprc", weighted_ap)))
        bo, bp = boot["auroc"], boot["auprc"]

        # 交叉核对：pooled OOF 指标必须与 metrics.json 一致
        y_true = A["label"].to_numpy(float)
        p_m = A["prob"].to_numpy(float)
        p_b = B["prob"].to_numpy(float)
        ones = np.ones(idx.size)
        for name, fn, key, m_m, m_b in (
                ("AUROC", weighted_auc, "auroc", m_m, m_b),
                ("AUPRC", weighted_ap, "auprc", m_m, m_b)):
            got_m, got_b = fn(y_true, p_m, ones), fn(y_true, p_b, ones)
            assert abs(got_m - m_m[key]) < 1e-6, (split, name, got_m, m_m[key])
            assert abs(got_b - m_b[key]) < 1e-6, (split, name, got_b, m_b[key])

        rows.append({
            "split": split,
            "split_label": SPLIT_LABEL[split],
            "n": int(idx.size),
            "n_clusters": int(codes.max()) + 1,
            "morgan_auroc": f"{m_m['auroc']:.4f}",
            "morgan_auroc_fold_sd": f"{m_m['auroc_sd']:.4f}",
            "chemberta_auroc": f"{m_b['auroc']:.4f}",
            "chemberta_auroc_fold_sd": f"{m_b['auroc_sd']:.4f}",
            "auroc_delta": f"{bo['delta']:+.4f}",
            "auroc_ci_lo": f"{bo['ci_lo']:+.4f}",
            "auroc_ci_hi": f"{bo['ci_hi']:+.4f}",
            "auroc_p_value": f"{bo['p_value']:.4f}",
            "auroc_significant": "yes" if bo["significant"] else "no",
            "morgan_auprc": f"{m_m['auprc']:.4f}",
            "morgan_auprc_fold_sd": f"{m_m['auprc_sd']:.4f}",
            "chemberta_auprc": f"{m_b['auprc']:.4f}",
            "chemberta_auprc_fold_sd": f"{m_b['auprc_sd']:.4f}",
            "auprc_delta": f"{bp['delta']:+.4f}",
            "auprc_ci_lo": f"{bp['ci_lo']:+.4f}",
            "auprc_ci_hi": f"{bp['ci_hi']:+.4f}",
            "auprc_p_value": f"{bp['p_value']:.4f}",
            "auprc_significant": "yes" if bp["significant"] else "no",
            "replicates": bo["n_used"],
        })
        log(f"{split:9s} AUROC Morgan {m_m['auroc']:.4f} ChemBERTa2 "
            f"{m_b['auroc']:.4f}  d={bo['delta']:+.4f} "
            f"[{bo['ci_lo']:+.4f},{bo['ci_hi']:+.4f}] "
            f"{'SIG' if bo['significant'] else 'ns'}  |  "
            f"AUPRC Morgan {m_m['auprc']:.4f} ChemBERTa2 {m_b['auprc']:.4f} "
            f" d={bp['delta']:+.4f} "
            f"[{bp['ci_lo']:+.4f},{bp['ci_hi']:+.4f}] "
            f"{'SIG' if bp['significant'] else 'ns'}  "
            f"({int(codes.max()) + 1} clusters, {time.time() - t0:.1f}s)")

    out_dir = os.path.join(ROOT, a.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "ligand_encoder_swap.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    log(f"wrote {os.path.relpath(out, ROOT)}")

    deltas = np.array([float(r["auroc_delta"]) for r in rows])
    log(f"AUROC delta range {deltas.min():+.4f} .. {deltas.max():+.4f}  "
        f"mean {deltas.mean():+.4f}  |  significant in "
        f"{sum(r['auroc_significant'] == 'yes' for r in rows)}/{len(rows)}")
    pr = np.array([float(r["auprc_delta"]) for r in rows])
    log(f"AUPRC delta range {pr.min():+.4f} .. {pr.max():+.4f}  "
        f"mean {pr.mean():+.4f}  |  significant in "
        f"{sum(r['auprc_significant'] == 'yes' for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
