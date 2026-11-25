#!/usr/bin/env python
"""protein_encoder_swap.py — 蛋白编码器替换的配对 bootstrap（附图数据源）。

问题
----
论文正文已经用「配体编码器 ChemBERTa2 → Morgan」说明配体表示无关（图 4b）。
蛋白侧还有一个平行的问题：**换成另一个蛋白语言模型，下游性能变不变？**

本脚本把同一网络、同一超参、同一折划分、同一 seed 下的三个蛋白编码器
（ProtT5 / ESM-2 / ProtBERT）放在一起，配体侧一律固定 ChemBERTa2，
用**配对** cluster-free bootstrap 检验 AUROC 与 AUPRC 的差。

为什么配对
----------
三个 run 的 ``folds.json`` 逐字节相同，``oof_preds.csv`` 按 ``idx`` 逐行对齐，
因此对同一组重采样索引同时施加于两个配置，可以消掉折间差异。

重采样方式与 ``paired_auc_bootstrap.py`` 完全一致（按 fold 分层、行级有放回、
seed 42、2000 次），所以本脚本给出的 AUROC 区间可以直接和
``reports/_paired_bootstrap_all.csv`` 里的 ``E1-B`` / ``E2-B`` 对账。

口径
----
* 条形高度 = pooled out-of-fold 指标（在全量 OOF 预测上算）。
* 误差棒 = ``metrics.json`` 的 ``std_metrics``（五折指标的标准差），
  与图 4b 用的是同一个量；**不是条端 SE**。
* 区间 = 2000 次配对 bootstrap 的 2.5 / 97.5 百分位。
* 只跑过 ``sequence``（OR split）一个划分，这是数据现状，不是遗漏。

用法
----
    python3 tools/protein_encoder_swap.py
    python3 tools/protein_encoder_swap.py --n-boot 5000
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "reports", "protein_encoder")

# 编码器 key -> (显示名, run 目录前缀)。prot_t5 是基线臂。
ENCODERS = {
    "prot_t5": ("ProtT5", "sequence_cv_seed1"),
    "esm2": ("ESM-2", "enc_esm2_cv_seed1"),
    "prot_bert": ("ProtBERT", "enc_protbert_cv_seed1"),
}
BASE = "prot_t5"


def log(msg: str) -> None:
    print(f"[protein_encoder_swap] {msg}", flush=True)


def latest(prefix: str) -> str:
    """最新一个匹配 ``prefix_*`` 且含 ``metrics.json`` 的 run 目录。"""
    cands = [c for c in sorted(glob.glob(os.path.join(ROOT, "runs_poolfix",
                                                     prefix + "_*")))
             if os.path.isdir(c) and os.path.exists(os.path.join(c, "metrics.json"))]
    if not cands:
        raise FileNotFoundError(f"no run for prefix {prefix!r}")
    return cands[-1]


def read_metrics(run_dir: str) -> dict:
    with open(os.path.join(run_dir, "metrics.json")) as fh:
        m = json.load(fh)
    po = m["pooled_oof_metrics"]
    sd = m["std_metrics"]
    return {
        "run": os.path.basename(run_dir),
        "split": m["config"]["split_strategy"],
        "protein_model": m["config"]["protein_model"],
        "auroc": float(po["roc_auc"]),
        "auroc_fold_sd": float(sd["roc_auc"]),
        "auprc": float(po["pr_auc"]),
        "auprc_fold_sd": float(sd["pr_auc"]),
        "n": int(len(pd.read_csv(os.path.join(run_dir, "oof_preds.csv")))),
    }


def count_params(run_dir: str) -> int:
    """从 ``fold_1.pt`` 数一遍参数量（与报告的 2.87 M / 2.93 M 对账）。"""
    ckpt = os.path.join(run_dir, "fold_1.pt")
    obj = torch.load(ckpt, map_location="cpu")
    state = obj.get("model_state_dict", obj) if isinstance(obj, dict) else obj
    return int(sum(v.numel() for v in state.values()
                   if hasattr(v, "numel")))


def boot_auc(pred: np.ndarray, y: np.ndarray, boot: np.ndarray,
             nrow: int) -> np.ndarray:
    """向量化、tie-aware 的 AUC —— 与 ``paired_auc_bootstrap.boot_auc`` 同实现。"""
    order = np.argsort(pred, kind="mergesort")
    p_ord, y_ord = pred[order], y[order]
    newg = np.empty(nrow, dtype=bool)
    newg[0] = True
    newg[1:] = p_ord[1:] != p_ord[:-1]
    gid = np.cumsum(newg) - 1
    ng = gid[-1] + 1
    inv = np.empty(nrow, dtype=np.int64)
    inv[order] = np.arange(nrow)
    out = np.empty(len(boot))
    for i, b in enumerate(boot):
        cnt = np.bincount(inv[b], minlength=nrow).astype(np.float64)
        npos = cnt @ y_ord
        nneg = cnt.sum() - npos
        gneg = np.bincount(gid, weights=cnt * (1.0 - y_ord), minlength=ng)
        cumg = np.concatenate([[0.0], np.cumsum(gneg)[:-1]])
        num = (cnt * y_ord) @ (cumg[gid] + 0.5 * gneg[gid])
        out[i] = num / (npos * nneg)
    return out


def boot_ap(pred: np.ndarray, y: np.ndarray, boot: np.ndarray,
            nrow: int) -> np.ndarray:
    """向量化 average precision（step 求和，无阈值插值），与 sklearn 对齐。

    AP = sum_k (dRecall_k) * Precision_k，其中 k 走遍降序的**唯一预测值**分组。
    重采样只改变每行的多重性，因此分组顺序固定，可以对每组一次算好计数。
    """
    order = np.argsort(-pred, kind="mergesort")
    p_ord, y_ord = pred[order], y[order]
    newg = np.empty(nrow, dtype=bool)
    newg[0] = True
    newg[1:] = p_ord[1:] != p_ord[:-1]
    gid = np.cumsum(newg) - 1
    ng = gid[-1] + 1
    inv = np.empty(nrow, dtype=np.int64)
    inv[order] = np.arange(nrow)
    out = np.empty(len(boot))
    for i, b in enumerate(boot):
        cnt = np.bincount(inv[b], minlength=nrow).astype(np.float64)
        cnt_g = np.bincount(gid, weights=cnt, minlength=ng)
        pos_g = np.bincount(gid, weights=cnt * y_ord, minlength=ng)
        cum_pos = np.cumsum(pos_g)
        cum_n = np.cumsum(cnt_g)
        prec = np.divide(cum_pos, cum_n, out=np.zeros(ng), where=cum_n > 0)
        out[i] = float(np.sum((pos_g / pos_g.sum()) * prec))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42,
                    help="与 paired_auc_bootstrap.py 默认一致，便于对账")
    ap.add_argument("--out-dir", default=os.path.relpath(OUT_DIR, ROOT))
    args = ap.parse_args(argv)

    meta, oof = {}, {}
    for key, (_, prefix) in ENCODERS.items():
        d = latest(prefix)
        meta[key] = read_metrics(d)
        meta[key]["params"] = count_params(d)
        oof[key] = pd.read_csv(os.path.join(d, "oof_preds.csv")).sort_values(
            "idx").reset_index(drop=True)
        log(f"{key:>9} <- {os.path.relpath(d, ROOT)}  "
            f"AUROC {meta[key]['auroc']:.4f}  AUPRC {meta[key]['auprc']:.4f}  "
            f"params {meta[key]['params']:,}")

    ref = oof[BASE]
    nrow = len(ref)
    y = ref["label"].values.astype(np.float64)
    folds = ref["fold"].values
    for key, df in oof.items():
        if not (df["idx"].values == ref["idx"].values).all():
            raise SystemExit(f"[error] {key}: OOF idx differs from {BASE}")
        if not (df["label"].values == ref["label"].values).all():
            raise SystemExit(f"[error] {key}: OOF labels differ from {BASE}")
    splits = {m["split"] for m in meta.values()}
    if len(splits) != 1:
        raise SystemExit(f"[error] encoders sit on different splits: {splits}")
    log(f"idx/label aligned; n = {nrow}, positives = {int(y.sum())}, "
        f"split = {splits.pop()}, folds = {len(np.unique(folds))}")

    # 按 fold 分层的行级重采样 —— 与 paired_auc_bootstrap.py 完全同序
    idx_by_fold = [np.where(folds == f)[0] for f in np.unique(folds)]
    rng = np.random.default_rng(args.seed)
    boot = np.empty((args.n_boot, nrow), dtype=np.int64)
    for i in range(args.n_boot):
        boot[i] = np.concatenate(
            [rng.choice(ix, len(ix), replace=True) for ix in idx_by_fold])

    B_auc, B_ap = {}, {}
    for key, df in oof.items():
        p = df["prob"].values
        B_auc[key] = boot_auc(p, y, boot, nrow)
        B_ap[key] = boot_ap(p, y, boot, nrow)
        # 一次健全性检查：bootstrap 分布应与全量点估计足够接近
        da = abs(B_auc[key].mean() - roc_auc_score(y, p))
        db = abs(B_ap[key].mean() - average_precision_score(y, p))
        log(f"{key:>9} boot mean AUROC {B_auc[key].mean():.4f} (|d|={da:.5f})  "
            f"AUPRC {B_ap[key].mean():.4f} (|d|={db:.5f})")

    rows = []
    for key, (label, _) in ENCODERS.items():
        m = meta[key]
        if key == BASE:
            a_d = a_lo = a_hi = ap_d = ap_lo = ap_hi = np.nan
            a_sig = ap_sig = ""
        else:
            da = B_auc[key] - B_auc[BASE]
            db = B_ap[key] - B_ap[BASE]
            a_d, a_lo, a_hi = (float(da.mean()), float(np.percentile(da, 2.5)),
                               float(np.percentile(da, 97.5)))
            ap_d, ap_lo, ap_hi = (float(db.mean()), float(np.percentile(db, 2.5)),
                                  float(np.percentile(db, 97.5)))
            a_sig = "yes" if (a_lo < 0 < a_hi) is False else "no"
            ap_sig = "yes" if (ap_lo < 0 < ap_hi) is False else "no"
        rows.append({
            "encoder": key,
            "encoder_label": label,
            "protein_model": m["protein_model"],
            "split": m["split"],
            "params": m["params"],
            "auroc": f"{m['auroc']:.4f}",
            "auroc_fold_sd": f"{m['auroc_fold_sd']:.4f}",
            "auprc": f"{m['auprc']:.4f}",
            "auprc_fold_sd": f"{m['auprc_fold_sd']:.4f}",
            "auroc_delta": "" if key == BASE else f"{a_d:+.4f}",
            "auroc_ci_lo": "" if key == BASE else f"{a_lo:+.4f}",
            "auroc_ci_hi": "" if key == BASE else f"{a_hi:+.4f}",
            "auroc_significant": a_sig,
            "auprc_delta": "" if key == BASE else f"{ap_d:+.4f}",
            "auprc_ci_lo": "" if key == BASE else f"{ap_lo:+.4f}",
            "auprc_ci_hi": "" if key == BASE else f"{ap_hi:+.4f}",
            "auprc_significant": ap_sig,
            "replicates": args.n_boot,
        })
        if key != BASE:
            log(f"{key:>9} dAUROC {a_d:+.4f} [{a_lo:+.4f},{a_hi:+.4f}] "
                f"{'SIG' if a_sig == 'yes' else 'ns'}  |  "
                f"dAUPRC {ap_d:+.4f} [{ap_lo:+.4f},{ap_hi:+.4f}] "
                f"{'SIG' if ap_sig == 'yes' else 'ns'}")

    out_dir = os.path.join(ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "protein_encoder_swap.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    log(f"wrote {os.path.relpath(out, ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
