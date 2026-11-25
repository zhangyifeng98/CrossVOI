# -*- coding: utf-8 -*-
"""把蛋白侧从语言模型换成 one-hot，配体侧仍是 ChemBERTa2，生成可直接喂 train.py 的 npz。

为什么要这个对照
----------------
主模型的蛋白输入是 ProtT5（每残基 1024 维）。要回答「预训练蛋白语言模型有
没有必要」，最直接的做法是**只换蛋白侧**，把 1024 维换成 20 维 one-hot，
其余（配体 ChemBERTa2、模型结构、折划分、训练协议）全部不变。

train.py 的维度是从 npz 里读的（`protein_dim = protein.shape[-1]`），
所以**不需要改任何模型代码**，只要换 `--feature_cache_path`。

⚠️ 必须声明的混淆
------------------
输入维度 1024 → 21，参数量从 2.96M 掉到约 0.9M。这个混淆的方向**不利于**
one-hot：如果 one-hot 明显更差，不能直接归因于「没有语言模型」，因为它同时
也更小。真要下结论，需要再跑一个「参数对齐」的加宽变体（把蛋白侧先过一层
21→1024 的投影）。本脚本支持 `--width 1024` 直接生成这种变体。

用法
----
    python tools/build_onehot_features.py
    # 产出 data/Origin_data_features_onehot.npz

    python train.py \
        --feature_cache_path data/Origin_data_features_onehot.npz ...
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

AA20 = "ACDEFGHIKLMNPQRSTVWY"
# 21 = 20 种标准氨基酸 + 1 个「非标准/填充」槽位
N_CHANNELS = 21


def build(unique_sequences, max_len: int, width: int) -> np.ndarray:
    """(n_prot, max_len, N) one-hot；若 width>N 则补齐零列（参数对齐用）。"""
    n = len(unique_sequences)
    out = np.zeros((n, max_len, max(N_CHANNELS, width)), dtype=np.float32)
    index = {a: i for i, a in enumerate(AA20)}
    for k, seq in enumerate(unique_sequences):
        s = str(seq).upper()[:max_len]
        for pos, aa in enumerate(s):
            out[k, pos, index.get(aa, N_CHANNELS - 1)] = 1.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="构造蛋白 one-hot 特征 npz")
    ap.add_argument("--src", type=Path, default=ROOT / "data/Origin_data_features.npz")
    ap.add_argument("--out", type=Path, default=ROOT / "data/Origin_data_features_onehot.npz")
    ap.add_argument("--width", type=int, default=N_CHANNELS,
                    help="输出通道数；>21 时右侧补零列，用于参数对齐变体")
    args = ap.parse_args()

    z = np.load(args.src, allow_pickle=True)
    prot_mask = np.asarray(z["protein_mask"])           # (1205, 400)
    prot_indices = np.asarray(z["protein_indices"])     # (42917,)
    all_seq = np.asarray(z["Sequence"])                 # (42917,) 逐行
    max_len = int(prot_mask.shape[1])

    # 唯一序列的顺序必须与 protein_mask / protein_features 的第 0 维对齐。
    # 用「第一次出现」的顺序重建：protein_indices 已经把每行映射到唯一编号。
    n_prot = int(prot_mask.shape[0])
    unique_seq = [None] * n_prot
    for row, pid in enumerate(prot_indices):
        if unique_seq[pid] is None:
            unique_seq[pid] = all_seq[row]
    missing = sum(1 for s in unique_seq if s is None)
    if missing:
        raise ValueError(f"有 {missing} 个蛋白编号没有被任何行引用，无法重建顺序")

    onehot = build(unique_seq, max_len, args.width)
    if onehot.shape[-1] > N_CHANNELS:                    # 参数对齐时补零列
        onehot[:, :, N_CHANNELS:] = 0.0

    # mask 与 one-hot 一致性检查：mask 为真的位置必须有且仅有一个 1
    active = onehot[:, :, :N_CHANNELS].sum(axis=-1)
    if not np.array_equal((active > 0), prot_mask):
        bad = int(((active > 0) != prot_mask).sum())
        print(f"[warn] one-hot 有效位与 protein_mask 有 {bad} 处不一致，以 mask 为准")
    lengths = prot_mask.sum(axis=1)
    print(f"[onehot] {onehot.shape}, 通道 {onehot.shape[-1]}, "
          f"长度 min/median/max = {lengths.min()}/{int(np.median(lengths))}/{lengths.max()}")
    print(f"[onehot] 序列长度超过 {max_len} 被截断的条数："
          f"{sum(1 for s in unique_seq if len(str(s)) > max_len)}")

    np.savez_compressed(
        args.out,
        OR=z["OR"],
        Sequence=z["Sequence"],
        SMILES=z["SMILES"],
        Responsive=z["Responsive"],
        idx=z["idx"],
        protein_features=onehot,
        protein_mask=prot_mask,
        protein_indices=prot_indices,
        ligand_features=z["ligand_features"],
        ligand_mask=z["ligand_mask"],
        ligand_indices=z["ligand_indices"],
    )
    size_mb = args.out.stat().st_size / 1e6
    print(f"[write] {args.out} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
