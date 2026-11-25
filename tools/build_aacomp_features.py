# -*- coding: utf-8 -*-
"""把蛋白侧换成「20 维氨基酸组成」，配体侧仍是 ChemBERTa2，生成可直接喂 train.py 的 npz。

为什么要这个对照
----------------
复杂度网格（论文图 4c/4d）要覆盖三种蛋白输入 × 三种模型在三个划分上的全部组合。
已有的格子是

    one-hot 21ch × net-attn-on
    one-hot 21ch × net-attn-off      （本次补）
    AA-comp 20  × forest             （RF 基线，已有）
    AA-comp 20  × net-attn-on        （本次补）
    AA-comp 20  × net-attn-off       （本次补）
    ProtT5 1k   × forest / net-on / net-off

其中「AA-comp 20」在 RF 基线里是逐样本的 20 维向量（`aa_composition()`）。
神经网络要吃 (L, d) 的逐残基序列，所以这里把同一个 20 维组成**广播到每一个
有效残基位置**，得到 (400, 20)。这样做的后果必须写清楚：

    ⚠️ 每个残基看到的向量完全相同 ⇒ 自注意力在残基之间没有任何可分辨的输入差异，
       它只能退化为「按位置加权同一个向量」。所以这一格测的是
       「完全不含逐残基序列信息的蛋白表征能走多远」，
       不是「AA 组成这种特征好不好」。

为什么要广播而不是做成 (1, 20)
------------------------------
broadcast 版本的长度、mask、注意力层数、参数量与其它格子完全一致，只有输入内容
这一处不同；若改成 (1, 20)，L=1 会让自注意力与交叉注意力的形状都变，格子之间
就不可比了。

一致性保证
----------
`protein_mask`、`ligand_features`(ChemBERTa2, 384d)、`ligand_mask`、
`ligand_indices`、`idx`、`OR`、`Sequence`、`SMILES`、`Responsive` 全部照抄
`data/Origin_data_features.npz`，不做任何改动 ⇒ 折划分、配体特征、行顺序逐位相同。

用法
----
    python tools/build_aacomp_features.py
    # 产出 data/Origin_data_features_aacomp.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

AA20 = "ACDEFGHIKLMNPQRSTVWY"
N_DIM = 20


def composition(seq: str, max_len: int) -> np.ndarray:
    """前 max_len 个残基上的 20 维组成，按标准氨基酸计数归一化。"""
    counts = np.zeros(N_DIM, dtype=np.float32)
    index = {a: i for i, a in enumerate(AA20)}
    s = str(seq).upper()[:max_len]
    for aa in s:
        j = index.get(aa)
        if j is not None:
            counts[j] += 1.0
    total = counts.sum()
    if total > 0:
        counts /= total
    return counts


def build(unique_sequences, max_len: int) -> tuple[np.ndarray, int]:
    n = len(unique_sequences)
    out = np.zeros((n, max_len, N_DIM), dtype=np.float32)
    nonstandard = 0
    empty = 0
    for k, seq in enumerate(unique_sequences):
        comp = composition(seq, max_len)
        if comp.sum() <= 0:
            empty += 1
        # 有效位与填充位都填同一向量：填充位由 protein_mask 屏蔽，不参与池化，
        # 填 0 或填 comp 在数学上等价；填 comp 可以让「全零行」这种异常一眼可见。
        out[k, :, :] = comp
        s = str(seq).upper()[:max_len]
        nonstandard += sum(1 for aa in s if aa not in AA20)
    return out, nonstandard, empty


def main() -> None:
    ap = argparse.ArgumentParser(description="构造蛋白 AA 组成特征 npz（逐残基广播）")
    ap.add_argument("--src", type=Path, default=ROOT / "data/Origin_data_features.npz")
    ap.add_argument("--out", type=Path, default=ROOT / "data/Origin_data_features_aacomp.npz")
    args = ap.parse_args()

    z = np.load(args.src, allow_pickle=True)
    prot_mask = np.asarray(z["protein_mask"])           # (n_prot, 400)
    prot_indices = np.asarray(z["protein_indices"])     # (42917,)
    all_seq = np.asarray(z["Sequence"])                 # (42917,) 逐行
    max_len = int(prot_mask.shape[1])

    # 唯一序列的顺序必须与 protein_mask / protein_features 的第 0 维对齐：
    # 用「第一次出现」的顺序重建（protein_indices 已把每行映射到唯一编号）。
    n_prot = int(prot_mask.shape[0])
    unique_seq: list = [None] * n_prot
    for row, pid in enumerate(prot_indices):
        if unique_seq[pid] is None:
            unique_seq[pid] = all_seq[row]
    missing = sum(1 for s in unique_seq if s is None)
    if missing:
        raise ValueError(f"有 {missing} 个蛋白编号没有被任何行引用，无法重建顺序")

    feats, nonstd, empty = build(unique_seq, max_len)

    lengths = prot_mask.sum(axis=1)
    print(f"[aacomp] {feats.shape}, 每行和 = {feats[0].sum():.4f}")
    print(f"[aacomp] 长度 min/median/max = "
          f"{lengths.min()}/{int(np.median(lengths))}/{lengths.max()}")
    print(f"[aacomp] 截断到 {max_len} 后的非标准残基字符数 = {nonstd}")
    print(f"[aacomp] 组成全零的蛋白数 = {empty}")
    if nonstd:
        print("[warn] 存在非标准字符，这些位置不计入 20 维组成（组成仍归一化为 1）")
    if empty:
        raise ValueError("有蛋白的组成为全零，检查序列列与 mask 是否对齐")

    # mask 一致性检查：mask 为真的位置长度必须等于非零组成的前提——
    # 这里只能检查 mask 形状与长度，组成逐位置相同是构造保证。
    assert feats.shape[:2] == prot_mask.shape

    np.savez_compressed(
        args.out,
        OR=z["OR"],
        Sequence=z["Sequence"],
        SMILES=z["SMILES"],
        Responsive=z["Responsive"],
        idx=z["idx"],
        protein_features=feats,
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
