# -*- coding: utf-8 -*-
"""读取已抽取的注意力 shard 的共享 IO 辅助。"""

from __future__ import annotations

import glob
import json
import os

import numpy as np


def load_attention(prefix: str, kind: str) -> dict:
    """``{pid: {seed: (L,) profile}}``；兼容单层 (row,1,L) 与多层 (row,layers,L)。"""
    paths = sorted(glob.glob(os.path.join(prefix, kind, "*.npz")))
    if not paths:
        raise SystemExit(f"no shards under {prefix}/{kind}")
    acc = {}
    for path in paths:
        z = np.load(path, allow_pickle=True)
        meta = json.loads(str(z["meta_json"]))
        seed = int(meta["seed"])
        attn = z["attn"]
        for r, pid in enumerate(z["protein_idx"]):
            L = int(z["length"][r])
            if L < 2:
                continue
            row = np.asarray(attn[r], dtype=np.float64)   # (layers, L) or (L,)
            if row.ndim == 1:
                vec = row[:L]
            else:
                vec = row.mean(axis=0)[:L] if row.shape[0] > 1 else row[0][:L]
            acc.setdefault(int(pid), {})[seed] = vec
    return acc


def load_attention_layers(prefix: str, kind: str) -> dict:
    """``{pid: {seed: (n_layers, L) profile}}``，用于层相加分析。"""
    paths = sorted(glob.glob(os.path.join(prefix, kind, "*.npz")))
    if not paths:
        raise SystemExit(f"no shards under {prefix}/{kind}")
    acc = {}
    for path in paths:
        z = np.load(path, allow_pickle=True)
        meta = json.loads(str(z["meta_json"]))
        seed = int(meta["seed"])
        attn = z["attn"]
        for r, pid in enumerate(z["protein_idx"]):
            L = int(z["length"][r])
            if L < 2:
                continue
            row = np.asarray(attn[r], dtype=np.float64)
            if row.ndim == 1:
                row = row[None, :]
            acc.setdefault(int(pid), {})[seed] = row[:, :L]
    return acc
