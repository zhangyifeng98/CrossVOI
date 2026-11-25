#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build a tiny, fully self-contained demo dataset and feature cache.

Why this exists
---------------
The real pipeline downloads multi-gigabyte protein and ligand encoders. That is
a bad first experience and impossible in CI. This script fabricates a small
synthetic OR-VOC-like problem and writes it in exactly the same formats that
``data2feature.py`` and ``train.py`` consume:

  toy_dataset.csv        -- OR, Sequence, SMILES, Responsive, idx
  toy_features.npz       -- protein_features / ligand_features / masks / indices
  toy_features.npz.json  -- metadata sidecar

The features are deterministic pseudo-embeddings:

* protein: one-hot over the 20 standard amino acids concatenated with a fixed
  random 12-d code per residue (so residue identity is decodable but the model
  still has to learn it);
* ligand: a fixed random 32-d code per character of the SMILES string.

The label depends on the *composition* of both sides: a protein carries one of
three motifs and a ligand carries one of two functional groups; the pair is
positive more often when the combination matches. Because the model has no
positional encoding, composition-level signal is exactly what it can learn,
which makes the demo a fair smoke test rather than a rigged one.

Nothing here says anything about biology. It exists to exercise the code path:
build cache -> train -> predict -> extract attention.

Usage
-----
    python examples/toy/make_toy_data.py
    python examples/toy/make_toy_data.py --seed 7 --out-dir /tmp/toy
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

AA20 = "ACDEFGHIKLMNPQRSTVWY"
# Each protein is built by repeating one of these motifs with random linkers.
MOTIFS = ["CCCCCC", "HHHHHH", "DDDDDD"]
LIGAND_GROUPS = ["N", "O"]  # a crude "functional group" stand-in
MAX_PROTEIN_LEN = 48
MAX_LIGAND_LEN = 16
PROTEIN_DIM = 32
LIGAND_DIM = 32

SMILES_POOL = [
    "CCO", "CCN", "CC(=O)O", "c1ccccc1", "c1ccccc1N", "c1ccccc1O",
    "CC(C)O", "CC(C)N", "CCCC", "CCCCO", "CCCCN", "C1CCCCC1",
    "CCOC(=O)C", "CC(=O)NC", "OCCO", "NCCN", "c1ccc(O)cc1", "c1ccc(N)cc1",
    "CCS", "CCCl",
]


def make_sequences(rng: np.random.Generator, n_proteins: int) -> list[str]:
    seqs = []
    for _ in range(n_proteins):
        motif = MOTIFS[rng.integers(len(MOTIFS))]
        parts = [motif]
        while sum(map(len, parts)) < 36:
            linker = "".join(rng.choice(list(AA20), size=rng.integers(2, 6)))
            parts.append(linker)
            if rng.random() < 0.6:
                parts.append(motif)
        seq = "".join(parts)[:MAX_PROTEIN_LEN]
        seqs.append(seq)
    return seqs


def build_features(seqs: list[str], smiles: list[str],
                   rng: np.random.Generator) -> dict:
    aa_code = rng.normal(0, 0.5, size=(len(AA20), PROTEIN_DIM - 20))
    char_code = rng.normal(0, 0.5, size=(128, LIGAND_DIM))
    aa_index = {a: i for i, a in enumerate(AA20)}

    prot = np.zeros((len(seqs), MAX_PROTEIN_LEN, PROTEIN_DIM), dtype=np.float32)
    prot_mask = np.zeros((len(seqs), MAX_PROTEIN_LEN), dtype=bool)
    for i, seq in enumerate(seqs):
        for t, a in enumerate(seq[:MAX_PROTEIN_LEN]):
            onehot = np.zeros(20, dtype=np.float32)
            onehot[aa_index[a]] = 1.0
            prot[i, t] = np.concatenate([onehot, aa_code[aa_index[a]]])
            prot_mask[i, t] = True

    lig = np.zeros((len(smiles), MAX_LIGAND_LEN, LIGAND_DIM), dtype=np.float32)
    lig_mask = np.zeros((len(smiles), MAX_LIGAND_LEN), dtype=bool)
    for j, smi in enumerate(smiles):
        for t, ch in enumerate(smi[:MAX_LIGAND_LEN]):
            lig[j, t] = char_code[ord(ch) % 128]
            lig_mask[j, t] = True

    return {
        "protein_features": prot,
        "protein_mask": prot_mask,
        "ligand_features": lig,
        "ligand_mask": lig_mask,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default="examples/toy")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-proteins", type=int, default=24)
    ap.add_argument("--n-ligands", type=int, default=16)
    ap.add_argument("--n-pairs", type=int, default=600)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    seqs = make_sequences(rng, args.n_proteins)
    smiles = [SMILES_POOL[i % len(SMILES_POOL)] for i in range(args.n_ligands)]

    # Positive tendency: motif k pairs best with ligand group k % 2.
    motif_of = np.array([MOTIFS.index(s[:6]) for s in seqs])
    group_of = np.array([1 if (g in smiles[i]) else 0
                         for i, g in enumerate(LIGAND_GROUPS * (args.n_ligands // 2))])

    rows = []
    for k in range(args.n_pairs):
        pi = int(rng.integers(len(seqs)))
        li = int(rng.integers(len(smiles)))
        logit = 1.8 * (1.0 if motif_of[pi] % 2 == group_of[li] else -1.0) - 1.2
        p = 1.0 / (1.0 + np.exp(-logit))
        rows.append({
            "OR": f"TOY_OR{pi:03d}",
            "Sequence": seqs[pi],
            "SMILES": smiles[li],
            "Responsive": int(rng.random() < p),
            "idx": k,
        })
    df = pd.DataFrame(rows)
    csv_path = out / "toy_dataset.csv"
    df.to_csv(csv_path, index=False)

    feats = build_features(seqs, smiles, rng)
    protein_indices = np.array([seqs.index(s) for s in df["Sequence"]],
                               dtype=np.int32)
    ligand_indices = np.array([smiles.index(s) for s in df["SMILES"]],
                              dtype=np.int32)

    payload = {
        "idx": df["idx"].to_numpy(dtype=np.int64),
        "OR": df["OR"].to_numpy(dtype=object),
        "Sequence": df["Sequence"].to_numpy(dtype=object),
        "SMILES": df["SMILES"].to_numpy(dtype=object),
        "Responsive": df["Responsive"].to_numpy(dtype=np.int32),
        "protein_features": feats["protein_features"],
        "protein_mask": feats["protein_mask"],
        "ligand_features": feats["ligand_features"],
        "ligand_mask": feats["ligand_mask"],
        "protein_indices": protein_indices,
        "ligand_indices": ligand_indices,
    }
    npz_path = out / "toy_features.npz"
    np.savez_compressed(str(npz_path), **payload)

    metadata = {
        "source": "synthetic toy data, not biological",
        "seed": args.seed,
        "protein_model": "pseudo-embedding (one-hot20 + 12-d code)",
        "ligand_model": "pseudo-embedding (32-d char code)",
        "protein_dim": PROTEIN_DIM,
        "ligand_dim": LIGAND_DIM,
        "n_rows": int(len(df)),
        "n_unique_proteins": int(len(seqs)),
        "n_unique_ligands": int(len(smiles)),
        "pos_rate": float(df["Responsive"].mean()),
    }
    (out / "toy_features.npz.json").write_text(str(metadata), encoding="utf-8")

    print(f"wrote {csv_path} ({len(df)} rows, pos_rate={metadata['pos_rate']:.3f})")
    print(f"wrote {npz_path}")


if __name__ == "__main__":
    main()
