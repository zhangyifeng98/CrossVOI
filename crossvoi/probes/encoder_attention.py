# -*- coding: utf-8 -*-
"""Extract per-residue self-attention profiles from a frozen ProtT5 encoder.

Core logic extracted from ``tools/prott5_attention.py``.  A natural control
question for the cross-attention model's terminal preference: is the same shape
already present in an untrained-on-this-task protein language model?
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch

from crossvoi.core import schema

DEFAULT_DATASET = "data/Origin_data.csv"
DEFAULT_OUT_DIR = "reports/encoder_attention"
MAX_TOKENS = 1024


def load_sequences(dataset: str, max_proteins: int) -> tuple[np.ndarray, np.ndarray]:
    """Return unique (or_name, sequence) pairs in first-appearance order."""
    df = pd.read_csv(dataset, usecols=["OR", "Sequence"])
    # Deduplicate on the sequence, keeping the first name seen: the same OR can
    # appear on many ligand rows, and distinct OR names can share a sequence.
    seen: dict[str, str] = {}
    for name, seq in zip(df["OR"].astype(str), df["Sequence"].astype(str)):
        key = "".join(seq.split()).upper()
        if key and key not in seen:
            seen[key] = name.strip().rstrip("@")
    seqs = np.asarray(list(seen.keys()))
    names = np.asarray(list(seen.values()))
    if max_proteins and max_proteins > 0:
        names, seqs = names[:max_proteins], seqs[:max_proteins]
    return names, seqs


def load_encoder(model_key: str = "prot_t5"):
    """Load the local ProtT5 encoder on the best available device."""
    from transformers import T5EncoderModel, T5Tokenizer

    from crossvoi.core.encoders import resolve_local_model_dir

    model_dir = resolve_local_model_dir(model_key)
    tokenizer = T5Tokenizer.from_pretrained(model_dir, local_files_only=True, do_lower_case=False)
    model = T5EncoderModel.from_pretrained(model_dir, local_files_only=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    return tokenizer, model, device


def _default_prepare(seq: str) -> str:
    from crossvoi.core.encoders import prepare_protein_sequence

    return prepare_protein_sequence(seq)


def residue_profiles(attentions, attention_mask, n_residues: int) -> np.ndarray:
    """Reduce every layer's attention to a per-residue profile.

    Parameters
    ----------
    attentions : tuple of torch.Tensor
        One ``(1, heads, tokens, tokens)`` tensor per layer.
    attention_mask : torch.Tensor
        ``(1, tokens)`` mask; ``1`` marks real positions (including ``</s>``).
    n_residues : int
        Expected residue count of the input sequence.

    Returns
    -------
    numpy.ndarray
        ``(n_layers, n_residues)`` array; each row sums to ``n_residues``.
    """
    n_valid = int(attention_mask.sum().item())
    span = min(n_valid, n_residues)
    out = np.empty((len(attentions), span), dtype=np.float32)
    for layer, attn in enumerate(attentions):
        block = attn[0, :, :n_valid, :n_valid].float().mean(dim=1)  # (tokens, tokens)
        block = block[:span, :span]
        out[layer] = block.mean(dim=0).cpu().numpy()
    return out


def run(
    dataset: str,
    out_dir: str,
    out_name: str = "prott5_attention.npz",
    max_proteins: int = 0,
    layer_start: int = 0,
    layer_end: int = 10**6,
    encoder=None,
    prepare_fn: Optional[Callable[[str], str]] = None,
    command: Optional[str] = None,
) -> Path:
    """Extract layer-wise residue profiles for the unique dataset sequences."""
    names, seqs = load_sequences(dataset, max_proteins)
    print(f"[data] {len(names)} unique proteins from {dataset}", flush=True)

    tokenizer, model, device = load_encoder() if encoder is None else encoder
    prepare = _default_prepare if prepare_fn is None else prepare_fn
    n_layers = int(model.config.num_layers)
    print(f"[model] {n_layers} layers, {model.config.num_heads} heads, device={device}", flush=True)

    keep = [i for i in range(n_layers) if layer_start <= i <= layer_end]
    max_len = min(MAX_TOKENS, max(len(s) for s in seqs))
    profiles = np.zeros((len(names), len(keep), max_len), dtype=np.float32)
    lengths = np.zeros(len(names), dtype=np.int32)

    started = time.time()
    with torch.no_grad():
        for i, (name, seq) in enumerate(zip(names, seqs)):
            batch = tokenizer(
                [prepare(seq)],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_TOKENS,
            )
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch, output_attentions=True)
            prof = residue_profiles(out.attentions, batch["attention_mask"][0], len(seq))
            n = prof.shape[1]
            lengths[i] = n
            profiles[i, :, :n] = prof[keep]
            del out
            if (i + 1) % 100 == 0 or i + 1 == len(names):
                rate = (time.time() - started) / (i + 1)
                print(
                    f"[{i + 1}/{len(names)}] {name} len={n} "
                    f"{rate:.2f}s/protein eta={(len(names) - i - 1) * rate / 60:.1f}min",
                    flush=True,
                )

    os.makedirs(out_dir, exist_ok=True)
    path = Path(out_dir) / out_name
    np.savez_compressed(
        path,
        or_name=names,
        length=lengths,
        layer_profiles=profiles,
        layer_index=np.asarray(keep, dtype=np.int32),
        model_key=np.asarray(["prot_t5"]),
        dataset=np.asarray([dataset]),
    )
    print(f"[write] {path}  shape={profiles.shape}  {time.time() - started:.0f}s", flush=True)

    manifest = schema.build_manifest(
        "encoder_attention",
        probe="prott5_attention",
        config={
            "dataset": dataset,
            "max_proteins": max_proteins,
            "layer_start": layer_start,
            "layer_end": layer_end,
            "max_tokens": MAX_TOKENS,
            "model_key": "prot_t5",
        },
        command=command,
        inputs={"dataset": dataset},
        extra={"out_path": str(path), "n_proteins": int(len(names)),
               "shape": list(profiles.shape)},
    )
    schema.write_manifest(Path(out_dir), manifest)
    return path
