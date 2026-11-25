"""Extract per-residue self-attention profiles from a frozen ProtT5 encoder.

Purpose
-------
The trained cross-attention models consistently put more attention on the two
sequence termini than on the core.  A natural control question is whether that
shape is already present in an *untrained on this task* protein language model,
i.e. whether it is a property of protein sequences rather than something the
model learned.

This script runs the local ProtT5 encoder with ``output_attentions=True`` and
reduces every layer to a per-residue profile:

    profile[i] = mean over query residues of attention(special-token-free
                 sub-matrix)[query, i]

so the profile sums to ``length`` (1.0 == uniform share).  Special tokens are
removed *before* the reduction -- T5 puts a single ``</s>`` at the end and it
otherwise absorbs a large slice of the mass.

Memory note: a full attention tensor is ``layers x heads x L x L``
(24 x 32 x 1024 x 1024 in float32 ~ 3.2 GB per protein), so each layer is
reduced over the query axis immediately and the layer tensors are released.

Outputs ``prott5_attention.npz`` with
``or_name``, ``length``, ``layer_profiles`` (n_proteins, n_layers, max_len).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import utils  # noqa: E402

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

    model_dir = str(utils._resolve_local_model_dir(model_key))
    tokenizer = T5Tokenizer.from_pretrained(model_dir, local_files_only=True, do_lower_case=False)
    model = T5EncoderModel.from_pretrained(model_dir, local_files_only=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    return tokenizer, model, device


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
    out_name: str,
    max_proteins: int,
    layer_start: int,
    layer_end: int,
) -> Path:
    names, seqs = load_sequences(dataset, max_proteins)
    print(f"[data] {len(names)} unique proteins from {dataset}", flush=True)

    tokenizer, model, device = load_encoder()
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
                [utils._prepare_protein_sequence(seq)],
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
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--out_name", default="prott5_attention.npz")
    parser.add_argument("--max_proteins", type=int, default=0, help="0 = all proteins")
    parser.add_argument("--layer_start", type=int, default=0)
    parser.add_argument("--layer_end", type=int, default=10**6)
    args = parser.parse_args()
    run(
        dataset=args.dataset,
        out_dir=args.out_dir,
        out_name=args.out_name,
        max_proteins=args.max_proteins,
        layer_start=args.layer_start,
        layer_end=args.layer_end,
    )


if __name__ == "__main__":
    main()
