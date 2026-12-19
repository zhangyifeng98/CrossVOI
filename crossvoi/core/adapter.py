# -*- coding: utf-8 -*-
"""ModelAdapter: the hook layer between probes and ``models.py``.

Probes should never reach into ``model.attention_weights`` or register raw
hooks by hand. They ask the adapter for named attention streams, named
intermediate activations or the readout vector, and the adapter takes care of
batching, masks and pooling. When ``models.py`` changes its attribute names or
tensor layout, only this file needs to be updated.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch

from crossvoi.core.data import ensure_key
from crossvoi.core.model import build_arch_config, load_model, load_run_config

# Attention streams exposed by ``ProteinLigandInteractionModel``.
# kind -> (attention_weights key, query side, key side)
#   query side -> length of an output profile over that side
#   key side   -> side that is attended over (softmax-normalised)
ATTENTION_KINDS: Dict[str, Tuple[str, str, str]] = {
    "protein_self": ("protein_self", "protein", "protein"),
    "ligand_self": ("ligand_self", "ligand", "ligand"),
    "protein_cross": ("protein_cross", "protein", "ligand"),
    "ligand_cross": ("ligand_cross", "ligand", "protein"),
}


# ---------------------------------------------------------------------------
# Mask / pooling helpers
# ---------------------------------------------------------------------------
def true_length(mask_row: np.ndarray) -> int:
    """Number of valid (non-padded) positions in a mask row."""
    mask_row = np.asarray(mask_row, dtype=bool).reshape(-1)
    valid = np.flatnonzero(mask_row)
    if valid.size == 0:
        return 0
    return int(valid[-1] + 1)


def pool(tensor: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``(B, L, D) + (B, L) -> (B, D)`` masked mean, same convention as ``models.py``."""
    m = mask.float().unsqueeze(-1)
    return (tensor * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


def pool_np(feat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """``(n, L, D) + (n, L) -> (n, D)`` masked mean in pure numpy."""
    w = mask.astype(np.float64)[..., None]
    return (feat * w).sum(axis=1) / np.maximum(w.sum(axis=1), 1.0)


def batch_slices(rows: np.ndarray, batch_size: int) -> Iterator[np.ndarray]:
    """Yield consecutive row-index slices of length ``batch_size``."""
    for start in range(0, len(rows), batch_size):
        yield rows[start:start + batch_size]


def get_batch(cache: Dict[str, object], rows: np.ndarray, device: torch.device):
    """Assemble one batch ``(P, L, protein_mask, ligand_mask)`` on ``device``.

    ``rows`` are global row indices; protein/ligand features are looked up via
    ``*_indices`` deduplication tables. All four tensors are returned on
    ``device``.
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


# ---------------------------------------------------------------------------
# Hook capture
# ---------------------------------------------------------------------------
class Capture:
    """Attach forward hooks to ``nn.Module``\\ s and store their outputs.

    ``take`` selects the tuple element to keep (attention layers return
    ``(x, weights)``, so ``take=0`` yields ``x``).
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
        for handle in self.handles:
            handle.remove()  # type: ignore[attr-defined]
        self.handles.clear()

    def __enter__(self) -> "Capture":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------
class ModelAdapter:
    """Thin wrapper around a trained ``ProteinLigandInteractionModel``.

    ``hidden_dim`` is the size of each of the two pooled streams feeding the
    classifier; the readout vector has size ``2 * hidden_dim``.
    """

    def __init__(self, model, hidden_dim: int, device: Optional[torch.device] = None,
                 protein_dim: Optional[int] = None, ligand_dim: Optional[int] = None):
        self.model = model
        self.hidden_dim = int(hidden_dim)
        self.device = device if device is not None else next(model.parameters()).device
        self.protein_dim = protein_dim
        self.ligand_dim = ligand_dim

    # -- construction ---------------------------------------------------
    @classmethod
    def from_checkpoint(cls, checkpoint_path, arch: Dict[str, object],
                        protein_dim: int, ligand_dim: int,
                        device: torch.device) -> "ModelAdapter":
        model = load_model(checkpoint_path, arch, protein_dim, ligand_dim, device)
        return cls(model, int(arch["hidden_dim"]), device, protein_dim, ligand_dim)

    @classmethod
    def from_shard(cls, shard: Dict[str, object], cache: Dict[str, object],
                   device: torch.device) -> "ModelAdapter":
        """Build an adapter for a ``core.model.build_shards`` entry."""
        run_dir = shard["run_dir"]
        fold = int(shard["fold"])
        arch = build_arch_config(load_run_config(run_dir), None)
        checkpoint = run_dir / f"fold_{fold}.pt"
        if not checkpoint.exists():
            raise SystemExit(f"checkpoint not found: {checkpoint}")
        protein_dim = int(cache["protein"].shape[2])
        ligand_dim = int(cache["ligand"].shape[2])
        return cls.from_checkpoint(checkpoint, arch, protein_dim, ligand_dim, device)

    # -- forward --------------------------------------------------------
    def forward(self, P: torch.Tensor, L: torch.Tensor,
                pm: torch.Tensor, lm: torch.Tensor):
        return self.model(P, L, pm, lm)

    def iter_batches(self, cache: Dict[str, object], rows: np.ndarray,
                     batch_size: int = 128) -> Iterator[
            Tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Yield ``(rows_slice, P, L, pm, lm)`` for the given dataset rows."""
        pind_all = cache["protein_indices"]
        lind_all = cache["ligand_indices"]
        proteins = cache["protein"]
        ligands = cache["ligand"]
        pmask = cache["protein_mask"]
        lmask = cache["ligand_mask"]
        for slice_rows in batch_slices(np.asarray(rows), batch_size):
            pind = pind_all[slice_rows]
            lind = lind_all[slice_rows]
            P = torch.as_tensor(np.asarray(proteins[pind], dtype=np.float32), device=self.device)
            L = torch.as_tensor(np.asarray(ligands[lind], dtype=np.float32), device=self.device)
            pm = torch.as_tensor(np.asarray(pmask[pind], dtype=bool), device=self.device)
            lm = torch.as_tensor(np.asarray(lmask[lind], dtype=bool), device=self.device)
            yield slice_rows, P, L, pm, lm

    def input_masked_means(self, cache: Dict[str, object],
                           rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Masked-mean of the raw input features for reference comparisons."""
        pind = cache["protein_indices"][rows]
        lind = cache["ligand_indices"][rows]
        prot = pool_np(cache["protein"][pind], cache["protein_mask"][pind])
        lig = pool_np(cache["ligand"][lind], cache["ligand_mask"][lind])
        return prot.astype(np.float32), lig.astype(np.float32)

    # -- hooks ----------------------------------------------------------
    def capture(self, spec: Dict[str, Tuple[torch.nn.Module, int]]) -> Capture:
        """Create a :class:`Capture`; ``spec`` maps key -> (module, take)."""
        cap = Capture()
        for key, (module, take) in spec.items():
            cap.add(key, module, take)
        return cap

    @contextmanager
    def readout_capture(self) -> Iterator[Dict[str, torch.Tensor]]:
        """Capture the classifier input ``combined = [protein; ligand]``."""
        holder: Dict[str, torch.Tensor] = {}

        def hook(_module, inputs):
            holder["combined"] = inputs[0].detach()

        handle = self.model.classifier.register_forward_pre_hook(hook)
        try:
            yield holder
        finally:
            handle.remove()

    @contextmanager
    def attention_capture(self) -> Iterator["ModelAdapter"]:
        """Run the forward pass and read ``model.attention_weights`` afterwards."""
        yield self
