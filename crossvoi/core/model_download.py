# -*- coding: utf-8 -*-
"""Pre-fetch the pretrained models used for feature extraction.

Core logic extracted from ``tools/download_models.py``.  Downloads go to
``<project_root>/feature_models/<local_name>`` so training runs offline and
reproducibly.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Sequence

from crossvoi.core import schema

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCAL_MODEL_ROOT = PROJECT_ROOT / "feature_models"

# Keep only the models actually supported by the current environment and project.
# MolFormer was intentionally excluded earlier because the installed Transformers
# version is not compatible with its legacy implementation and local loading path.
MODELS: Dict[str, str] = {
    "prot_t5_xl_half": "Rostlab/prot_t5_xl_half_uniref50-enc",
    "esm2_650m": "facebook/esm2_t33_650M_UR50D",
    "prot_bert": "Rostlab/prot_bert",
    "chemberta2": "DeepChem/ChemBERTa-77M-MTR",
}


def configure_env() -> None:
    """Set the Hugging Face mirror / transfer defaults without overriding user env."""
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")


def download_all(
    local_model_root: Optional[os.PathLike] = None,
    models: Optional[Mapping[str, str]] = None,
    snapshot_download_fn: Optional[Callable[..., object]] = None,
    log: Callable[[str], None] = print,
) -> Sequence[Path]:
    """Download every configured model into ``local_model_root``."""
    if snapshot_download_fn is None:
        from huggingface_hub import snapshot_download as snapshot_download_fn

    root = Path(LOCAL_MODEL_ROOT if local_model_root is None else local_model_root)
    root.mkdir(parents=True, exist_ok=True)
    table = MODELS if models is None else models
    written = []
    for local_name, repo_id in table.items():
        local_dir = root / local_name
        log(f"Downloading {repo_id} -> {local_dir}")
        snapshot_download_fn(
            repo_id=repo_id,
            local_dir=str(local_dir),
            local_dir_use_symlinks=False,
            resume_download=True,
        )
        log(f"Done: {repo_id}\n")
        written.append(local_dir)
    return written


def run(
    local_model_root: Optional[os.PathLike] = None,
    models: Optional[Mapping[str, str]] = None,
    snapshot_download_fn: Optional[Callable[..., object]] = None,
    command: Optional[str] = None,
):
    """Configure the environment, download all models and record a manifest."""
    configure_env()
    root = Path(LOCAL_MODEL_ROOT if local_model_root is None else local_model_root)
    written = download_all(
        local_model_root=root,
        models=models,
        snapshot_download_fn=snapshot_download_fn,
    )
    manifest = schema.build_manifest(
        "model_download",
        probe="download_models",
        config={"models": dict(MODELS if models is None else models)},
        command=command,
        inputs={"local_model_root": str(root)},
        extra={"downloaded": [str(p) for p in written]},
    )
    schema.write_manifest(root, manifest)
    return written
