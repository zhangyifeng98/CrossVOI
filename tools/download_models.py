#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download the pretrained language models used for feature extraction.

WHY THIS EXISTS
---------------
``utils.py`` builds protein and ligand features with Hugging Face models
(ProtT5, ESM-2, ProtBERT, ChemBERTa-2). Training will silently start a download
on first use, which is slow and fails on machines without internet access. This
tool pre-fetches all of them into ``<project_root>/feature_models/`` so that
training runs offline and reproducibly.

WHEN TO RUN IT
--------------
Once, right after deploying the project and before the first
``data2feature.py`` / ``train.py`` invocation. Skip it if the models are already
present under ``feature_models/``.

WHAT IT PRODUCES
----------------
``feature_models/<local_name>/`` for each entry in ``MODELS``:

    prot_t5_xl_half -> Rostlab/prot_t5_xl_half_uniref50-enc
    esm2_650m       -> facebook/esm2_t33_650M_UR50D
    prot_bert       -> Rostlab/prot_bert
    chemberta2      -> DeepChem/ChemBERTa-77M-MTR

Total download is several GB. Downloads are resumable: re-running after an
interruption continues where it stopped.

NOTES
-----
* The script resolves the project root from its own location, so it can be
  launched from any working directory, and always writes to
  ``<project_root>/feature_models`` instead of a ``feature_models`` folder in
  the current shell.
* ``HF_ENDPOINT`` defaults to the hf-mirror.com mirror and can be overridden by
  exporting it beforehand. ``HF_HUB_ENABLE_HF_TRANSFER`` is enabled by default
  for faster transfers (requires the ``hf_transfer`` package; harmless if the
  variable is set but the package is absent, only without the speed-up).
* MolFormer is intentionally excluded: the installed Transformers version is
  incompatible with its legacy implementation.

USAGE
-----
    python3 tools/download_models.py

Requires the ``huggingface_hub`` package.
"""

import os
from pathlib import Path

from huggingface_hub import snapshot_download

# The script may be invoked from any working directory. Using the project root
# avoids accidentally creating a nested feature_models directory in the current shell.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_MODEL_ROOT = PROJECT_ROOT / "feature_models"
LOCAL_MODEL_ROOT.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

# Keep only the models actually supported by the current environment and project.
# MolFormer was intentionally excluded earlier because the installed Transformers
# version is not compatible with its legacy implementation and local loading path.
MODELS = {
    "prot_t5_xl_half": "Rostlab/prot_t5_xl_half_uniref50-enc",
    "esm2_650m": "facebook/esm2_t33_650M_UR50D",
    "prot_bert": "Rostlab/prot_bert",
    "chemberta2": "DeepChem/ChemBERTa-77M-MTR",
}

for local_name, repo_id in MODELS.items():
    local_dir = LOCAL_MODEL_ROOT / local_name
    print(f"Downloading {repo_id} -> {local_dir}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        resume_download=True,
    )
    print(f"Done: {repo_id}\n")
