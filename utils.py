"""Feature extraction utilities for protein and small-molecule sequences.

This module exposes a small set of callable functions that convert biological
or chemical sequences into fixed-size feature vectors.

Protein functions:
    - protein_to_prott5
    - protein_to_esm2
    - protein_to_protbert

SMILES functions:
    - smiles_to_chemberta2
    - smiles_to_molformer
    - smiles_to_morgan_fingerprint

All functions accept either a single string or a list of strings and return a
NumPy array. For a single input, the output is 1D; for multiple inputs, the
output is 2D with shape [num_samples, feature_dim].
"""

from __future__ import annotations

import os
import re
from typing import Iterable, List, Sequence, Union
import numpy as np

# All checkpoints are downloaded to the project's feature_models directory.
# We intentionally load from this location instead of Hugging Face Hub to keep the
# code deterministic and to work in an environment without internet access.
LOCAL_MODEL_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "feature_models")
LOCAL_MODEL_DIRS = {
    "prot_t5": os.path.join(LOCAL_MODEL_ROOT, "prot_t5_xl_half"),
    "esm2": os.path.join(LOCAL_MODEL_ROOT, "esm2_650m"),
    "prot_bert": os.path.join(LOCAL_MODEL_ROOT, "prot_bert"),
    "chemberta2": os.path.join(LOCAL_MODEL_ROOT, "chemberta2"),
    "molformer": os.path.join(LOCAL_MODEL_ROOT, "molformer"),
}

# Model/tokenizer caches. The project was repeatedly reloading the same local
# checkpoints for every single sequence, which is extremely slow and produces the
# repeated warning spam seen during training. We cache each model once per process
# and reuse it across all rows in the dataset.
_MODEL_CACHE = {}
_TOKENIZER_CACHE = {}

# These are kept only for compatibility with the rest of the environment.
# The actual model loading path is controlled by LOCAL_MODEL_DIRS above.
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


def _get_device():
    """Return the device that should be used for model execution.

    The project intentionally prefers GPU when it is available so that all local
    checkpoints run on the accelerator instead of falling back to CPU.
    """
    if torch is None:
        return "cpu"
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _move_inputs_to_device(inputs, device):
    """Move tensor inputs to the active device while preserving non-tensor values."""
    moved = {}
    for key, value in inputs.items():
        if hasattr(value, "to"):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def _ensure_list(values: Union[str, Sequence[str], Iterable[str]]) -> List[str]:
    """Normalize input into a list of strings."""
    if isinstance(values, str):
        return [values]
    return list(values)


def _resolve_local_model_dir(model_key: str) -> str:
    """Return the downloaded model directory under feature_models.

    The code intentionally prefers the local directory over Hugging Face Hub.
    This keeps the feature extractor deterministic and avoids network failures.
    """
    model_dir = LOCAL_MODEL_DIRS[model_key]
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(
            f"Local model directory for '{model_key}' was not found: {model_dir}. "
            "Please download the model into feature_models before calling the extractor."
        )
    return model_dir


def _to_numpy_batch(vectors):
    """Convert a batch of vectors into a NumPy array."""
    arr = np.asarray(vectors)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return arr


def _mean_pool_last_hidden_state(last_hidden_state, attention_mask):
    """Mean-pool Transformer hidden states over valid tokens."""
    if torch is None:
        raise ImportError("PyTorch is required for model-based embedding extraction.")

    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    masked = torch.sum(last_hidden_state * mask, dim=1)
    denom = torch.clamp(mask.sum(dim=1), min=1e-9)
    return masked / denom


def _strip_special_tokens(hidden, attention_mask, expected_valid_tokens=None):
    """Drop special tokens while preserving the real residue count.

    Different tokenizers add different boundary markers. The common pattern is:
    - BERT-like models: keep only the real residues, dropping the leading and
      trailing special tokens.
    - T5-like models: may insert only one extra boundary token, so we trim the
      trailing edge instead of dropping both ends in all cases.
    """
    if hidden.dim() == 2:
        valid_len = int(attention_mask.sum().item())
        if expected_valid_tokens is not None:
            expected = int(expected_valid_tokens[0] if isinstance(expected_valid_tokens, (list, tuple)) else expected_valid_tokens)
            if valid_len > expected + 1:
                return hidden[1:valid_len - 1].cpu().numpy()
            if valid_len == expected + 1:
                return hidden[:-1].cpu().numpy()
            return hidden[:valid_len].cpu().numpy()

        if valid_len >= 3:
            return hidden[1:valid_len - 1].cpu().numpy()
        return hidden[:valid_len].cpu().numpy()

    outputs = []
    for i in range(hidden.size(0)):
        valid_len = int(attention_mask[i].sum().item())
        row = hidden[i]
        if expected_valid_tokens is not None:
            expected = int(expected_valid_tokens[i])
            if valid_len > expected + 1:
                trimmed = row[1:valid_len - 1]
            elif valid_len == expected + 1:
                trimmed = row[:-1]
            else:
                trimmed = row[:valid_len]
            if trimmed.size(0) > expected:
                trimmed = trimmed[:expected]
        else:
            if valid_len >= 3:
                trimmed = row[1:valid_len - 1]
            else:
                trimmed = row[:valid_len]
        outputs.append(trimmed)

    return torch.stack(outputs)


def _prepare_protein_sequence(sequence: str) -> str:
    """Normalize protein strings for transformer models."""
    seq = "".join(str(sequence).split())
    seq = seq.upper()
    seq = re.sub(r"[UZOB]", "X", seq)
    return " ".join(seq)


def _get_or_load_transformer(model_key: str, model_loader, tokenizer_loader, **kwargs):
    """Return a cached tokenizer/model pair to avoid reloading checkpoints repeatedly."""
    cache_key = (model_key, tuple(sorted(kwargs.items())))
    if cache_key not in _TOKENIZER_CACHE or cache_key not in _MODEL_CACHE:
        local_dir = _resolve_local_model_dir(model_key)
        tokenizer = tokenizer_loader(local_dir, local_files_only=True, **kwargs)
        model = model_loader(local_dir, local_files_only=True, **kwargs)
        device = _get_device()
        model.to(device)
        model.eval()
        _TOKENIZER_CACHE[cache_key] = tokenizer
        _MODEL_CACHE[cache_key] = model
    return _TOKENIZER_CACHE[cache_key], _MODEL_CACHE[cache_key]


def _encode_transformer_sequences(model_key: str, sequences: Sequence[str], pooled: bool = True):
    """Load a local Hugging Face checkpoint and return protein embeddings.

    Parameters
    ----------
    model_key : str
        One of the configured local checkpoint names.
    sequences : Sequence[str]
        Protein sequences to encode.
    pooled : bool, default=True
        If True, return a single pooled vector per sequence. If False, return the
        per-token hidden representation for residue-level use cases.

    The loader is intentionally local-only. We do not use the Hub as a fallback,
    because the model files have already been downloaded into feature_models.
    """
    if torch is None:
        raise ImportError("PyTorch is required for transformer-based feature extraction.")

    try:
        from transformers import AutoModel, AutoTokenizer
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "The 'transformers' package is required for model-based embedding extraction."
        ) from exc

    tokenizer, model = _get_or_load_transformer(
        model_key,
        model_loader=AutoModel.from_pretrained,
        tokenizer_loader=AutoTokenizer.from_pretrained,
    )
    device = _get_device()
    model.to(device)
    model.eval()

    normalized = [
        _prepare_protein_sequence(seq) if model_key == "prot_bert" or model_key == "prot_t5" else str(seq)
        for seq in sequences
    ]
    tokens = tokenizer(
        normalized,
        return_tensors='pt',
        padding=True,
        truncation=True,
        max_length=1024,
    )
    tokens = _move_inputs_to_device(tokens, device)

    with torch.no_grad():
        outputs = model(**tokens)
        hidden = outputs.last_hidden_state
        if pooled:
            pooled_hidden = _mean_pool_last_hidden_state(hidden, tokens["attention_mask"])
            vectors = pooled_hidden.cpu().numpy()
            return vectors[0] if len(sequences) == 1 else vectors

        attention_mask = tokens["attention_mask"].to(hidden.device)
        masked_hidden = hidden * attention_mask.unsqueeze(-1).float()
        if len(sequences) == 1:
            real_len = len(str(sequences[0]).replace(" ", ""))
            return _strip_special_tokens(masked_hidden[0], attention_mask[0], [real_len]).astype(np.float32)
        expected = [len(str(seq).replace(" ", "")) for seq in sequences]
        trimmed = _strip_special_tokens(masked_hidden, attention_mask, expected)
        return trimmed.astype(np.float32)


def _encode_esm2_local(sequences: Sequence[str], pooled: bool = True):
    """Load the local ESM-2 checkpoint with the environment's available API.

    The installed Transformers version in this environment is 4.19.2, which does
    not ship the ESM tokenizer/model classes at the top level. The checkpoint is
    valid, but it requires a newer Transformers release to load natively.
    """
    if torch is None:
        raise ImportError("PyTorch is required for transformer-based feature extraction.")

    try:
        from transformers import EsmModel, EsmTokenizer
    except ImportError as exc:
        raise ImportError(
            "The installed Transformers version does not support ESM-2 local loading. "
            "Please upgrade transformers to a version that includes the ESM model classes "
            "(for example, a newer 4.25+ build), or use a separate environment built for ESM."
        ) from exc

    cache_key = ("esm2",)
    if cache_key not in _TOKENIZER_CACHE or cache_key not in _MODEL_CACHE:
        local_dir = _resolve_local_model_dir("esm2")
        tokenizer = EsmTokenizer.from_pretrained(local_dir, local_files_only=True)
        model = EsmModel.from_pretrained(local_dir, local_files_only=True)
        device = _get_device()
        model.to(device)
        model.eval()
        _TOKENIZER_CACHE[cache_key] = tokenizer
        _MODEL_CACHE[cache_key] = model
    tokenizer = _TOKENIZER_CACHE[cache_key]
    model = _MODEL_CACHE[cache_key]
    device = _get_device()
    model.to(device)
    model.eval()

    tokens = tokenizer(
        list(sequences),
        return_tensors='pt',
        padding=True,
        truncation=True,
        max_length=1024,
    )
    tokens = _move_inputs_to_device(tokens, device)

    with torch.no_grad():
        outputs = model(**tokens)
        hidden = outputs.last_hidden_state
        if pooled:
            pooled_hidden = _mean_pool_last_hidden_state(hidden, tokens["attention_mask"])
            vectors = pooled_hidden.cpu().numpy()
            return vectors[0] if len(sequences) == 1 else vectors

        attention_mask = tokens["attention_mask"].to(hidden.device)
        masked_hidden = hidden * attention_mask.unsqueeze(-1).float()
        if len(sequences) == 1:
            real_len = len(str(sequences[0]).replace(" ", ""))
            return _strip_special_tokens(masked_hidden[0], attention_mask[0], [real_len]).astype(np.float32)
        expected = [len(str(seq).replace(" ", "")) for seq in sequences]
        trimmed = _strip_special_tokens(masked_hidden, attention_mask, expected)
        return trimmed.astype(np.float32)


def protein_to_prott5(protein_sequence: Union[str, Sequence[str]], pooled: bool = True):
    """Encode protein sequences using the locally downloaded ProtT5 checkpoint.

    Parameters
    ----------
    protein_sequence : str or list[str]
        Amino-acid sequence(s) to encode.
    pooled : bool, default=True
        If True, return a single pooled embedding per sequence. If False, return
        residue-level hidden states with shape [seq_len, hidden_dim] for a single
        sequence, or [batch, max_len, hidden_dim] for multiple sequences.
    """
    seqs = _ensure_list(protein_sequence)
    seqs = [_prepare_protein_sequence(seq) for seq in seqs]

    try:
        from transformers import T5EncoderModel, T5Tokenizer
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "The 'transformers' package is required for ProtT5 embedding extraction."
        ) from exc

    cache_key = ("prot_t5",)
    if cache_key not in _TOKENIZER_CACHE or cache_key not in _MODEL_CACHE:
        model_dir = _resolve_local_model_dir("prot_t5")
        tokenizer = T5Tokenizer.from_pretrained(model_dir, local_files_only=True, do_lower_case=False)
        model = T5EncoderModel.from_pretrained(model_dir, local_files_only=True)
        device = _get_device()
        model.to(device)
        model.eval()
        _TOKENIZER_CACHE[cache_key] = tokenizer
        _MODEL_CACHE[cache_key] = model
    tokenizer = _TOKENIZER_CACHE[cache_key]
    model = _MODEL_CACHE[cache_key]
    device = _get_device()
    model.to(device)
    model.eval()

    tokens = tokenizer(
        seqs,
        return_tensors='pt',
        padding=True,
        truncation=True,
        max_length=1024,
    )
    tokens = _move_inputs_to_device(tokens, device)

    with torch.no_grad():
        outputs = model(**tokens)
        hidden = outputs.last_hidden_state
        if pooled:
            pooled_hidden = _mean_pool_last_hidden_state(hidden, tokens['attention_mask'])
            vectors = pooled_hidden.cpu().numpy()
            if len(seqs) == 1:
                return np.asarray(vectors[0], dtype=np.float32).reshape(-1)
            return np.asarray(vectors, dtype=np.float32)

        attention_mask = tokens['attention_mask'].to(hidden.device)
        masked_hidden = hidden * attention_mask.unsqueeze(-1).float()
        if len(seqs) == 1:
            seq_len = len(str(seqs[0]).replace(" ", ""))
            return _strip_special_tokens(masked_hidden[0], attention_mask[0], [seq_len]).astype(np.float32)
        expected = [len(str(seq).replace(" ", "")) for seq in seqs]
        trimmed = _strip_special_tokens(masked_hidden, attention_mask, expected)
        return trimmed.astype(np.float32)


def protein_to_esm2(protein_sequence: Union[str, Sequence[str]], pooled: bool = True):
    """Encode protein sequences using the locally downloaded ESM-2 checkpoint.

    Set pooled=False to return residue-level hidden states instead of the default
    pooled sequence embedding.
    """
    seqs = _ensure_list(protein_sequence)
    vectors = _encode_esm2_local(sequences=seqs, pooled=pooled)
    if pooled:
        if len(seqs) == 1:
            return np.asarray(vectors, dtype=np.float32).reshape(-1)
        return np.asarray(vectors, dtype=np.float32)
    if len(seqs) == 1:
        return np.asarray(vectors, dtype=np.float32)
    return np.asarray(vectors, dtype=np.float32)


def protein_to_prott5_residue(protein_sequence: Union[str, Sequence[str]]):
    """Backward-compatible wrapper for residue-level ProtT5 features."""
    return protein_to_prott5(protein_sequence, pooled=False)


def protein_to_esm2_residue(protein_sequence: Union[str, Sequence[str]]):
    """Backward-compatible wrapper for residue-level ESM-2 features."""
    return protein_to_esm2(protein_sequence, pooled=False)


def protein_to_protbert_residue(protein_sequence: Union[str, Sequence[str]]):
    """Backward-compatible wrapper for residue-level ProtBERT features."""
    return protein_to_protbert(protein_sequence, pooled=False)


def protein_to_protbert(protein_sequence: Union[str, Sequence[str]], pooled: bool = True):
    """Encode protein sequences using the locally downloaded ProtBERT checkpoint.

    Set pooled=False to return residue-level hidden states instead of the default
    pooled sequence embedding.
    """
    seqs = _ensure_list(protein_sequence)
    vectors = _encode_transformer_sequences(model_key='prot_bert', sequences=seqs, pooled=pooled)
    if pooled:
        if len(seqs) == 1:
            return np.asarray(vectors, dtype=np.float32).reshape(-1)
        return np.asarray(vectors, dtype=np.float32)
    if len(seqs) == 1:
        return np.asarray(vectors, dtype=np.float32)
    return np.asarray(vectors, dtype=np.float32)


def _encode_smiles_transformer(model_key: str, smiles: Sequence[str], pooled: bool = True, trust_remote_code: bool = False):
    """Load a local chemical model and produce transformer embeddings.

    For sequence-level tasks, keep pooled=True to return a single embedding per
    molecule. For token-level tasks, set pooled=False to return the per-token
    hidden states after masking padded positions.
    """
    if torch is None:
        raise ImportError("PyTorch is required for transformer-based feature extraction.")

    try:
        from transformers import AutoModel, AutoTokenizer
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "The 'transformers' package is required for chemical language model embeddings."
        ) from exc

    cache_key = (model_key, trust_remote_code)
    if cache_key not in _TOKENIZER_CACHE or cache_key not in _MODEL_CACHE:
        model_dir = _resolve_local_model_dir(model_key)
        tokenizer = AutoTokenizer.from_pretrained(
            model_dir,
            local_files_only=True,
            trust_remote_code=trust_remote_code,
        )
        model = AutoModel.from_pretrained(
            model_dir,
            local_files_only=True,
            trust_remote_code=trust_remote_code,
        )
        device = _get_device()
        model.to(device)
        model.eval()
        _TOKENIZER_CACHE[cache_key] = tokenizer
        _MODEL_CACHE[cache_key] = model
    tokenizer = _TOKENIZER_CACHE[cache_key]
    model = _MODEL_CACHE[cache_key]
    device = _get_device()
    model.to(device)
    model.eval()

    tokens = tokenizer(
        list(smiles),
        return_tensors='pt',
        padding=True,
        truncation=True,
        max_length=512,
    )
    tokens = _move_inputs_to_device(tokens, device)

    with torch.no_grad():
        outputs = model(**tokens)
        hidden = outputs.last_hidden_state
        if pooled:
            pooled_hidden = _mean_pool_last_hidden_state(hidden, tokens["attention_mask"])
            vectors = pooled_hidden.cpu().numpy()
            return vectors[0] if len(smiles) == 1 else vectors

        attention_mask = tokens["attention_mask"].to(hidden.device)
        masked_hidden = hidden * attention_mask.unsqueeze(-1).float()
        if len(smiles) == 1:
            valid_len = int(attention_mask[0].sum().item())
            if valid_len >= 3:
                return masked_hidden[0, 1:valid_len - 1].cpu().numpy()
            return masked_hidden[0, :valid_len].cpu().numpy()

        trimmed = []
        for i in range(masked_hidden.size(0)):
            valid_len = int(attention_mask[i].sum().item())
            if valid_len >= 3:
                trimmed.append(masked_hidden[i, 1:valid_len - 1].cpu().numpy())
            else:
                trimmed.append(masked_hidden[i, :valid_len].cpu().numpy())
        return np.stack(trimmed)


def smiles_to_chemberta2(smiles: Union[str, Sequence[str]], pooled: bool = True):
    """Encode SMILES strings using the locally downloaded ChemBERTa checkpoint.

    Set pooled=False to return token-level hidden states rather than a single
    pooled molecular embedding.
    """
    seqs = _ensure_list(smiles)
    vectors = _encode_smiles_transformer(model_key='chemberta2', smiles=seqs, pooled=pooled)
    if pooled:
        if len(seqs) == 1:
            return np.asarray(vectors, dtype=np.float32).reshape(-1)
        return np.asarray(vectors, dtype=np.float32)
    if len(seqs) == 1:
        return np.asarray(vectors, dtype=np.float32)
    return np.asarray(vectors, dtype=np.float32)


def smiles_to_molformer(smiles: Union[str, Sequence[str]], pooled: bool = True):
    """Temporarily exclude MolFormer due to local checkpoint incompatibility.

    The downloaded MolFormer checkpoint depends on a legacy Transformers API
    (`create_bidirectional_mask` from `transformers.masking_utils`), which is no
    longer present in the current environment. We therefore keep the function
    defined but intentionally raise a clear compatibility error instead of
    attempting a load that will fail in import time.
    """
    raise ImportError(
        "MolFormer is temporarily excluded from this environment because the local "
        "checkpoint depends on a legacy Transformers API that is not available in the "
        "installed version. Keep ChemBERTa-2 and Morgan fingerprints enabled while the "
        "MolFormer environment is rebuilt or downgraded to a compatible Transformers version."
    )


def smiles_to_morgan_fingerprint(smiles: Union[str, Sequence[str]], radius: int = 2, n_bits: int = 2048):
    """Convert SMILES strings to Morgan fingerprints.

    Parameters
    ----------
    smiles : str or list[str]
        One or more SMILES strings.
    radius : int, default=2
        Fingerprint radius.
    n_bits : int, default=2048
        Fingerprint bit size.

    Returns
    -------
    np.ndarray
        1D vector for a single input or 2D array for multiple inputs.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "RDKit is required for Morgan fingerprint generation."
        ) from exc

    seqs = _ensure_list(smiles)
    result = []

    for s in seqs:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            raise ValueError(f"Invalid SMILES string: {s}")

        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
        arr = np.fromiter(fp, dtype=np.uint8, count=n_bits)
        result.append(arr.astype(np.float32))

    arr = np.asarray(result, dtype=np.float32)
    if len(seqs) == 1:
        return arr[0]
    return arr


__all__ = [
    'protein_to_prott5',
    'protein_to_esm2',
    'protein_to_protbert',
    'protein_to_prott5_residue',
    'protein_to_esm2_residue',
    'protein_to_protbert_residue',
    'smiles_to_chemberta2',
    'smiles_to_molformer',
    'smiles_to_morgan_fingerprint',
]
