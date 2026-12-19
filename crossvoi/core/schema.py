# -*- coding: utf-8 -*-
"""Versioned output schemas and provenance manifests for the core probes.

Five core outputs are treated as a stable public contract (schema version
``SCHEMA_VERSION``):

    attention_profile      per-protein attention residue profiles
    layerwise_trajectory   per-layer (d_eff, I(Z;Y)) trajectory
    rank_summary           readout-layer effective-rank geometry
    pathway_recovery       pathway-level activation patching recovery
    occlusion_profile      residue-occlusion consistency / effect size

Every core probe writes

* ``SUMMARY.json``    the machine-readable summary document, stamped with
                      ``schema`` (= output kind) and ``schema_version``;
* ``run_meta.json``   the provenance manifest (command, inputs, config,
                      environment, plus per-schema conventions);
* probe-specific CSV / NPZ tables whose required columns / keys are listed in
  :data:`CORE_SCHEMAS`.

Other probes may write arbitrary files; they are not covered by the versioned
schema guarantee, but they can still use :func:`build_manifest` so that every
output directory carries provenance.
"""

from __future__ import annotations

import csv
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

from crossvoi.core.artifacts import command_line, read_json, write_json

SCHEMA_VERSION = "1.0"

SUMMARY_FILENAME = "SUMMARY.json"
MANIFEST_FILENAME = "run_meta.json"


class SchemaError(ValueError):
    """Raised when a core output does not conform to its declared schema."""


# ---------------------------------------------------------------------------
# The five core schemas
# ---------------------------------------------------------------------------
CORE_SCHEMAS: Dict[str, Dict[str, object]] = {
    "attention_profile": {
        "title": "Attention residue profile",
        "description": (
            "Per-protein attention residue profiles extracted from checkpoints and "
            "aggregated across seeds/folds. Primary tables are the per-protein "
            "summary, the cross-seed pairwise agreement and the seed-averaged "
            "profiles."
        ),
        "required_summary": (
            "config", "n_shards", "n_proteins_total", "n_proteins_reported",
            "seeds",
        ),
        "required_config": (
            "strategy", "min_seeds", "top_k", "n_shards", "seeds",
        ),
        "tables": {
            "protein_summary.csv": (
                "protein_idx", "name", "length", "n_seeds", "gini",
                "normalised_entropy", "seed_pearson_mean",
                "seed_peak_agreement", "top5_residues",
            ),
            "seed_agreement.csv": (
                "protein_idx", "seed_a", "seed_b", "pearson_r",
            ),
            "coverage.csv": (
                "protein_idx", "name", "length", "n_seeds", "seeds",
            ),
            "mean_profiles.npz": (
                "protein_idx", "length", "attn", "names",
            ),
        },
        "conventions": {
            "profile_axis": "protein residues (1-based index in tables)",
            "length": "true masked length, padding excluded",
            "seed_reduction": "mean profile over seeds; agreement is pairwise Pearson r on true length",
            "residue_profile": "mean attention received by each residue from positive ligands",
        },
    },
    "layerwise_trajectory": {
        "title": "Layerwise (d_eff, I(Z;Y)) trajectory",
        "description": (
            "Per-layer effective rank and label-information proxy (bits) for the "
            "protein stream, ligand stream and readout vector, pooled over the "
            "validation rows of each fold."
        ),
        "required_summary": (
            "config", "route_agreement_bits_max_abs", "summary",
        ),
        "required_config": (
            "split", "runs_root", "n_rows_per_shard", "probe_folds", "alpha",
            "n_shards", "split_mode",
        ),
        "record_container": "summary",
        "record_fields": (
            "representation", "depth", "dim", "n", "eff_rank_mean", "auc_mean",
            "bits_binormal_mean", "bits_binned_mean", "bits_per_effdim_mean",
        ),
        "tables": {
            "layerwise_per_shard.csv": (
                "seed", "fold", "shard", "representation", "depth", "dim",
                "n_rows", "eff_rank", "auc", "bits_binormal", "bits_binned",
                "bits_per_effdim",
            ),
            "layerwise_summary.csv": (
                "representation", "depth", "dim", "n", "eff_rank_mean",
                "auc_mean", "bits_binormal_mean", "bits_binned_mean",
                "bits_per_effdim_mean",
            ),
        },
        "conventions": {
            "pooling": "masked mean over the true sequence length",
            "eff_rank": "spectral entropy participation ratio (Roy & Vetterli 2007)",
            "bits": "binormal proxy (primary) and 20-quantile binned proxy (debias-corrected)",
            "probe_folds": "row-level random CV by default; group_protein / group_ligand split_mode",
            "rows": "validation rows only, subsampled per shard",
        },
    },
    "rank_summary": {
        "title": "Readout effective-rank summary",
        "description": (
            "Effective rank, rank90/rank95, utilization and mean pairwise cosine of "
            "the readout vectors (protein_pooled, ligand_pooled, combined) and of "
            "the input masked-mean references."
        ),
        "required_summary": ("config", "per_representation", "verdict"),
        "required_config": (
            "runs_root", "split", "n_rows_per_fold", "hidden_dim",
        ),
        "record_container": "per_representation",
        "record_fields": (
            "representation", "ambient_dim", "eff_rank_centered_mean",
            "eff_rank_raw_mean", "rank90_mean", "rank95_mean",
            "eff_rank_ratio_mean", "n_models",
        ),
        "tables": {
            "effrank_per_model.csv": (
                "seed", "fold", "run_dir", "hidden_dim", "representation",
                "ambient_dim", "n_rows", "eff_rank_centered", "eff_rank_raw",
                "rank90", "rank95", "eff_rank_ratio", "mean_pairwise_cosine",
            ),
        },
        "conventions": {
            "representations": (
                "protein_pooled / ligand_pooled / combined = classifier input "
                "slices; input_*_masked_mean = raw features masked-mean reference"
            ),
            "eff_rank": "spectral entropy participation ratio, centered (primary) and raw",
            "rows": "validation rows, subsampled per fold",
        },
    },
    "pathway_recovery": {
        "title": "Pathway activation-patching recovery",
        "description": (
            "Pathway-level activation patching under a corrupted-activation "
            "baseline: recovery of the corrupted logit difference, plus residual "
            "stream accounting."
        ),
        "required_summary": (
            "config", "matched_fraction", "summary",
        ),
        "required_config": (
            "split", "runs_root", "n_rows_per_shard", "batch_size", "kinds",
            "pathways", "n_shards",
        ),
        "record_container": "summary",
        "record_fields": (
            "kind", "pathway", "n", "recovery_mean", "recovery_median",
            "shard_median_mean", "shard_median_std",
        ),
        "tables": {
            "patching_by_shard.csv": (
                "shard", "seed", "fold", "kind", "pathway", "matched",
                "recovery", "d_patch", "d_corr",
            ),
            "patching_summary.csv": (
                "kind", "pathway", "n", "recovery_mean", "recovery_median",
                "shard_median_mean", "shard_median_std",
            ),
        },
        "conventions": {
            "recovery": "delta_patch / delta_corrupted; local linearisation, not a literal share",
            "rows": "validation rows only; labels not required",
        },
    },
    "occlusion_profile": {
        "title": "Residue occlusion profile",
        "description": (
            "Single-residue occlusion attribution: per-sample consistency across "
            "seeds, effect-size distribution and concentration, with position-"
            "shuffled null baselines."
        ),
        "required_summary": (
            "config", "consistency", "effect_size", "verdict",
        ),
        "required_config": (
            "runs_root", "split", "seeds", "n_sample", "occlusion_mode",
            "pooling",
        ),
        "tables": {
            "per_sample_consistency.csv": (
                "pos", "idx", "OR", "label", "prot_len", "lig_len",
                "r_pearson_mean", "null_r_mean", "delta_median", "gini",
            ),
            "per_or_consistency.csv": (
                "OR", "n_sample", "r_pearson_mean", "delta_median",
            ),
            "occlusion_profiles.npz": (
                "delta_mean", "delta_zero", "delta_ligand", "sample_idx",
                "labels", "prot_len", "lig_len",
            ),
        },
        "conventions": {
            "occlusion": "replace one residue / ligand token; delta = score change",
            "consistency": "cross-seed Pearson r of occlusion profiles vs shuffling null",
            "rows": "validation rows sampled per seed/fold",
        },
    },
}


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def schema_names() -> Tuple[str, ...]:
    """Names of the five versioned core outputs."""
    return tuple(CORE_SCHEMAS)


def get_schema(kind: str) -> Dict[str, object]:
    """Return the schema spec for ``kind`` (raises :class:`SchemaError`)."""
    if kind not in CORE_SCHEMAS:
        raise SchemaError(
            f"Unknown core schema '{kind}'. Known schemas: {', '.join(CORE_SCHEMAS)}"
        )
    return CORE_SCHEMAS[kind]


def stamp_summary(payload: Dict[str, object], kind: str) -> Dict[str, object]:
    """Return a copy of ``payload`` with ``schema`` / ``schema_version`` stamped."""
    get_schema(kind)
    stamped: Dict[str, object] = {"schema": kind, "schema_version": SCHEMA_VERSION}
    for key, value in payload.items():
        stamped[key] = value
    return stamped


def validate_summary(kind: str, payload: Dict[str, object]) -> Dict[str, object]:
    """Validate a SUMMARY.json payload against the core schema ``kind``.

    Returns ``payload`` on success; raises :class:`SchemaError` listing every
    missing or mismatched field otherwise.
    """
    spec = get_schema(kind)
    errors = []

    if payload.get("schema") != kind:
        errors.append(f"summary['schema'] must be '{kind}', got {payload.get('schema')!r}")
    if payload.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"summary['schema_version'] must be '{SCHEMA_VERSION}', "
            f"got {payload.get('schema_version')!r}"
        )

    for key in spec["required_summary"]:  # type: ignore[union-attr]
        if key not in payload:
            errors.append(f"summary is missing required key '{key}'")

    config = payload.get("config")
    if not isinstance(config, dict):
        errors.append("summary['config'] must be a dict")
    else:
        for key in spec["required_config"]:  # type: ignore[union-attr]
            if key not in config:
                errors.append(f"config is missing required key '{key}'")

    container = spec.get("record_container")
    fields = spec.get("record_fields")
    if container and fields:
        records = payload.get(container)
        if not isinstance(records, list) or not records:
            errors.append(f"summary['{container}'] must be a non-empty list of records")
        else:
            for index, record in enumerate(records):
                if not isinstance(record, dict):
                    errors.append(f"{container}[{index}] is not a dict")
                    continue
                for key in fields:  # type: ignore[union-attr]
                    if key not in record:
                        errors.append(f"{container}[{index}] is missing field '{key}'")

    if errors:
        raise SchemaError(f"{kind} summary invalid: " + "; ".join(errors))
    return payload


def _csv_header(path: Path) -> Tuple[str, ...]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        return tuple(next(reader, []))


def validate_tables(kind: str, out_dir) -> None:
    """Check that every schema table exists and has the required columns/keys."""
    spec = get_schema(kind)
    directory = Path(out_dir)
    errors = []
    for filename, required in spec["tables"].items():  # type: ignore[union-attr]
        target = directory / filename
        if not target.exists():
            errors.append(f"missing table '{filename}'")
            continue
        if filename.endswith(".csv"):
            header = _csv_header(target)
            missing = [col for col in required if col not in header]
            if missing:
                errors.append(f"{filename} is missing columns: {missing}")
        elif filename.endswith(".npz"):
            import numpy as np

            with np.load(target, allow_pickle=True) as payload:
                missing = [key for key in required if key not in payload]
            if missing:
                errors.append(f"{filename} is missing keys: {missing}")
    if errors:
        raise SchemaError(f"{kind} tables invalid in {directory}: " + "; ".join(errors))


def validate_output(kind: str, out_dir) -> None:
    """Validate both ``SUMMARY.json`` and the schema tables in ``out_dir``."""
    directory = Path(out_dir)
    summary_path = directory / SUMMARY_FILENAME
    if not summary_path.exists():
        raise SchemaError(f"{kind} output has no {SUMMARY_FILENAME} in {directory}")
    validate_summary(kind, read_json(summary_path))
    validate_tables(kind, directory)


# ---------------------------------------------------------------------------
# Provenance manifest
# ---------------------------------------------------------------------------
def _environment() -> Dict[str, str]:
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    try:
        import numpy as np
        env["numpy"] = np.__version__
    except Exception:  # pragma: no cover
        pass
    try:
        import torch
        env["torch"] = torch.__version__
    except Exception:  # pragma: no cover
        pass
    return env


def build_manifest(
    kind: str,
    probe: str,
    config: Optional[Dict[str, object]] = None,
    command: Optional[str] = None,
    inputs: Optional[Dict[str, object]] = None,
    extra: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Build the standard provenance manifest for a core probe run.

    ``kind`` is one of :func:`schema_names` (or any custom string for probes
    outside the core contract). ``inputs`` records the data origins
    (runs root, split, feature cache, dataset); ``config`` records the probe
    parameters and reduction conventions.
    """
    spec = CORE_SCHEMAS.get(kind)
    conventions = dict(spec.get("conventions", {})) if spec else {}
    manifest: Dict[str, object] = {
        "schema": kind,
        "schema_version": SCHEMA_VERSION if spec else None,
        "probe": probe,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": command or command_line(),
        "inputs": dict(inputs or {}),
        "config": dict(config or {}),
        "conventions": conventions,
        "environment": _environment(),
    }
    if extra:
        manifest.update(extra)
    return manifest


def write_manifest(out_dir, manifest: Dict[str, object],
                   filename: str = MANIFEST_FILENAME) -> Path:
    """Write the provenance manifest into ``out_dir``."""
    target = Path(out_dir) / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, manifest)
    return target


__all__ = [
    "CORE_SCHEMAS",
    "MANIFEST_FILENAME",
    "SCHEMA_VERSION",
    "SUMMARY_FILENAME",
    "SchemaError",
    "build_manifest",
    "get_schema",
    "schema_names",
    "stamp_summary",
    "validate_output",
    "validate_summary",
    "validate_tables",
    "write_manifest",
]
