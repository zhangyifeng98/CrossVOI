# -*- coding: utf-8 -*-
"""Self-tests for the versioned core output schemas and provenance manifests.

Run directly (``python tests/test_schema.py``) or via pytest. Requires neither
GPU nor trained checkpoints.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from crossvoi.core import schema


def _minimal_payload(kind: str) -> dict:
    """Build the smallest payload that satisfies the schema's required keys."""
    spec = schema.get_schema(kind)
    config = {key: "x" for key in spec["required_config"]}
    payload = {
        "config": config,
        "n_shards": 1,
        "n_proteins_total": 1,
        "n_proteins_reported": 1,
        "seeds": [1],
        "route_agreement_bits_max_abs": 0.1,
        "per_representation": [
            {field: 0.0 for field in spec.get("record_fields", ())}
        ],
        "summary": [
            {field: 0.0 for field in spec.get("record_fields", ())}
        ],
        "matched_fraction": {"protein_swap": 1.0},
        "consistency": {"r_pearson_mean": 0.0},
        "effect_size": {"delta_median": 0.0},
        "verdict": {},
    }
    container = spec.get("record_container")
    if container and kind != "layerwise_trajectory":
        payload[container] = [
            {field: 0.0 for field in spec["record_fields"]}
        ]
    return payload


def test_schema_definitions():
    assert schema.schema_names() == (
        "attention_profile", "layerwise_trajectory", "rank_summary",
        "pathway_recovery", "occlusion_profile",
    )
    assert schema.SCHEMA_VERSION
    for kind, spec in schema.CORE_SCHEMAS.items():
        assert spec["title"] and spec["description"]
        assert spec["required_summary"] and spec["required_config"]
        assert spec["tables"] and spec["conventions"]
        assert spec["tables"]
    try:
        schema.get_schema("not_a_schema")
    except schema.SchemaError:
        pass
    else:
        raise AssertionError("unknown schema should raise")


def test_stamp_and_validate_summary():
    for kind in schema.schema_names():
        payload = schema.stamp_summary(_minimal_payload(kind), kind)
        assert payload["schema"] == kind
        assert payload["schema_version"] == schema.SCHEMA_VERSION
        assert schema.validate_summary(kind, payload) is payload

    # Missing required key -> SchemaError
    bad = schema.stamp_summary(_minimal_payload("rank_summary"), "rank_summary")
    del bad["verdict"]
    try:
        schema.validate_summary("rank_summary", bad)
    except schema.SchemaError as exc:
        assert "verdict" in str(exc)
    else:
        raise AssertionError("missing required key should raise")

    # Wrong schema tag -> SchemaError
    wrong = schema.stamp_summary(_minimal_payload("rank_summary"), "rank_summary")
    wrong["schema"] = "attention_profile"
    try:
        schema.validate_summary("rank_summary", wrong)
    except schema.SchemaError:
        pass
    else:
        raise AssertionError("schema mismatch should raise")

    # Missing record field -> SchemaError
    bad_record = schema.stamp_summary(_minimal_payload("rank_summary"), "rank_summary")
    bad_record["per_representation"] = [{"representation": "combined"}]
    try:
        schema.validate_summary("rank_summary", bad_record)
    except schema.SchemaError as exc:
        assert "ambient_dim" in str(exc)
    else:
        raise AssertionError("missing record field should raise")


def test_validate_tables():
    spec = schema.get_schema("attention_profile")
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for filename, columns in spec["tables"].items():
            target = directory / filename
            if filename.endswith(".csv"):
                target.write_text(",".join(columns) + "\n", encoding="utf-8")
            else:
                np.savez_compressed(target, **{key: np.zeros(1) for key in columns})
        schema.validate_tables("attention_profile", directory)

        # Remove one required column -> SchemaError
        (directory / "covered_extra.csv").write_text("x\n", encoding="utf-8")
        (directory / "coverage.csv").write_text("protein_idx\n", encoding="utf-8")
        try:
            schema.validate_tables("attention_profile", directory)
        except schema.SchemaError as exc:
            assert "coverage.csv" in str(exc)
        else:
            raise AssertionError("missing column should raise")


def test_manifest_roundtrip():
    manifest = schema.build_manifest(
        "rank_summary",
        probe="effective_rank",
        config={"split": "sequence", "n_rows_per_fold": 16},
        command="python tools/effective_rank.py",
        inputs={"runs_root": "runs_poolfix", "split": "sequence"},
    )
    assert manifest["schema"] == "rank_summary"
    assert manifest["schema_version"] == schema.SCHEMA_VERSION
    assert manifest["probe"] == "effective_rank"
    assert manifest["conventions"]  # core schema conventions are attached
    assert manifest["environment"]["python"]
    assert manifest["created_at"].endswith("Z")

    with tempfile.TemporaryDirectory() as tmp:
        target = schema.write_manifest(tmp, manifest)
        assert target.name == schema.MANIFEST_FILENAME
        import json

        loaded = json.loads(target.read_text(encoding="utf-8"))
        assert loaded == manifest

    # Non-core probes may use custom kinds and get no schema version.
    custom = schema.build_manifest("custom_probe", probe="tool", config={"a": 1})
    assert custom["schema_version"] is None
    assert custom["probe"] == "tool"


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"[ok] {name}")
    print("ALL TESTS PASSED")
