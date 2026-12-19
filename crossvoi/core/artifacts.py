# -*- coding: utf-8 -*-
"""Artifact helpers: output directories, JSON and manifest writing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional


class _JsonEncoder(json.JSONEncoder):
    """JSON encoder that tolerates numpy scalars / arrays."""

    def default(self, obj):  # noqa: D401
        try:
            import numpy as np
        except ImportError:  # pragma: no cover
            return super().default(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        return super().default(obj)


def ensure_dir(path) -> Path:
    """``mkdir -p`` and return the path as ``Path``."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def write_json(path, payload: Any) -> None:
    """Write ``payload`` as pretty JSON (creating parent directories)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, cls=_JsonEncoder)


def read_json(path) -> Any:
    """Read a JSON file."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_manifest(out_dir, payload: Dict[str, object],
                   filename: str = "run_meta.json") -> Path:
    """Write the provenance manifest for a probe run into ``out_dir``."""
    target = ensure_dir(out_dir) / filename
    write_json(target, payload)
    return target


def command_line(argv: Optional[list] = None) -> str:
    """Return the invocation string recorded in manifests."""
    import sys

    args = sys.argv if argv is None else argv
    return " ".join(str(item) for item in args)
