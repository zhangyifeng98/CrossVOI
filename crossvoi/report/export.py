# -*- coding: utf-8 -*-
"""Export helpers: paint per-residue scores onto a PDB file as B-factors.

Core logic extracted from ``tools/apply_attention_to_pdb.py``.  The CLI in
``tools/`` re-exports :func:`load_scores` / :func:`paint` and calls :func:`run`.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

from crossvoi.core import schema


def load_scores(path: str, column: str) -> Dict[int, float]:
    """Read ``ref_res`` -> score mapping for ``column`` from a CSV file."""
    scores: Dict[int, float] = {}
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        if column not in reader.fieldnames:
            raise SystemExit(f"column {column!r} not in {path}; "
                             f"available: {', '.join(reader.fieldnames)}")
        for row in reader:
            try:
                scores[int(row["ref_res"])] = float(row[column])
            except (KeyError, ValueError):
                continue
    if not scores:
        raise SystemExit(f"no usable rows in {path}")
    return scores


def paint(pdb_in: str, pdb_out: str, scores: Dict[int, float],
          chain: Optional[str]) -> Tuple[int, int, int]:
    """Write ``pdb_out`` with residue scores in the B-factor column."""
    lo, hi = min(scores.values()), max(scores.values())
    painted, skipped, other = 0, 0, 0
    out_lines = [
        f"REMARK 900 attention score from {os.path.basename(pdb_out)}\n",
        f"REMARK 900 value range {lo:.4f} .. {hi:.4f} written to B-factor\n",
        "REMARK 900 residues without a score keep B-factor 0.00\n",
    ]
    with open(pdb_in) as handle:
        for line in handle:
            if line.startswith(("ATOM  ", "HETATM")) and line[21] == (chain or line[21]):
                try:
                    resseq = int(line[22:26])
                except ValueError:
                    resseq = -1
                if resseq in scores:
                    out_lines.append(f"{line[:60]}{scores[resseq]:6.2f}{line[66:]}")
                    painted += 1
                    continue
                skipped += 1
            else:
                other += 1
            out_lines.append(line)
    with open(pdb_out, "w") as handle:
        handle.writelines(out_lines)
    return painted, skipped, other


def run(
    pdb: str,
    csv_path: str,
    out: Optional[str] = None,
    column: str = "fold_change_smoothed",
    chain: Optional[str] = None,
    command: Optional[str] = None,
):
    """Paint ``csv_path`` scores onto ``pdb`` and record a manifest.

    Preserves the exact stdout / stderr behaviour of the original script,
    including ``SystemExit(1)`` when no atom was painted.
    """
    out_path = out or os.path.splitext(pdb)[0] + "_attention.pdb"
    scores = load_scores(csv_path, column)
    painted, skipped, other = paint(pdb, out_path, scores, chain)

    print(f"[pdb] scores loaded      : {len(scores)} residues "
          f"({min(scores)}-{max(scores)})")
    print(f"[pdb] atoms painted      : {painted}")
    print(f"[pdb] atoms without score: {skipped}")
    print(f"[pdb] other lines        : {other}")
    print(f"[pdb] written            : {out_path}")

    manifest = schema.build_manifest(
        "pdb_export",
        probe="apply_attention_to_pdb",
        config={"column": column, "chain": chain},
        command=command,
        inputs={"pdb": pdb, "csv": csv_path},
        extra={
            "out_path": out_path,
            "n_scores": len(scores),
            "painted": painted,
            "skipped": skipped,
        },
    )
    schema.write_manifest(Path(out_path).parent, manifest)

    if painted == 0:
        print("[pdb] WARNING: no atom matched a residue number; check the "
              "numbering of the input structure", file=sys.stderr)
        raise SystemExit(1)
    return {
        "out_path": out_path,
        "scores": scores,
        "painted": painted,
        "skipped": skipped,
        "other": other,
    }
