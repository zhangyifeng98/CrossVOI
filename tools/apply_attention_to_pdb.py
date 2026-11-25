#!/usr/bin/env python
"""Paint a per-residue attention score onto a PDB file as B-factors.

The attention analysis works on OR51E2 residue numbers (1-320).  Any structure
of OR51E2 that uses the same numbering can be coloured directly:

    python tools/apply_attention_to_pdb.py \
        --pdb  OR51E2.pdb \
        --csv  reports/domain_attention/residue_attention.csv \
        --out  OR51E2_attention.pdb \
        --column fold_change_smoothed

Then in PyMOL:

    load OR51E2_attention.pdb, or
    spectrum b, white_red, or, 0.3, 3.0
    cartoon putty

or in ChimeraX:

    open OR51E2_attention.pdb
    color byattribute bfactor palette white:red range 0.3,3.0

Residues absent from the CSV (for example the T4 lysozyme fusion, nanobodies
or a different numbering scheme) keep B-factor 0 and are reported as skipped.

Nothing about the structure is modified except the B-factor column and the
``REMARK`` header.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import Dict, Tuple


def load_scores(path: str, column: str) -> Dict[int, float]:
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
          chain: str | None) -> Tuple[int, int, int]:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdb", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--column", default="fold_change_smoothed")
    parser.add_argument("--chain", default=None,
                        help="only paint this chain id (default: all chains)")
    args = parser.parse_args()

    out_path = args.out or os.path.splitext(args.pdb)[0] + "_attention.pdb"
    scores = load_scores(args.csv, args.column)
    painted, skipped, other = paint(args.pdb, out_path, scores, args.chain)

    print(f"[pdb] scores loaded      : {len(scores)} residues "
          f"({min(scores)}-{max(scores)})")
    print(f"[pdb] atoms painted      : {painted}")
    print(f"[pdb] atoms without score: {skipped}")
    print(f"[pdb] other lines        : {other}")
    print(f"[pdb] written            : {out_path}")
    if painted == 0:
        print("[pdb] WARNING: no atom matched a residue number; check the "
              "numbering of the input structure", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
