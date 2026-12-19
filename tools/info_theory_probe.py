#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Convert AUROC (or a saved OOF prediction file) into information bits and
compare it against the label entropy.

Thin CLI wrapper around :mod:`crossvoi.probes.info_theory`.

Why
---
AUROC is an ordinal statistic: it says how well the score *ranks* positives
above negatives, but not how much information about the label the score
actually carries. This tool maps AUROC to a mutual-information estimate in
bits, comparable to the label entropy H(Y).

Two estimators (cross-checked against each other):

A. **Binormal model.** S | Y=0 ~ N(0,1), S | Y=1 ~ N(d,1):
   ``AUC = Phi(d / sqrt(2))`` and ``I(S; Y) = H(Y) - E_S[H_b(P(Y=1|S))]``.
B. **Empirical binning.** Equal-frequency bins + Miller-Madow correction.

Agreement between the two (typically within a few 1e-3 bit) is a sanity check.

Usage
-----
Evaluate saved OOF prediction files::

    python tools/info_theory_probe.py \
        --preds runs/random_cv_seed1/oof_preds.csv \
        --preds runs/sequence_cv_seed1/oof_preds.csv \
        --label-csv data/Origin_data.csv --protein-col OR --ligand-col SMILES

Each ``--preds`` file must contain a ``label`` column (0/1) and a ``prob``
column. Default name is the parent directory name.

Feed raw AUROCs instead (only the binormal estimator is available)::

    python tools/info_theory_probe.py --aucs random=0.912,sequence=0.884 \
        --pos-rate 0.054

Outputs (in ``--out``, default ``reports/info_theory``):

* ``bits_per_input.csv`` -- per-input AUROC, binned and binormal estimates,
  bits as a fraction of H(Y);
* ``exchange_rate.csv`` -- dI/dAUC over an AUROC grid;
* ``summary.json`` -- label structure, estimators, Fano lower bound;
* ``run_meta.json`` -- provenance manifest.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crossvoi.metrics.info import (  # noqa: E402,F401
    GRID,
    N_BINS,
    auc_rank,
    fano_pe,
    h_bin,
    mi_binned,
    mi_binormal,
)
from crossvoi.probes.info_theory import (  # noqa: E402,F401
    label_structure,
    run as _run,
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preds", action="append", default=[],
                    help="OOF CSV with 'label' and 'prob' columns (repeatable)")
    ap.add_argument("--name", action="append", default=[],
                    help="Names for --preds, in order (default: directory name)")
    ap.add_argument("--aucs", default=None,
                    help="Comma-separated name=auc pairs, e.g. a=0.91,b=0.88")
    ap.add_argument("--label-csv", default=None,
                    help="CSV used to compute label entropy and duplication")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--protein-col", default=None)
    ap.add_argument("--ligand-col", default=None)
    ap.add_argument("--pos-rate", type=float, default=None,
                    help="Positive rate for --aucs mode (default: from label CSV)")
    ap.add_argument("--out", default="reports/info_theory")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    _run(
        preds=args.preds,
        names=args.name,
        aucs=args.aucs,
        label_csv=args.label_csv,
        label_col=args.label_col,
        protein_col=args.protein_col,
        ligand_col=args.ligand_col,
        pos_rate=args.pos_rate,
        out=args.out,
    )


if __name__ == "__main__":
    main()
