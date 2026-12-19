# -*- coding: utf-8 -*-
"""Split helpers: convert a run's ``folds.json`` into ``idx,dataset`` CSVs.

Migrated from ``tools/folds_json_to_idx_csv.py``. The label-shuffle null
control must reuse the exact fold membership of a reference run, otherwise the
shuffle run and the real run differ in two ways at once (labels and folds) and
the comparison is confounded.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import pandas as pd

from crossvoi.core import schema


def fold_sort_key(name):
    """'fold_10' must sort after 'fold_9'."""
    digits = "".join(ch for ch in str(name) if ch.isdigit())
    return int(digits) if digits else 0


def run(
    folds: str,
    out_dir: str,
    prefix: str = "fold",
    overwrite: bool = False,
    command: Optional[str] = None,
):
    """Convert ``folds`` JSON to ``<out_dir>/<prefix><i>.csv`` files."""
    with open(folds) as fh:
        folds_data = json.load(fh)

    os.makedirs(out_dir, exist_ok=True)
    names = sorted(folds_data.keys(), key=fold_sort_key)

    all_train, all_val = [], []
    written = []
    for i, name in enumerate(names, start=1):
        entry = folds_data[name]
        train_ids = [int(x) for x in entry["train"]]
        val_ids = [int(x) for x in entry["val"]]
        if set(train_ids) & set(val_ids):
            raise SystemExit(f"[abort] {name} has rows in both train and val")
        frame = pd.DataFrame(
            {"idx": train_ids + val_ids,
             "dataset": ["train"] * len(train_ids) + ["val"] * len(val_ids)}
        )
        path = os.path.join(out_dir, f"{prefix}{i}.csv")
        if os.path.exists(path) and not overwrite:
            raise SystemExit(f"[abort] {path} exists (use --overwrite)")
        frame.to_csv(path, index=False)
        written.append(path)
        all_train.append(len(train_ids))
        all_val.append(len(val_ids))
        print(f"[write] {path}  train={len(train_ids):,}  val={len(val_ids):,}")

    # sanity: the union of val folds must cover every row exactly once
    flat = [i for name in names for i in folds_data[name]["val"]]
    if len(flat) != len(set(flat)):
        raise SystemExit(
            f"[abort] val folds overlap: {len(flat):,} rows but "
            f"{len(set(flat)):,} unique"
        )
    print(f"[ok] {len(names)} folds, val union = {len(set(flat)):,} rows (no overlap)")
    print(f"[ok] train sizes {min(all_train):,}..{max(all_train):,}, "
          f"val sizes {min(all_val):,}..{max(all_val):,}")

    manifest = schema.build_manifest(
        "folds_to_idx_csv", probe="folds_json_to_idx_csv",
        config={"prefix": prefix, "overwrite": overwrite},
        command=command,
        inputs={"folds": folds},
        extra={"n_folds": len(names), "val_union": len(set(flat)),
               "files": [Path(p).name for p in written]},
    )
    schema.write_manifest(Path(out_dir), manifest)
    return written
