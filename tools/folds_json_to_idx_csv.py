#!/usr/bin/env python
"""Convert a run's ``folds.json`` into the ``idx,dataset`` CSVs that
``train.py --split_strategy idx`` reads.

Why this exists
---------------
The label-shuffle null control must reuse the *exact* fold membership of a
reference run, otherwise the shuffle run and the real run differ in two ways at
once (labels and folds) and the comparison is confounded.  ``folds.json`` is
written by every cross-validation run and stores original ``idx`` values per
fold, which is precisely what the ``idx`` split strategy consumes.

Output layout (one file per fold, lexicographic order = fold order)::

    <out_dir>/<prefix>1.csv
    <out_dir>/<prefix>2.csv
    ...

Each file has two columns: ``idx`` (int) and ``dataset`` (``train`` / ``val``).

Usage
-----
    python tools/folds_json_to_idx_csv.py \
        --folds runs_poolfix/sequence_cv_seed1_20261024_185441/folds.json \
        --out_dir splits/shuffle_sequence_s1 --prefix fold
"""
import argparse
import json
import os

import pandas as pd


def fold_sort_key(name):
    """'fold_10' must sort after 'fold_9'."""
    digits = "".join(ch for ch in str(name) if ch.isdigit())
    return int(digits) if digits else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", required=True, help="path to a run's folds.json")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--prefix", default="fold")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    with open(args.folds) as fh:
        folds = json.load(fh)

    os.makedirs(args.out_dir, exist_ok=True)
    names = sorted(folds.keys(), key=fold_sort_key)

    all_train, all_val = [], []
    for i, name in enumerate(names, start=1):
        entry = folds[name]
        train_ids = [int(x) for x in entry["train"]]
        val_ids = [int(x) for x in entry["val"]]
        if set(train_ids) & set(val_ids):
            raise SystemExit(f"[abort] {name} has rows in both train and val")
        frame = pd.DataFrame(
            {"idx": train_ids + val_ids,
             "dataset": ["train"] * len(train_ids) + ["val"] * len(val_ids)}
        )
        path = os.path.join(args.out_dir, f"{args.prefix}{i}.csv")
        if os.path.exists(path) and not args.overwrite:
            raise SystemExit(f"[abort] {path} exists (use --overwrite)")
        frame.to_csv(path, index=False)
        all_train.append(len(train_ids))
        all_val.append(len(val_ids))
        print(f"[write] {path}  train={len(train_ids):,}  val={len(val_ids):,}")

    # sanity: the union of val folds must cover every row exactly once
    flat = [i for name in names for i in folds[name]["val"]]
    if len(flat) != len(set(flat)):
        raise SystemExit(
            f"[abort] val folds overlap: {len(flat):,} rows but "
            f"{len(set(flat)):,} unique"
        )
    print(f"[ok] {len(names)} folds, val union = {len(set(flat)):,} rows (no overlap)")
    print(f"[ok] train sizes {min(all_train):,}..{max(all_train):,}, "
          f"val sizes {min(all_val):,}..{max(all_val):,}")


if __name__ == "__main__":
    main()
