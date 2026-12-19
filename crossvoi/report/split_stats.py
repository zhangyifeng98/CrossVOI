#!/usr/bin/env python3
"""A1 — cross-validation split statistics and cross-fold leakage audit.

This tool answers three questions about every CV split used in the project:

1. **How big is each fold?** rows / positives / positive rate / unique OR /
   unique proteins / unique ligands, separately for train and validation.
2. **Is the grouping actually respected?** For a ``sequence`` split no protein
   may appear in both train and validation of the same fold; for ``smiles`` no
   ligand may; for the similarity splits no above-threshold pair may cross a
   fold boundary.
3. **Do the persisted fold assignments agree with what is on disk elsewhere?**
   ``runs_poolfix/<run>/folds.json`` is the object every downstream analysis
   actually consumes, so it is compared against ``splits/<dir>/split0k.csv``
   for the index-driven splits, and checked for coverage / disjointness.

Everything here is **read-only**.  The tool never writes to ``data/``,
``splits/`` or ``runs_poolfix/``; it only emits reports under ``--out_dir``.

Two independent leakage measures are reported because they answer different
questions:

* ``shared_seq`` / ``shared_smiles`` — exact-set overlap between train and
  validation. This is the check the split generator claims to guarantee.
* ``max_cross_identity`` / ``max_cross_tanimoto`` — the *largest* pairwise
  similarity across a fold boundary. This is the check that actually matters
  for generalisation, and it is strictly harder: an exact-set split such as
  ``sequence`` blocks duplicate sequences but happily puts 99 %-identical
  paralogues in different folds.

Protein identity is computed exactly as ``tools/make_similarity_split.py``
does it: the number of identically aligned residues from a global alignment
divided by the length of the **shorter** sequence (``denominator="min"``, i.e.
containment). ``min`` gives the largest of the three denominators and is
therefore the conservative choice — if the guarantee holds under ``min`` it
holds under ``max`` and ``mean`` too.

⚠️ The alignment uses ``match=1, mismatch=0, gap_open=0, gap_extend=0``, which
makes the score equal to the length of the **longest common subsequence** and
not to textbook positional identity. One residue indel therefore costs nothing,
while an unrelated pair of 300-residue receptors scores about 0.36. The same
definition is used by ``splits/seqsim_t07_seed1``, so the 0.70 threshold is
stricter than “70 % identity” in the usual sense. Both denominators are
reported: ``min`` (containment) and ``max`` (symmetric), because a containment
score of 1.00 usually means *one sequence is embedded in the other*, not that
the same protein crossed a fold boundary.

Usage
-----
::

    python tools/split_stats.py

    # inspect a subset
    python tools/split_stats.py \\
        --splits sequence,seqsim_t70

Notes
-----
* Sequence identity reuses ``.cache/sequence_similarity_pairs.npz``.  The
  cache is keyed by a fingerprint of the unique-sequence set, so a stale cache
  is detected and refused rather than silently mis-indexed.
* Ligand similarity is recomputed from Morgan fingerprints (radius 2, 2048
  bits) — the same parameters as ``tools/make_ligand_split.py``.  With 671
  unique SMILES this takes about two seconds.
* ``--no-similarity`` skips both similarity metrics and runs in <1 s.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crossvoi.core.sequence_split import (  # noqa: E402
    _fingerprint,
    compute_identity,
    unique_sequences,
)
from crossvoi.core.schema import build_manifest, write_manifest  # noqa: E402

DEFAULT_DATASET = "data/Origin_data.csv"
DEFAULT_RUNS_ROOT = "runs_poolfix"
DEFAULT_OUT_DIR = "reports/split_statistics"
DEFAULT_REPORT = "reports/split_statistics.md"
DEFAULT_PAIRS_CACHE = ".cache/sequence_similarity_pairs.npz"
DEFAULT_SEEDS = "1,2,3,4,5"
DEFAULT_IDENTITY_THRESHOLD = 0.70
DEFAULT_LIGAND_THRESHOLD = 0.70
NEAR_DUP_THRESHOLDS = (0.90, 0.70)

# split name -> (run-name prefix, split_strategy recorded in metrics.json,
#                on-disk split directory or None, grouping column or None)
SPLIT_SPECS = {
    "random":     dict(prefix="random",     strategy="random",   split_dir=None, group=None),
    "sequence":   dict(prefix="sequence",   strategy="sequence", split_dir=None, group="Sequence"),
    "smiles":     dict(prefix="smiles",     strategy="smiles",   split_dir=None, group="SMILES"),
    "seqsim_t70": dict(prefix="seqsim_t70", strategy="idx",
                       split_dir="splits/seqsim_t07_seed1", group="Sequence"),
    "ligsim_t70": dict(prefix="ligsim_t70", strategy="idx",
                       split_dir="splits/ligsim_t07_seed1", group="SMILES"),
}
DEFAULT_SPLITS = ",".join(SPLIT_SPECS)


def log(msg: str) -> None:
    print(f"[splitstats] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Loading (read-only)
# ---------------------------------------------------------------------------
def _rel(path: Path) -> str:
    """Repo-relative path when possible, absolute otherwise."""
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    rename = {}
    for col in df.columns:
        low = col.strip().lower()
        if low in {"idx", "or", "sequence", "smiles", "responsive"}:
            rename[col] = {"idx": "idx", "or": "OR", "sequence": "Sequence",
                           "smiles": "SMILES", "responsive": "Responsive"}[low]
    df = df.rename(columns=rename)
    missing = [c for c in ("OR", "Sequence", "SMILES", "Responsive") if c not in df.columns]
    if missing:
        raise SystemExit(f"dataset {path} is missing columns: {missing}")
    if "idx" not in df.columns:
        df["idx"] = np.arange(len(df))
    df = df.copy()
    df["idx"] = df["idx"].astype(int)
    for col in ("OR", "Sequence", "SMILES"):
        df[col] = df[col].astype(str)
    df["Responsive"] = df["Responsive"].astype(int)
    if df["idx"].duplicated().any():
        raise SystemExit(f"dataset {path} has duplicated idx values")
    if not np.array_equal(df["idx"].to_numpy(), np.arange(len(df))):
        raise SystemExit(
            f"dataset {path}: idx is not 0..N-1; fold indices from train.py are row "
            "positions, so this dataset cannot be audited with this tool"
        )
    return df


def newest_run(runs_root: Path, prefix: str, seed: int) -> Path | None:
    cands = sorted(runs_root.glob(f"{prefix}_cv_seed{seed}_*"))
    return cands[-1] if cands else None


def load_folds(run_dir: Path, n_rows: int) -> list[tuple[np.ndarray, np.ndarray]]:
    payload = json.loads((run_dir / "folds.json").read_text())
    keys = sorted(payload, key=lambda k: int(k.split("_")[1]))
    folds = []
    for key in keys:
        tr = np.asarray(payload[key]["train"], dtype=np.int64)
        va = np.asarray(payload[key]["val"], dtype=np.int64)
        for name, arr in (("train", tr), ("val", va)):
            if arr.size and (arr.min() < 0 or arr.max() >= n_rows):
                raise SystemExit(f"{run_dir}/folds.json {key}.{name} has out-of-range indices")
            if np.unique(arr).size != arr.size:
                raise SystemExit(f"{run_dir}/folds.json {key}.{name} has duplicate indices")
        folds.append((tr, va))
    return folds


def load_idx_split_csvs(split_dir: Path, n_rows: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Read ``splits/<dir>/split0k.csv`` into (train_idx, val_idx) pairs."""
    files = sorted(split_dir.glob("split*.csv"))
    if not files:
        raise SystemExit(f"no split*.csv under {split_dir}")
    out = []
    for f in files:
        sdf = pd.read_csv(f)
        if not {"idx", "dataset"}.issubset(sdf.columns):
            raise SystemExit(f"{f} must contain 'idx' and 'dataset' columns")
        ids = sdf["idx"].astype(int).to_numpy()
        lab = sdf["dataset"].astype(str).str.strip().str.lower().to_numpy()
        tr = np.sort(ids[np.isin(lab, ["train", "training"])])
        va = np.sort(ids[np.isin(lab, ["test", "testing", "val", "valid", "validation"])])
        out.append((tr, va))
    return out


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def fold_of_groups(codes: np.ndarray, fold_of_row: np.ndarray) -> tuple[np.ndarray, int]:
    """Assign every distinct code to its validation fold.

    Returns ``(fold_of_group, n_ambiguous)``. ``n_ambiguous`` counts groups
    whose rows land in more than one validation fold — impossible for a split
    that groups on that column, expected for the others.
    """
    n_groups = int(codes.max()) + 1 if codes.size else 0
    fold_of_group = np.full(n_groups, -1, dtype=np.int64)
    ambiguous = np.zeros(n_groups, dtype=bool)
    order = np.lexsort((fold_of_row, codes))
    c_sorted = codes[order]
    f_sorted = fold_of_row[order]
    start = 0
    n = c_sorted.size
    while start < n:
        stop = start + 1
        while stop < n and c_sorted[stop] == c_sorted[start]:
            stop += 1
        g = int(c_sorted[start])
        folds = np.unique(f_sorted[start:stop])
        fold_of_group[g] = int(folds[0])
        if folds.size > 1:
            ambiguous[g] = True
        start = stop
    return fold_of_group, int(ambiguous.sum())


def cross_fold_neighbours(values: np.ndarray, ii: np.ndarray, jj: np.ndarray,
                          fold_of_group: np.ndarray, n_groups: int,
                          threshold: float) -> np.ndarray:
    """Boolean per group: does a >= ``threshold`` neighbour sit in another fold?

    Because every non-ambiguous group lives in exactly one fold, ``True`` means
    "whenever this group is in the validation fold, its training set already
    contains a homologue at or above the threshold".
    """
    fi, fj = fold_of_group[ii], fold_of_group[jj]
    cross = (fi >= 0) & (fj >= 0) & (fi != fj) & (values >= threshold)
    hit = np.zeros(n_groups, dtype=bool)
    if cross.any():
        hit[ii[cross]] = True
        hit[jj[cross]] = True
    return hit


def cross_fold_max(values: np.ndarray, ii: np.ndarray, jj: np.ndarray,
                   fold_of_group: np.ndarray, keep: np.ndarray,
                   fold: int, threshold: float) -> tuple[float, int]:
    """Largest similarity between ``fold`` and everything outside it.

    Pairs involving an ambiguous group are excluded (they cannot be attributed
    to a single fold), as are pairs where either group is unused.
    """
    fi, fj = fold_of_group[ii], fold_of_group[jj]
    usable = keep[ii] & keep[jj] & (fi >= 0) & (fj >= 0)
    crossing = usable & ((fi == fold) != (fj == fold))
    if not crossing.any():
        return float("nan"), 0
    vals = values[crossing]
    return float(vals.max()), int((vals >= threshold).sum())


def self_consistency_checks(n_rows: int, folds: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """Coverage / disjointness / one-val-per-row checks, independent of strategy."""
    problems: list[str] = []
    for k, (tr, va) in enumerate(folds, start=1):
        if np.intersect1d(tr, va).size:
            problems.append(f"fold{k}: train/val overlap "
                            f"({np.intersect1d(tr, va).size} rows)")
        if tr.size + va.size != n_rows:
            problems.append(f"fold{k}: train+val={tr.size + va.size} != {n_rows}")
    counts = np.zeros(n_rows, dtype=np.int64)
    for _, va in folds:
        counts[va] += 1
    if not np.all(counts == 1):
        bad = int((counts != 1).sum())
        problems.append(f"{bad} rows are in {int(counts.min())}..{int(counts.max())} "
                        "validation folds instead of exactly 1")
    return {"ok": not problems, "problems": problems}


def set_sharing(codes: np.ndarray, tr: np.ndarray, va: np.ndarray) -> int:
    a = np.unique(codes[tr])
    b = np.unique(codes[va])
    return int(np.intersect1d(a, b, assume_unique=True).size)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="A1: CV split statistics + cross-fold leakage audit (read-only).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--dataset", default=DEFAULT_DATASET, help="row-aligned dataset CSV")
    ap.add_argument("--runs_root", default=DEFAULT_RUNS_ROOT, help="directory holding CV runs")
    ap.add_argument("--splits", default=DEFAULT_SPLITS, help="comma separated split names")
    ap.add_argument("--seeds", default=DEFAULT_SEEDS, help="comma separated CV seeds")
    ap.add_argument("--out_dir", default=DEFAULT_OUT_DIR, help="directory for the CSV tables")
    ap.add_argument("--report", default=DEFAULT_REPORT, help="markdown report path")
    ap.add_argument("--pairs_cache", default=DEFAULT_PAIRS_CACHE,
                    help="sequence-identity cache written by make_similarity_split.py")
    ap.add_argument("--identity_threshold", type=float, default=DEFAULT_IDENTITY_THRESHOLD,
                    help="protein-side grouping threshold used by the seqsim split")
    ap.add_argument("--ligand_threshold", type=float, default=DEFAULT_LIGAND_THRESHOLD,
                    help="ligand-side Tanimoto threshold used by the ligsim split")
    ap.add_argument("--no-similarity", action="store_true",
                    help="skip identity/Tanimoto metrics (fast, set overlap only)")
    return ap
def run(args, command=None) -> int:

    dataset_path = ROOT / args.dataset
    runs_root = ROOT / args.runs_root
    out_dir = ROOT / args.out_dir
    report_path = ROOT / args.report

    df = load_dataset(dataset_path)
    n_rows = len(df)
    log(f"dataset {args.dataset}: {n_rows:,} rows, "
        f"{int(df['Responsive'].sum()):,} positives "
        f"({df['Responsive'].mean() * 100:.2f}%)")

    seqs = unique_sequences(df)
    seq_codes, _ = pd.factorize(df["Sequence"], sort=False)
    smi_codes, smi_uniques = pd.factorize(df["SMILES"], sort=False)
    or_codes, or_uniques = pd.factorize(df["OR"], sort=False)

    # Receptor base name (everything before the first '@'); the suffix carries
    # mutation / chimera annotations, so the base name is the closest thing to a
    # "receptor identity" the OR column offers.
    base_or_row = df["OR"].astype(str).str.split("@").str[0].to_numpy()
    base_or_seq = np.empty(len(seqs), dtype=object)
    base_or_seq[seq_codes] = base_or_row

    # ---- sequence identity (shared definition with make_similarity_split) ----
    identity = None
    identity_sym = None
    id_ii = id_jj = None
    if not args.no_similarity:
        cache = ROOT / args.pairs_cache
        if not cache.exists():
            raise SystemExit(f"sequence-identity cache not found: {cache}\n"
                             "run tools/make_similarity_split.py once, or pass "
                             "--no-similarity")
        payload = np.load(cache, allow_pickle=True)
        fp_now = _fingerprint(seqs)
        fp_cache = str(payload["fingerprint"])
        if fp_cache != fp_now:
            raise SystemExit(
                "sequence-identity cache fingerprint mismatch "
                f"(cache {fp_cache[:12]}… != dataset {fp_now[:12]}…).\n"
                "Refusing to guess: regenerate it with tools/make_similarity_split.py "
                "or pass --no-similarity."
            )
        id_ii = payload["ii"].astype(np.int64)
        id_jj = payload["jj"].astype(np.int64)
        identity = compute_identity(id_ii, id_jj, payload["scores"], seqs, "min")
        # Same scores, symmetric denominator.  Reported alongside so that a
        # containment score of exactly 1.00 (one sequence fully embedded in the
        # other) is not misread as "the same protein crossed the fold boundary".
        identity_sym = compute_identity(id_ii, id_jj, payload["scores"], seqs, "max")
        log(f"sequence identity: {identity.size:,} pairs "
            f"(denominator=min, threshold={args.identity_threshold:.2f})")

    # ---- ligand Tanimoto (same parameters as make_ligand_split) ----
    tanimoto = None
    if not args.no_similarity:
        try:
            from crossvoi.core.ligand_split import (
                morgan_fingerprints as _mf,
                tanimoto_matrix as _tm,
            )
        except Exception as exc:  # rdkit missing
            log(f"WARNING: cannot compute ligand Tanimoto ({exc}); ligand-side "
                "similarity will be reported as n/a")
        else:
            smiles_unique = smi_uniques.tolist()
            fps = _mf(smiles_unique)
            tanimoto = _tm(fps)
            log(f"ligand Tanimoto: {len(smiles_unique)} unique SMILES "
                f"(Morgan r=2, 2048 bits, threshold={args.ligand_threshold:.2f})")

    rows: list[dict] = []
    split_meta: dict[str, dict] = {}

    for name in [s.strip() for s in args.splits.split(",") if s.strip()]:
        if name not in SPLIT_SPECS:
            raise SystemExit(f"unknown split '{name}'; known: {sorted(SPLIT_SPECS)}")
        spec = SPLIT_SPECS[name]
        found = []
        for seed in [int(s) for s in args.seeds.split(",") if s.strip()]:
            run = newest_run(runs_root, spec["prefix"], seed)
            if run is None:
                log(f"WARNING: no run for {name} seed {seed} under {args.runs_root}")
                continue
            found.append((seed, run))
        if not found:
            log(f"WARNING: split '{name}' has no runs; skipped")
            continue

        meta = {
            "name": name,
            "strategy": spec["strategy"],
            "group": spec["group"],
            "split_dir": spec["split_dir"],
            "runs": [_rel(r) for _, r in found],
            "seeds": [s for s, _ in found],
            "checks": [],
            "csv_match": None,
            "global_max_identity": None,
            "global_max_identity_sym": None,
            "global_max_tanimoto": None,
            "same_base_share_90": None,
        }
        same_base: list[float] = []

        # reference fold layout for the similarity metrics (seed 1 / first run)
        for seed, run in found:
            folds = load_folds(run, n_rows)
            consistency = self_consistency_checks(n_rows, folds)
            if not consistency["ok"]:
                meta["checks"].append(
                    f"{run.name}: " + "; ".join(consistency["problems"]))
            n_folds = len(folds)

            # --- compare folds.json against the on-disk split CSVs (idx only) ---
            if spec["split_dir"] and seed == found[0][0]:
                csvs = load_idx_split_csvs(ROOT / spec["split_dir"], n_rows)
                if len(csvs) != n_folds:
                    meta["csv_match"] = f"fold count {n_folds} != {len(csvs)} csv files"
                else:
                    bad = []
                    for k, ((tr_j, va_j), (tr_c, va_c)) in enumerate(zip(folds, csvs), 1):
                        if not np.array_equal(np.sort(tr_j), np.sort(tr_c)):
                            bad.append(f"fold{k}.train")
                        if not np.array_equal(np.sort(va_j), np.sort(va_c)):
                            bad.append(f"fold{k}.val")
                    meta["csv_match"] = "identical" if not bad else "differs: " + ", ".join(bad)

            # rows -> validation fold index
            fold_of_row = np.full(n_rows, -1, dtype=np.int64)
            for k, (_, va) in enumerate(folds):
                fold_of_row[va] = k

            seq_fold, n_amb_seq = fold_of_groups(seq_codes, fold_of_row)
            smi_fold, n_amb_smi = fold_of_groups(smi_codes, fold_of_row)
            meta["n_ambiguous_seq"] = n_amb_seq
            meta["n_ambiguous_smiles"] = n_amb_smi

            keep_seq = seq_fold >= 0
            keep_smi = smi_fold >= 0
            if identity is not None:
                near = [cross_fold_neighbours(identity, id_ii, id_jj, seq_fold,
                                             len(seqs), thr)
                        for thr in NEAR_DUP_THRESHOLDS]
                near_rows = [h[seq_codes] for h in near]
                m90 = (identity >= NEAR_DUP_THRESHOLDS[0]) \
                    & (seq_fold[id_ii] >= 0) & (seq_fold[id_jj] >= 0) \
                    & (seq_fold[id_ii] != seq_fold[id_jj])
                if m90.any():
                    same_base.append(float(
                        (base_or_seq[id_ii[m90]] == base_or_seq[id_jj[m90]]).mean()))
            if tanimoto is not None:
                ti, tj = np.triu_indices(tanimoto.shape[0], k=1)
                tan_vals = tanimoto[ti, tj]

            for k, (tr, va) in enumerate(folds, start=1):
                pos_tr = int(df["Responsive"].to_numpy()[tr].sum())
                pos_va = int(df["Responsive"].to_numpy()[va].sum())
                rec = {
                    "split": name,
                    "seed": seed,
                    "run": run.name,
                    "fold": k,
                    "n_train": int(tr.size),
                    "n_val": int(va.size),
                    "n_total": int(tr.size + va.size),
                    "pos_train": pos_tr,
                    "pos_val": pos_va,
                    "pos_rate_train": pos_tr / max(1, tr.size),
                    "pos_rate_val": pos_va / max(1, va.size),
                    "n_or_train": int(np.unique(or_codes[tr]).size),
                    "n_or_val": int(np.unique(or_codes[va]).size),
                    "n_seq_train": int(np.unique(seq_codes[tr]).size),
                    "n_seq_val": int(np.unique(seq_codes[va]).size),
                    "n_smiles_train": int(np.unique(smi_codes[tr]).size),
                    "n_smiles_val": int(np.unique(smi_codes[va]).size),
                    "shared_or": set_sharing(or_codes, tr, va),
                    "shared_seq": set_sharing(seq_codes, tr, va),
                    "shared_smiles": set_sharing(smi_codes, tr, va),
                    "max_cross_identity": float("nan"),
                    "max_cross_identity_sym": float("nan"),
                    "n_cross_pairs_over_id_thr": -1,
                    "max_cross_tanimoto": float("nan"),
                    "n_cross_pairs_over_lig_thr": -1,
                    "val_rows_with_homolog_90": -1,
                    "val_rows_with_homolog_70": -1,
                }
                if identity is not None:
                    rec["val_rows_with_homolog_90"] = int(near_rows[0][va].sum())
                    rec["val_rows_with_homolog_70"] = int(near_rows[1][va].sum())
                    mx, cnt = cross_fold_max(identity, id_ii, id_jj, seq_fold,
                                             keep_seq, k - 1, args.identity_threshold)
                    rec["max_cross_identity"] = mx
                    rec["n_cross_pairs_over_id_thr"] = cnt
                    if not np.isnan(mx):
                        prev = meta["global_max_identity"]
                        meta["global_max_identity"] = mx if prev is None else max(prev, mx)
                    mx_sym, _ = cross_fold_max(identity_sym, id_ii, id_jj, seq_fold,
                                               keep_seq, k - 1, 2.0)
                    rec["max_cross_identity_sym"] = mx_sym
                    if not np.isnan(mx_sym):
                        prev = meta["global_max_identity_sym"]
                        meta["global_max_identity_sym"] = (
                            mx_sym if prev is None else max(prev, mx_sym))
                if tanimoto is not None:
                    mx, cnt = cross_fold_max(tan_vals, ti, tj, smi_fold,
                                             keep_smi, k - 1, args.ligand_threshold)
                    rec["max_cross_tanimoto"] = mx
                    rec["n_cross_pairs_over_lig_thr"] = cnt
                    if not np.isnan(mx):
                        prev = meta["global_max_tanimoto"]
                        meta["global_max_tanimoto"] = mx if prev is None else max(prev, mx)
                rows.append(rec)

            # OR51E2 location (needed by A1 write-up and by D3)
            or51 = np.where(df["OR"].to_numpy() == "OR51E2@")[0]
            meta.setdefault("or51e2_by_seed", {})[seed] = sorted(
                {int(fold_of_row[i]) + 1 for i in or51 if fold_of_row[i] >= 0})
            meta["or51e2_rows"] = int(or51.size)
            meta["n_folds"] = n_folds

        if same_base:
            meta["same_base_share_90"] = float(np.mean(same_base))

        split_meta[name] = meta

    if not rows:
        raise SystemExit("no runs were found — nothing to report")

    stats = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "per_fold_stats.csv"
    stats.to_csv(csv_path, index=False, float_format="%.6f")
    log(f"wrote {_rel(csv_path)} ({len(stats)} rows)")

    write_report(report_path, stats, split_meta, df, args)
    log(f"wrote {_rel(report_path)}")

    manifest = build_manifest(
        "split_stats",
        probe="split_stats",
        config={
            "splits": args.splits,
            "seeds": args.seeds,
            "identity_threshold": float(args.identity_threshold),
            "ligand_threshold": float(args.ligand_threshold),
            "no_similarity": bool(args.no_similarity),
        },
        inputs={
            "dataset": str(args.dataset),
            "runs_root": str(args.runs_root),
            "pairs_cache": str(args.pairs_cache),
        },
        extra={
            "n_rows": int(n_rows),
            "n_positive": int(df["Responsive"].sum()),
            "splits_found": list(split_meta),
            "files": ["per_fold_stats.csv", str(args.report)],
        },
        command=command,
    )
    write_manifest(out_dir, manifest)
    return 0


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def _fmt(value: float, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return f"{value:.{digits}f}"


def verdict(meta: dict, stats: pd.DataFrame, args) -> tuple[str, str]:
    """Return ``(label, reason)`` for the leakage row of one split."""
    sub = stats[stats["split"] == meta["name"]]
    strategy = meta["strategy"]
    name = meta["name"]

    if strategy == "random":
        return "N/A（设计如此）", "随机划分不按任何键分组，训练/验证必然共享序列与配体"

    # --- exact-set gate: this is what the split generator promises ---
    if strategy == "sequence" and int(sub["shared_seq"].max()) != 0:
        return "FAIL", f"跨折共享序列 {int(sub['shared_seq'].max())} 条"
    if strategy == "smiles" and int(sub["shared_smiles"].max()) != 0:
        return "FAIL", f"跨折共享 SMILES {int(sub['shared_smiles'].max())} 个"

    reasons: list[str] = []
    label = "PASS（仅集合层面）"
    if strategy == "sequence":
        reasons.append("序列集合无交集")
    if strategy == "smiles":
        reasons.append("SMILES 集合无交集")

    if meta["checks"]:
        return "WARN", "；".join(meta["checks"][:2])

    # --- similarity gate: only the similarity splits claim to pass it ---
    gid = meta.get("global_max_identity")
    gtan = meta.get("global_max_tanimoto")
    if "seqsim" in name:
        if gid is None:
            return "UNKNOWN", "未计算序列一致度"
        if gid >= args.identity_threshold:
            return "FAIL", f"最大跨折一致度 {gid:.4f} ≥ {args.identity_threshold:.2f}"
        reasons.append(f"max 跨折一致度 {gid:.4f} < {args.identity_threshold:.2f}")
    if "ligsim" in name:
        if gtan is None:
            return "UNKNOWN", "未计算配体 Tanimoto"
        if gtan >= args.ligand_threshold:
            return "FAIL", f"最大跨折 Tanimoto {gtan:.4f} ≥ {args.ligand_threshold:.2f}"
        reasons.append(f"max 跨折 Tanimoto {gtan:.4f} < {args.ligand_threshold:.2f}")

    if not meta["split_dir"] and gid is not None:
        reasons.append(
            f"但序列层面仍有 max 跨折 containment 一致度 {gid:.2f}"
            f"（{int(sub['n_cross_pairs_over_id_thr'].max()):,} 对 ≥ 阈值/折）"
        )
    if not reasons:
        reasons.append("仅集合层面检查")
    return label, "；".join(reasons)


def write_report(path: Path, stats: pd.DataFrame, split_meta: dict,
                 df: pd.DataFrame, args) -> None:
    n_rows = len(df)
    pos = int(df["Responsive"].sum())
    base_counts = pd.Series(
        df.drop_duplicates("Sequence")["OR"].astype(str)
        .str.split("@").str[0]).value_counts()
    lines: list[str] = []

    lines += [
        "# 划分统计与跨折泄漏审计（A1）",
        "",
        "> 由 `tools/split_stats.py` 生成。**只读**：仅读取 "
        f"`{args.dataset}`、`{args.runs_root}/*/folds.json`、`splits/*/split0k.csv` "
        f"与 `{args.pairs_cache}`，不修改任何原始数据。",
        ">",
        "> 复现：`python tools/split_stats.py`",
        ">",
        f"> 阈值口径：序列一致度阈值 {args.identity_threshold:.2f}（分母 = 较短序列长度），"
        f"配体 Tanimoto 阈值 {args.ligand_threshold:.2f}。",
        ">",
        "> 数据集本身的构成（行数来源、`OR` 名歧义、特征维度、OR51E2 排除对照）"
        "见 [`data_construction.md`](data_construction.md)；本文件只负责**划分层面**。",
        "",
        "---",
        "",
        "## 0. 数据集总体",
        "",
        "| 项 | 值 |",
        "|---|---:|",
        f"| 行数 | {n_rows:,} |",
        f"| 阳性行 | {pos:,} |",
        f"| 阳性率 | {pos / n_rows * 100:.2f}% |",
        f"| 唯一 OR 名 | {df['OR'].nunique():,} |",
        f"| 唯一序列 | {df['Sequence'].nunique():,} |",
        f"| 唯一 SMILES | {df['SMILES'].nunique():,} |",
        f"| 唯一受体基名（`@` 前）| {base_counts.size:,} |",
        "",
        f"> `OR` 列不是蛋白主键：{df['OR'].nunique():,} 个 `OR` 名对应 "
        f"{df['Sequence'].nunique():,} 条不同序列；去掉 `@` 及其后的突变/嵌合标注后，"
        f"{base_counts.size:,} 个基名上共承载 {df['Sequence'].nunique():,} 条序列。"
        f"最大的基名 `{base_counts.index[0]}` 单独就有 {int(base_counts.iloc[0])} 条，"
        f"`{base_counts.index[1]}` 有 {int(base_counts.iloc[1])} 条。",
        ">",
        "> 这正是 §1.5 中近同源泄漏的来源：同一受体的突变体是**不同字符串**，"
        "因此能被 `sequence` / `smiles` 这类精确集合划分分开，却仍然高度同源。",
        "",
        "各划分的行数/阳性数均应按此总量守恒（每折 train + val = 全量，"
        "且 5 折的 val 互斥且覆盖全量）。逐折是否成立见 §3。",
        "",
        "---",
        "",
        "## 1. 泄漏检查总表",
        "",
        "| 划分 | 分组键 | train∩val 共享序列（每折最大） | train∩val 共享 SMILES（每折最大） | max 跨折一致度 (min 分母) | "
        "max 跨折一致度 (max 分母) | ≥阈值的跨折序列对（每折） | max 跨折 Tanimoto | "
        "≥阈值的跨折配体对（每折） | 判定 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, meta in split_meta.items():
        sub = stats[stats["split"] == name]
        label, reason = verdict(meta, stats, args)
        group = meta["group"] or "—"
        shared_seq = int(sub["shared_seq"].max())
        shared_smi = int(sub["shared_smiles"].max())
        pairs_id = int(sub["n_cross_pairs_over_id_thr"].max())
        pairs_lig = int(sub["n_cross_pairs_over_lig_thr"].max())
        lines.append(
            f"| `{name}` | {group} | {shared_seq} | {shared_smi} | "
            f"{_fmt(meta.get('global_max_identity'))} | "
            f"{_fmt(meta.get('global_max_identity_sym'))} | "
            f"{'n/a' if pairs_id < 0 else f'{pairs_id:,}'} | "
            f"{_fmt(meta.get('global_max_tanimoto'))} | "
            f"{'n/a' if pairs_lig < 0 else f'{pairs_lig:,}'} | {label} |"
        )
    lines.append("")
    lines.append(
        "> **两个分母必须同时看。** `min` 分母是 *包含度*（containment）："
        "短序列若完全嵌入长序列则记 1.00，即使两条蛋白长度差一倍。"
        "`max` 分母是 *对称一致度*：长度不一致就会被扣分。"
        "两列同时接近 1.00，说明存在**字符串不同但几乎完全一致**的蛋白"
        "（点突变、单残基 indel 变体）跨折 —— 见 §1.5。"
        "判定门槛统一用 `min` 列（更保守）。"
    )
    lines.append("")
    lines.append(
        "> **分子是对齐匹配残基数，不是位置一致率。** 比对使用 "
        "`match=1, mismatch=0, gap_open=0, gap_extend=0`，等价于最长公共子序列"
        "长度（LCS）。“单残基 indel 不扣分”使该指标比教科书式 identity 更宽容；"
        "但两条无关的 300 残基受体在此指标下只有 ≈0.36，因此 0.70 阈值仍远严于"
        "“70% 同源”。`splits/seqsim_t07_seed1` 使用的就是这一定义。"
    )
    lines.append("")
    for name, meta in split_meta.items():
        label, reason = verdict(meta, stats, args)
        lines.append(f"- `{name}`：{label} — {reason}")
    lines += [
        "",
        "**两把尺子必须分开看**：",
        "",
        "- *train∩val 共享序列/SMILES* 是划分生成器声称保证的条件（精确字符串层面）："
        "统计的是「某一折的训练集里出现了多少个也出现在本折验证集的序列」，表内取跨折最大值。"
        "它与 §2 的「序列跨折（同一序列落在多个 val 折）」是**两个不同量**，"
        "后者只看 val 折之间是否重复，不看 train。",
        "- *max 跨折一致度 / Tanimoto* 是泛化真正关心的量。`sequence` 划分只挡住"
        "**完全相同**的序列，近同源（>90% 一致）仍会跨折；这正是 `seqsim_t70` 存在的理由，"
        "也是论文里必须区分「冷启动」与「相似性感知冷启动」的原因。",
        "",
        "---",
        "",
        "## 1.5 近同源训练邻居的覆盖率",
        "",
        "逐 (划分, seed, fold) 统计：验证集中**有多少行的序列在训练集里存在"
        "一致度 ≥90% / ≥70% 的邻居**。这是判断“冷启动是否真冷”的直接数字。",
        "",
        "| 划分 | 验证行含 ≥90% 同源邻居 | 含 ≥70% 同源邻居 | ≥0.90 跨折对中同基名占比 |",
        "|---|---:|---:|---:|",
    ]
    for name in split_meta:
        sub = stats[stats["split"] == name]
        cells = []
        for col in ("val_rows_with_homolog_90", "val_rows_with_homolog_70"):
            if int(sub[col].max()) < 0:
                cells.append("n/a")
            else:
                frac = (sub[col] / sub["n_val"].clip(lower=1)).mean() * 100
                cells.append(f"{frac:.1f}%")
        share = split_meta[name].get("same_base_share_90")
        cells.append("n/a" if share is None else f"{share * 100:.1f}%")
        lines.append(f"| `{name}` | {cells[0]} | {cells[1]} | {cells[2]} |")
    lines += [
        "",
        "- `random` 高是必然的：同一条序列本身就会同时出现在 train 与 val。"
        "注意一致度矩阵只覆盖**不同字符串之间**的序列对，完全相同的序列不在其中，"
        "所以 `random` / `sequence` / `smiles` 的真实泄漏还要再加上“跨折共享序列/SMILES”列。",
        "- `sequence` 的共享序列为 0，但仍有大量近同源邻居跨折——因为集团键只看"
        "**字符串相等**，点突变 / 单残基 indel 变体会生成不同字符串。",
        "- “≥0.90 跨折对中同基名占比”说明泄漏的*来源*：占比高 = 泄漏来自"
        "同一受体的突变体系列；占比低 = 泄漏来自不同名但高度相似的旁系同源。",
        "- `seqsim_t70` 两列都应为 0.0%（否则说明拆分文件与阈值不一致，属严重错误）。",
        "- 上述阈值是 LCS 口径（§1 第二段），比教科书式 identity 宽松；"
        "“≥0.90”已足以覆盖点突变体，“≥0.70”覆盖更远的同源受体。",
        "- `ligsim_t70` 按配体分组，因此蛋白侧数字保留原样，这是**设计如此**。",
        "",
        "---",
        "",
        "## 2. 每个划分的折规模（跨 seed 汇总）",
        "",
    ]

    for name, meta in split_meta.items():
        sub = stats[stats["split"] == name]
        lines += [
            f"### `{name}`　（runs: {len(meta['runs'])}，seeds {meta['seeds']}，"
            f"{meta.get('n_folds', '?')} 折）",
            "",
            "| 指标 | 训练集 | 验证集 |",
            "|---|---:|---:|",
            f"| 行数 | {sub['n_train'].mean():,.0f} | {sub['n_val'].mean():,.0f} ± "
            f"{sub['n_val'].std(ddof=0):,.0f} |",
            f"| 阳性 | {sub['pos_train'].mean():,.0f} | {sub['pos_val'].mean():,.0f} |",
            f"| 阳性率 | {sub['pos_rate_train'].mean() * 100:.2f}% | "
            f"{sub['pos_rate_val'].mean() * 100:.2f}% ± "
            f"{sub['pos_rate_val'].std(ddof=0) * 100:.2f}% |",
            f"| 唯一 OR | {sub['n_or_train'].mean():,.0f} | {sub['n_or_val'].mean():,.0f} |",
            f"| 唯一序列 | {sub['n_seq_train'].mean():,.0f} | {sub['n_seq_val'].mean():,.0f} |",
            f"| 唯一 SMILES | {sub['n_smiles_train'].mean():,.0f} | "
            f"{sub['n_smiles_val'].mean():,.0f} |",
            "",
        ]
        if meta.get("csv_match") is not None:
            lines.append(f"- `folds.json` vs `{meta['split_dir']}`：{meta['csv_match']}")
        if meta.get("n_ambiguous_seq"):
            lines.append(f"- 序列跨折（同一序列落在多个 val 折）：{meta['n_ambiguous_seq']} 条")
        if meta.get("n_ambiguous_smiles"):
            lines.append(f"- SMILES 跨折：{meta['n_ambiguous_smiles']} 个")
        if int(sub["val_rows_with_homolog_90"].max()) >= 0:
            f90 = (sub["val_rows_with_homolog_90"]
                   / sub["n_val"].clip(lower=1)).mean() * 100
            f70 = (sub["val_rows_with_homolog_70"]
                   / sub["n_val"].clip(lower=1)).mean() * 100
            lines.append(f"- 验证行含 ≥90% / ≥70% 同源训练邻居：{f90:.1f}% / {f70:.1f}%")
        by_seed = meta.get("or51e2_by_seed", {})
        seed1 = by_seed.get(1)
        spread = "" if len({tuple(v) for v in by_seed.values()}) <= 1 else \
            "；各 seed：" + ", ".join(f"s{s}→{v}" for s, v in sorted(by_seed.items()))
        lines.append(f"- OR51E2 行数：{meta.get('or51e2_rows', '?')}，"
                     f"所在 val 折（seed 1）：{seed1}{spread}")
        if meta["checks"]:
            lines.append("- ⚠️ 自洽性告警：" + "；".join(meta["checks"][:3]))
        else:
            lines.append("- 自洽性：train∩val=∅、train∪val=全量、每行恰好属于 1 个 val 折 ✅")
        lines.append("")

    lines += [
        "---",
        "",
        "## 3. 逐折明细（seed 1）",
        "",
    ]
    for name in split_meta:
        sub = stats[(stats["split"] == name) & (stats["seed"] == 1)]
        if sub.empty:
            continue
        lines += [
            f"### `{name}`",
            "",
            "| fold | n_train | n_val | pos_val | pos_rate_val | seq_train | seq_val | "
            "smiles_val | max 跨折一致度(min) | max 跨折一致度(max) | max 跨折 Tanimoto |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for _, r in sub.iterrows():
            lines.append(
                f"| {int(r['fold'])} | {int(r['n_train']):,} | {int(r['n_val']):,} | "
                f"{int(r['pos_val'])} | {r['pos_rate_val'] * 100:.2f}% | "
                f"{int(r['n_seq_train'])} | {int(r['n_seq_val'])} | "
                f"{int(r['n_smiles_val'])} | {_fmt(r['max_cross_identity'], 4)} | "
                f"{_fmt(r['max_cross_identity_sym'], 4)} | "
                f"{_fmt(r['max_cross_tanimoto'], 4)} |"
            )
        lines.append("")

    lines += [
        "---",
        "",
        "## 4. 与既有结论的一致性",
        "",
        "| 划分 | 自洽性 | 序列集合无交集 | SMILES 集合无交集 | folds.json = split CSV | "
        "OR51E2 单折 | 验证行含近同源训练邻居 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, meta in split_meta.items():
        sub = stats[stats["split"] == name]
        consistency = "✅" if not meta["checks"] else "⚠️"
        seq_ok = "✅" if int(sub["shared_seq"].max()) == 0 else "❌"
        smi_ok = "✅" if int(sub["shared_smiles"].max()) == 0 else "❌"
        csv_ok = meta.get("csv_match") or "n/a（无 CSV）"
        if csv_ok == "identical":
            csv_ok = "✅ identical"
        elif csv_ok.startswith("differs"):
            csv_ok = "❌ " + csv_ok
        folds = (meta.get("or51e2_by_seed") or {}).get(1) or []
        or51 = "✅ 单折" if len(folds) == 1 else f"分布 {folds}"
        if int(sub["val_rows_with_homolog_90"].max()) < 0:
            near = "n/a"
        else:
            near = (f"{(sub['val_rows_with_homolog_90'] / sub['n_val'].clip(lower=1)).mean() * 100:.1f}% "
                    "@≥0.90")
        lines.append(f"| `{name}` | {consistency} | {seq_ok} | {smi_ok} | {csv_ok} | "
                     f"{or51} | {near} |")
    lines += [
        "",
        "> `random` / `smiles` / `ligsim_t70` 的「序列集合无交集」为 ❌ 属于设计边界："
        "它们本来就只控制一个轴。这些行的泛化解读必须附带这一条件。"
        ">",
        "> 「OR51E2 单折」只对按受体分组、且需要在单一折上做逐受体分析的场景有意义"
        "（例如 `sequence` / `seqsim_t70`）；其他划分下它分布到多折是正常的。",
        "",
        "---",
        "",
        "## 5. 文件清单",
        "",
        f"- `{args.report}`　本报告",
        f"- `{args.out_dir}/per_fold_stats.csv`　逐 (split, seed, fold) 全量指标",
        "",
        "复现命令：",
        "",
        "```bash",
        "python tools/split_stats.py",
        "```",
        "",
        "> `--no-similarity` 可跳过一致度/Tanimoto 两列（秒级完成）；其余列不变。",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return run(args, command=" ".join(sys.argv))


if __name__ == "__main__":
    raise SystemExit(main())
