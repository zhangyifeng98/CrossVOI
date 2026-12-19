"""Summarize cross-validation runs and attach bootstrap confidence intervals.

WHY THIS EXISTS
    A cross-validation run writes per-sample out-of-fold predictions to
    ``runs/<run_name>/oof_preds.csv`` and a few aggregated numbers to
    ``metrics.json``. Those aggregated numbers are not enough to report a result:
    a single point estimate hides how much the metric could move if the test set
    had been drawn slightly differently. This script recomputes every metric from
    the pooled out-of-fold predictions, attaches a bootstrap confidence interval,
    and can aggregate several runs that differ only in random seed.

WHEN TO RUN IT
    - You want the test-set metrics of one finished cross-validation run.
    - You want to compare split strategies (random / sequence / smiles) across
      seeds, i.e. the "3 splits x 5 seeds" table.
    - You need mean +- std + CI numbers for a paper, a slide, or a report.

WHAT IT COMPUTES
    accuracy, precision, recall, f1
        Thresholded at the run's own decision threshold (``config.threshold`` in
        ``metrics.json``, default 0.5). Override with ``--threshold``.
    roc_auc, pr_auc
        Threshold-free, computed from the raw probabilities.

    Labels and probabilities come from ``oof_preds.csv`` (columns ``fold``,
    ``idx``, ``label``, ``prob``). Every sample appears exactly once because each
    fold predicts only its validation rows, so the pooled table is equivalent to
    predicting every sample once with a model that never saw it.

BOOTSTRAP
    --bootstrap_unit sample   (default)
        Resample the pooled out-of-fold samples with replacement. The interval
        reflects test-set sampling uncertainty for this particular model.
    --bootstrap_unit fold
        Resample the per-fold metric values with replacement (5 folds -> 5 draws)
        and report the interval of the mean. This reflects fold-to-fold
        variability and is usually wider / more conservative.
    Intervals are percentile intervals at ``--ci`` (default 95%).

    --resample_unit auto | sample | group      (only with --bootstrap_unit sample)
        *What* counts as one independent observation. With ``group`` the bootstrap
        draws whole clusters instead of individual pairs. This matters because the
        grouped splits never put the same protein (or molecule) on both sides of a
        train/test boundary: the model has effectively memorised that cluster, so
        all of its rows predict well or badly together. Treating them as
        independent makes the interval far too narrow.

        auto (default)  picks the key per split:
                            random   -> one cluster per pair (same as sample)
                            sequence -> the ``Sequence`` column
                            smiles   -> the ``SMILES`` column
        group           force cluster resampling with the split's default key
        sample          force per-row resampling (the old behaviour)

        Cluster resampling needs ``--dataset_path`` so the script can map each
        prediction ``idx`` to its protein / molecule; without it the run aborts
        with a clear message instead of silently falling back. Use
        ``--group_column`` to force one specific column for every run.

        Expect the sequence / smiles intervals to widen several-fold: there are
        only ~1200 proteins and ~670 molecules, not 42917 independent pairs. The
        ``random`` split is unaffected because its rows really are independent.

    --pool_seeds
        Additionally concatenate the out-of-fold predictions of all seeds that
        belong to the same split and bootstrap that pool. The resulting interval
        accounts for both sampling and seed-to-seed variation.

        Under ``--resample_unit group`` the pooled unit becomes **(cluster, seed)**:
        the same protein scored by five independently trained models is five
        correlated numbers and must move together in a replicate. For ``random``
        this degrades to (pair, seed).

    The report always states how many clusters were found and how the cluster
    sizes are distributed (section 4 of ``cv_report.md``). If fewer than 95% of
    the replicates yielded a finite metric (a resample with no positives, for
    instance), a footnote marks the affected table.

OUTPUTS
    <out_dir>/per_run_metrics.csv     long format, one row per run x metric
    <out_dir>/per_split_summary.csv   mean/std/min/max over seeds per split
    <out_dir>/per_split_pooled.csv    pooled-across-seeds bootstrap (with --pool_seeds)
    <out_dir>/cv_report.md            wide markdown tables for reporting
    <out_dir>/report_config.json      the exact settings that produced the report

EXAMPLES
    # a single run
    python3 tools/cv_report.py --run_dir runs/random_cv_seed1_20261016_203920

    # the full 3 splits x 5 seeds table, cluster-aware intervals
    python3 tools/cv_report.py --runs_root runs --pool_seeds \
        --dataset_path data/Origin_data.csv --out_dir reports/cv

    # only the similarity-split runs, fewer resamples for a quick look
    python3 tools/cv_report.py --pattern 'runs/sequence_cv_seed*' --n_bootstrap 500 \
        --dataset_path data/Origin_data.csv

    # resample folds instead of samples, and freeze the threshold
    python3 tools/cv_report.py --runs_root runs --bootstrap_unit fold --threshold 0.57

    # force one cluster key for every run (e.g. always by molecule)
    python3 tools/cv_report.py --runs_root runs --group_column SMILES \
        --dataset_path data/Origin_data.csv

NOTES
    - Pointing at ``runs/`` is safe: a directory is skipped, with a ``[skip]``
      message, when it has no prediction files, when its ``metrics.json`` says
      ``cross_validation: false`` (a single train/test run whose
      ``fold_1_preds.csv`` only covers the test split), or when its table does
      not cover every dataset sample. The last two can be forced back in with
      ``--allow_non_cv`` / ``--allow_partial``.
    - split/seed labels are read from ``metrics.json`` first and only then
      extracted from the directory name with ``--split_regex``.
    - Point estimates are cross-checked against ``metrics.json``; a mismatch
      usually means the threshold or the OOF file changed.
    - The bootstrap is seeded (``--seed``) so repeated calls give identical CIs.
"""

import argparse
import glob
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from crossvoi.core.schema import build_manifest, write_manifest


METRIC_NAMES = ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")
THRESHOLDED_METRICS = ("accuracy", "precision", "recall", "f1")
ALIASES = {
    "acc": "accuracy",
    "auc": "roc_auc",
    "auroc": "roc_auc",
    "ap": "pr_auc",
    "auprc": "pr_auc",
}

DEFAULT_SPLIT_REGEX = r"(?P<split>[A-Za-z]+)_cv_seed(?P<seed>\d+)"


def log(message: str):
    print(message, flush=True)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _read_metrics_json(run_dir: Path) -> dict:
    path = run_dir / "metrics.json"
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def _read_oof(run_dir: Path):
    """Return (DataFrame, source_description) or (None, None) if nothing found."""
    oof_path = run_dir / "oof_preds.csv"
    if oof_path.exists():
        return pd.read_csv(oof_path), "oof_preds.csv"

    parts = sorted(run_dir.glob("fold_*_preds.csv"))
    if not parts:
        return None, None
    frames = []
    for path in parts:
        frame = pd.read_csv(path)
        if "fold" not in {c.lower() for c in frame.columns}:
            match = re.search(r"fold_(\d+)_preds", path.name)
            frame["fold"] = int(match.group(1)) if match else 0
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), f"{len(parts)} fold_*_preds.csv"


def _normalize_oof(df: pd.DataFrame) -> pd.DataFrame:
    lower_map = {c.lower(): c for c in df.columns}
    missing = [c for c in ("idx", "label", "prob") if c not in lower_map]
    if missing:
        raise ValueError(f"OOF table is missing required column(s) {missing}: {df.columns.tolist()}")
    rename = {lower_map["idx"]: "idx", lower_map["label"]: "label", lower_map["prob"]: "prob"}
    if "fold" in lower_map:
        rename[lower_map["fold"]] = "fold"
    out = df.rename(columns=rename)
    if "fold" not in out.columns:
        out["fold"] = 1
    out = out[["fold", "idx", "label", "prob"]].dropna().copy()
    out["fold"] = out["fold"].astype(int)
    out["idx"] = out["idx"].astype(np.int64)
    out["label"] = out["label"].astype(int)
    out["prob"] = out["prob"].astype(np.float64)
    return out


def _resolve_group(run_dir: Path, meta: dict, regex, regex_given: bool):
    """Determine (split_name, seed) for a run directory."""
    split, seed = None, None
    if regex_given and regex is not None:
        match = regex.search(run_dir.name)
        if match:
            split = match.groupdict().get("split")
            seed = match.groupdict().get("seed")
        return (split or run_dir.name), (int(seed) if str(seed).isdigit() else None)

    config = meta.get("config", {}) if isinstance(meta, dict) else {}
    if config.get("split_strategy"):
        split = str(config["split_strategy"])
    if config.get("seed") is not None:
        try:
            seed = int(config["seed"])
        except (TypeError, ValueError):
            seed = None
    if split is None and regex is not None:
        match = regex.search(run_dir.name)
        if match:
            split = match.groupdict().get("split")
            raw_seed = match.groupdict().get("seed")
            if seed is None and str(raw_seed).isdigit():
                seed = int(raw_seed)
    return (split or run_dir.name), seed


def load_runs(run_dirs, split_regex, regex_given, threshold_override, quiet: bool = False,
              expected_idx=None, allow_non_cv: bool = False, allow_partial: bool = False):
    """Load and validate every run directory that contains out-of-fold predictions.

    A directory is rejected (with a ``[skip]`` message) in three situations:

    * it has no prediction files at all;
    * ``metrics.json`` records ``cross_validation: false``, i.e. it is a plain
      single train/test run whose ``fold_1_preds.csv`` only covers the test split
      -- including it would silently mix a subset with full OOF tables
      (opt back in with ``--allow_non_cv``);
    * ``expected_idx`` was derived from the dataset and some samples are absent,
      so the table is not a complete out-of-fold set (opt back in with
      ``--allow_partial``).
    """
    runs = []
    regex = re.compile(split_regex) if split_regex else None
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        raw, source = _read_oof(run_dir)
        if raw is None:
            if not quiet:
                log(f"[skip] {run_dir}: no oof_preds.csv or fold_*_preds.csv")
            continue

        df = _normalize_oof(raw)
        duplicated = int(df["idx"].duplicated().sum())
        if duplicated:
            if not quiet:
                log(f"[warn] {run_dir.name}: {duplicated} duplicated idx rows dropped (kept first)")
            df = df.drop_duplicates(subset="idx", keep="first")

        meta = _read_metrics_json(run_dir)
        config = meta.get("config", {}) if isinstance(meta, dict) else {}

        if not allow_non_cv and config.get("cross_validation") is False:
            if not quiet:
                log(f"[skip] {run_dir.name}: metrics.json records cross_validation=false, so "
                    f"'{source}' is a single-split test set, not a full out-of-fold table "
                    f"(use --allow_non_cv to include it anyway)")
            continue

        if expected_idx is not None and not allow_partial:
            n_missing = len(expected_idx.difference(df["idx"].tolist()))
            if n_missing:
                if not quiet:
                    log(f"[skip] {run_dir.name}: out-of-fold table covers "
                        f"{len(df)}/{len(expected_idx)} samples ({n_missing} missing); "
                        f"use --allow_partial to include it anyway")
                continue

        if threshold_override is not None:
            threshold = float(threshold_override)
        elif config.get("threshold") is not None:
            threshold = float(config["threshold"])
        else:
            threshold = 0.5
            if not quiet:
                log(f"[warn] {run_dir.name}: threshold not found, defaulting to 0.5")

        split, seed = _resolve_group(run_dir, meta, regex, regex_given)
        runs.append({
            "run_dir": run_dir,
            "run_name": run_dir.name,
            "split": split,
            "seed": seed,
            "threshold": threshold,
            "df": df,
            "source": source,
            "meta": meta,
            "n_folds": int(df["fold"].nunique()),
        })

    runs.sort(key=lambda r: (str(r["split"]), r["seed"] if r["seed"] is not None else -1, r["run_name"]))
    return runs


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
class WeightedScorer:
    """Recompute metrics for arbitrary non-negative sample weights.

    A bootstrap replicate is just a multiset of the original rows, and the ranking
    order of the rows depends only on their scores, not on how many times each row
    was drawn. So the descending-score order is computed once here; every replicate
    then only needs the weight vector, which turns a bootstrap iteration from an
    ``O(n log n)`` sort into a handful of ``O(n)`` passes. That is what makes
    2000 resamples over 43k rows take seconds instead of minutes.

    Ties in the scores are handled by grouping: for ROC AUC a positive tied with
    ``k`` negatives receives ``k / 2`` of them (trapezoidal rule), and average
    precision takes the precision at the end of each tie group, which matches
    ``sklearn.metrics.average_precision_score``.
    """

    def __init__(self, labels: np.ndarray, probs: np.ndarray, threshold: float):
        order = np.argsort(-probs, kind="quicksort")
        scores = probs[order]
        positive = labels[order] > 0

        self.order = order
        self.n = int(labels.size)
        # Last index of every run of equal scores.
        self.group_last = np.concatenate([np.flatnonzero(np.diff(scores) != 0), np.array([self.n - 1])])
        self.pos_weight = positive.astype(np.float64)
        # Because the scores are sorted in descending order, "prob >= threshold" is
        # a prefix of the array. Its length is all we need to read the confusion
        # matrix off the cumulative sums.
        self.prefix = int(np.count_nonzero(scores >= threshold))

        # Scratch buffers reused by every replicate. A bootstrap iteration touches
        # ~15 full-length temporaries; allocating them fresh is slower than the
        # arithmetic itself because arrays above the mmap threshold are mapped and
        # unmapped on every call.
        g = self.group_last.size
        self._sorted_w = np.empty(self.n, dtype=np.float64)
        self._tp_cum = np.empty(self.n, dtype=np.float64)
        self._cum = np.empty(self.n, dtype=np.float64)
        self._tp_g = np.empty(g, dtype=np.float64)
        self._cum_g = np.empty(g, dtype=np.float64)
        self._fp_g = np.empty(g, dtype=np.float64)
        self._pos_g = np.empty(g, dtype=np.float64)
        self._neg_g = np.empty(g, dtype=np.float64)
        self._precision = np.empty(g, dtype=np.float64)
        self._recall = np.empty(g, dtype=np.float64)
        self._tmp = np.empty(g, dtype=np.float64)

    def metrics(self, weights: np.ndarray, wanted) -> dict:
        """Metrics for the given per-sample weights (unit weights = point estimate)."""
        w = weights if weights.dtype == np.float64 else np.asarray(weights, dtype=np.float64)
        np.take(w, self.order, out=self._sorted_w)
        np.multiply(self._sorted_w, self.pos_weight, out=self._tp_cum)
        # In-place cumulative sum is safe: it reads and writes left to right.
        np.cumsum(self._tp_cum, out=self._tp_cum)
        np.cumsum(self._sorted_w, out=self._cum)
        total = float(self._cum[-1])
        out = {}
        if total <= 0:
            return {m: float("nan") for m in wanted}

        if "roc_auc" in wanted or "pr_auc" in wanted:
            tp_g, cum_g, fp_g = self._tp_g, self._cum_g, self._fp_g
            np.take(self._tp_cum, self.group_last, out=tp_g)
            np.take(self._cum, self.group_last, out=cum_g)
            np.subtract(cum_g, tp_g, out=fp_g)
            weighted_pos = float(tp_g[-1])
            weighted_neg = float(fp_g[-1])
            if weighted_pos > 0 and weighted_neg > 0:
                g = self.group_last.size
                pos_g, neg_g = self._pos_g, self._neg_g
                # Per-group counts: pos_g[0] = tp_g[0], pos_g[k] = tp_g[k]-tp_g[k-1].
                pos_g[0] = tp_g[0]
                np.subtract(tp_g[1:], tp_g[:-1], out=pos_g[1:])
                neg_g[0] = fp_g[0]
                np.subtract(fp_g[1:], fp_g[:-1], out=neg_g[1:])

                tmp = self._tmp
                # ROC AUC: a positive in this group beats every negative that has
                # not been counted yet (groups run from high score to low), plus
                # half of the negatives it ties with.
                np.multiply(neg_g, 0.5, out=tmp)
                np.subtract(weighted_neg, fp_g, out=cum_g)
                np.add(cum_g, tmp, out=cum_g)
                np.multiply(pos_g, cum_g, out=cum_g)
                auc = float(cum_g.sum()) / (weighted_pos * weighted_neg)

                precision, recall = self._precision, self._recall
                np.add(tp_g, fp_g, out=tmp)
                np.maximum(tmp, 1e-12, out=tmp)
                np.divide(tp_g, tmp, out=precision)
                np.divide(tp_g, weighted_pos, out=recall)
                # Average precision as a right Riemann sum over the PR curve:
                # sum_k (recall_k - recall_{k-1}) * precision_k.
                np.multiply(recall, precision, out=tmp)
                upper = float(tmp.sum())
                np.multiply(recall[:g - 1], precision[1:], out=tmp[:g - 1])
                lower = float(tmp[:g - 1].sum())
                ap = upper - lower
            else:
                auc = ap = float("nan")
            if "roc_auc" in wanted:
                out["roc_auc"] = auc
            if "pr_auc" in wanted:
                out["pr_auc"] = ap

        if any(m in wanted for m in THRESHOLDED_METRICS):
            if self.prefix > 0:
                idx = self.prefix - 1
                tp = float(self._tp_cum[idx])
                fp = float(self._cum[idx]) - tp
            else:
                tp = fp = 0.0
            total_pos = float(self._tp_cum[-1])
            fn = total_pos - tp
            tn = (total - total_pos) - fp
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            values = {
                "accuracy": (tp + tn) / total,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
            for metric in THRESHOLDED_METRICS:
                if metric in wanted:
                    out[metric] = float(values[metric])

        return out


def compute_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float, wanted) -> dict:
    """Convenience wrapper: unweighted metrics (the point estimate)."""
    scorer = WeightedScorer(labels, probs, threshold)
    return scorer.metrics(np.ones(labels.size, dtype=np.float64), wanted)


# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #
def _percentile_interval(values: np.ndarray, ci: float):
    clean = values[np.isfinite(values)]
    if clean.size == 0:
        return float("nan"), float("nan"), 0
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.percentile(clean, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return float(lo), float(hi), int(clean.size)


def bootstrap_samples(scorer: WeightedScorer, wanted, n_boot, ci, rng):
    """Percentile CI for metrics recomputed on resampled samples."""
    n = scorer.n
    values = {m: np.full(n_boot, np.nan, dtype=np.float64) for m in wanted}
    for b in range(n_boot):
        # Multiplicity of every original row in this replicate. Resampling the
        # rows and summing their weights are equivalent, and the latter keeps the
        # descending-score order computed once in the scorer.
        pick = rng.integers(0, n, n)
        weights = np.bincount(pick, minlength=n).astype(np.float64)
        computed = scorer.metrics(weights, wanted)
        for m in wanted:
            values[m][b] = computed[m]
    intervals = {}
    for m in wanted:
        lo, hi, valid = _percentile_interval(values[m], ci)
        intervals[m] = (lo, hi, valid)
    return intervals


def bootstrap_groups(scorer: WeightedScorer, group_codes: np.ndarray, wanted, n_boot, ci, rng):
    """Percentile CI from a *cluster* bootstrap.

    Resampling rows directly assumes every row is an independent observation.
    That is false for the grouped splits: a ``sequence`` cross-validation never
    puts the same protein on both sides of the split, so all rows sharing a
    ``Sequence`` are perfectly correlated with respect to the model's ability to
    generalise. Resampling rows therefore understates the variance. Here whole
    clusters (proteins / molecules) are drawn with replacement instead; every
    row inherits the multiplicity of its cluster.

    The cost stays O(n) per replicate because the scores were sorted once: a
    cluster draw only changes each row's weight.
    """
    n = scorer.n
    if group_codes is None or group_codes.size != n:
        raise ValueError("group_codes must be aligned with the scorer's rows")
    lookup, inverse = np.unique(group_codes, return_inverse=True)
    n_groups = int(lookup.size)
    values = {m: np.full(n_boot, np.nan, dtype=np.float64) for m in wanted}
    for b in range(n_boot):
        pick = rng.integers(0, n_groups, n_groups)
        multiplicity = np.bincount(pick, minlength=n_groups).astype(np.float64)
        weights = multiplicity[inverse]
        computed = scorer.metrics(weights, wanted)
        for m in wanted:
            values[m][b] = computed[m]
    intervals = {}
    for m in wanted:
        lo, hi, valid = _percentile_interval(values[m], ci)
        intervals[m] = (lo, hi, valid)
    return intervals


def bootstrap_folds(fold_metrics: dict, wanted, n_boot, ci, rng):
    """Percentile CI of the fold mean, resampling folds with replacement."""
    n_folds = len(fold_metrics)
    intervals = {}
    for m in wanted:
        per_fold = np.asarray(fold_metrics[m], dtype=np.float64) if m in fold_metrics else None
        if per_fold is None or per_fold.size == 0:
            intervals[m] = (float("nan"), float("nan"), 0)
            continue
        picks = rng.integers(0, per_fold.size, size=(n_boot, per_fold.size))
        means = per_fold[picks].mean(axis=1)
        lo, hi, valid = _percentile_interval(means, ci)
        intervals[m] = (lo, hi, valid)
    return intervals


def build_group_codes(idx_values, group_column, group_frame, group_codes):
    """Expand the per-``idx`` group table to a code array aligned with a run.

    ``idx_values`` is the run's row order. Every idx must resolve to a cluster;
    a missing idx would mean the dataset and the predictions disagree, which
    ``check_coverage`` already rejects, so here it raises.
    """
    if group_column is None or group_frame is None or group_codes is None:
        return None
    codes_series = group_codes[group_column]
    missing = pd.Index(idx_values).difference(codes_series.index)
    if len(missing):
        raise SystemExit(
            f"{len(missing)} prediction idx values are absent from the grouping table "
            f"-- pass the same --dataset_path used for training"
        )
    return codes_series.reindex(idx_values).to_numpy(dtype=np.int64)


def evaluate_run(run: dict, wanted, n_boot, ci, unit, rng, resample_unit="sample"):
    """Point estimates and CI for one run."""
    df = run["df"].sort_values("idx", kind="mergesort").reset_index(drop=True)
    labels = df["label"].to_numpy(dtype=np.int64)
    probs = df["prob"].to_numpy(dtype=np.float64)
    threshold = run["threshold"]

    point = compute_metrics(labels, probs, threshold, wanted)

    if unit == "fold" and run["n_folds"] > 1:
        per_fold = {}
        for fold_id, group in df.groupby("fold", sort=True):
            computed = compute_metrics(
                group["label"].to_numpy(dtype=np.int64),
                group["prob"].to_numpy(dtype=np.float64),
                threshold,
                wanted,
            )
            for m in wanted:
                per_fold.setdefault(m, []).append(computed[m])
        # Point estimate in fold mode is the mean over folds.
        point = {m: float(np.mean(per_fold[m])) for m in wanted}
        intervals = bootstrap_folds(per_fold, wanted, n_boot, ci, rng)
    else:
        scorer = WeightedScorer(labels, probs, threshold)
        group_codes = build_group_codes(df["idx"], run.get("group_column"), run.get("group_frame"), run.get("group_codes"))
        if resample_unit == "group" and group_codes is not None:
            intervals = bootstrap_groups(scorer, group_codes, wanted, n_boot, ci, rng)
        else:
            intervals = bootstrap_samples(scorer, wanted, n_boot, ci, rng)

    return {
        "point": point,
        "intervals": intervals,
        "n": int(labels.size),
        "positives": int(np.count_nonzero(labels > 0)),
        "fold_counts": df.groupby("fold").size().to_dict(),
        "labels": labels,
        "probs": probs,
    }


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _fmt(value: float, digits: int = 4) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.{digits}f}"


def _fmt_cell(point: float, lo: float, hi: float, digits: int = 4) -> str:
    if not np.isfinite(point):
        return "n/a"
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return f"{point:.{digits}f}"
    return f"{point:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def build_per_run_rows(runs, results, wanted):
    rows = []
    for run in runs:
        res = results[run["run_name"]]
        for metric in wanted:
            lo, hi, valid = res["intervals"][metric]
            rows.append({
                "split": run["split"],
                "seed": run["seed"],
                "run": run["run_name"],
                "metrics_source": run["source"],
                "threshold": run["threshold"],
                "n": res["n"],
                "positives": res["positives"],
                "n_folds": run["n_folds"],
                "metric": metric,
                "point": res["point"][metric],
                "ci_low": lo,
                "ci_high": hi,
                "ci_half_width": (hi - lo) / 2.0 if np.isfinite(lo) and np.isfinite(hi) else float("nan"),
                "n_resamples_valid": valid,
            })
    return pd.DataFrame(rows)


def build_split_summary(per_run: pd.DataFrame, wanted):
    rows = []
    for split, group in per_run.groupby("split", sort=True):
        seeds = sorted({s for s in group["seed"] if s is not None})
        for metric in wanted:
            sub = group[group["metric"] == metric]
            values = sub["point"].to_numpy(dtype=np.float64)
            finite = values[np.isfinite(values)]
            rows.append({
                "split": split,
                "metric": metric,
                "n_seeds": int(sub["seed"].nunique()),
                "seeds": ",".join(str(s) for s in seeds),
                "mean": float(finite.mean()) if finite.size else float("nan"),
                "std": float(finite.std(ddof=1)) if finite.size > 1 else float("nan"),
                "min": float(finite.min()) if finite.size else float("nan"),
                "max": float(finite.max()) if finite.size else float("nan"),
                "ci_low_mean": float(np.mean(sub["ci_low"].to_numpy(dtype=np.float64))),
                "ci_high_mean": float(np.mean(sub["ci_high"].to_numpy(dtype=np.float64))),
            })
    return pd.DataFrame(rows)


def build_pooled_summary(runs, wanted, n_boot, ci, rng, resample_unit="sample"):
    """Concatenate OOF predictions per split across seeds and bootstrap the pool.

    With ``resample_unit == "group"`` the pool is resampled by **(cluster, seed)**:
    the same protein (or molecule) scored by five independently trained models is
    five correlated numbers, so they must move together in a replicate. For the
    ``random`` split a cluster is a single pair, so the unit degrades to
    (pair, seed) -- still finer than treating all 5 x 42917 rows as independent.
    """
    rows = []
    for split in sorted({r["split"] for r in runs}):
        group = [r for r in runs if r["split"] == split]
        if len(group) < 2:
            continue
        group.sort(key=lambda r: (r["seed"] is None, r["seed"] if r["seed"] is not None else 0, r["run_name"]))
        frames = [r["df"].sort_values("idx") for r in group]
        labels = np.concatenate([f["label"].to_numpy(dtype=np.int64) for f in frames])
        probs = np.concatenate([f["prob"].to_numpy(dtype=np.float64) for f in frames])
        threshold = float(np.mean([r["threshold"] for r in group]))
        scorer = WeightedScorer(labels, probs, threshold)
        point = scorer.metrics(np.ones(labels.size, dtype=np.float64), wanted)

        pooled_codes = None
        if resample_unit == "group":
            pieces = []
            for r, f in zip(group, frames):
                row_codes = build_group_codes(
                    f["idx"], r.get("group_column"), r.get("group_frame"), r.get("group_codes")
                )
                if row_codes is None:
                    # No cluster definition available: fall back to one cluster
                    # per row so the composite key still separates seeds.
                    row_codes = np.arange(f.shape[0], dtype=np.int64)
                pieces.append(row_codes)
            composite = np.concatenate(pieces)
            # Shift each seed's codes into its own band so identical cluster ids
            # from different seeds stay distinct -> the unit becomes (cluster, seed).
            lengths = [p.shape[0] for p in pieces]
            scale = int(max((p.max() + 1) if p.size else 1 for p in pieces))
            bands = np.arange(len(pieces), dtype=np.int64) * scale
            composite = composite + np.repeat(bands, lengths)
            pooled_codes = composite

        if pooled_codes is not None:
            intervals = bootstrap_groups(scorer, pooled_codes, wanted, n_boot, ci, rng)
        else:
            intervals = bootstrap_samples(scorer, wanted, n_boot, ci, rng)

        for metric in wanted:
            lo, hi, valid = intervals[metric]
            rows.append({
                "split": split,
                "metric": metric,
                "n_seeds": len(group),
                "threshold": threshold,
                "n": int(labels.size),
                "point": point[metric],
                "ci_low": lo,
                "ci_high": hi,
                "n_resamples_valid": valid,
            })
    return pd.DataFrame(rows)


def _markdown_per_run(per_run: pd.DataFrame, wanted) -> str:
    lines = [
        "| split | seed | n | positives | thr | " + " | ".join(wanted) + " |",
        "|" + "---|" * (5 + len(wanted)),
    ]
    for (split, seed), group in per_run.groupby(["split", "seed"], sort=True, dropna=False):
        by_metric = {row["metric"]: row for _, row in group.iterrows()}
        first = group.iloc[0]
        cells = []
        for metric in wanted:
            row = by_metric.get(metric)
            cells.append("n/a" if row is None else _fmt_cell(row["point"], row["ci_low"], row["ci_high"]))
        seed_text = "-" if pd.isna(seed) else str(int(seed))
        lines.append(
            f"| {split} | {seed_text} | {int(first['n'])} | {int(first['positives'])} | "
            f"{first['threshold']:.2f} | " + " | ".join(cells) + " |"
        )
    return "\n".join(lines)


def _markdown_split_summary(summary: pd.DataFrame, wanted) -> str:
    lines = [
        "| split | " + " | ".join(wanted) + " |",
        "|" + "---|" * (1 + len(wanted)),
    ]
    for split, group in summary.groupby("split", sort=True):
        cells = []
        for metric in wanted:
            row = group[group["metric"] == metric]
            if row.empty:
                cells.append("n/a")
                continue
            row = row.iloc[0]
            mean, std = row["mean"], row["std"]
            if np.isfinite(mean) and np.isfinite(std):
                cells.append(f"{mean:.4f} ± {std:.4f}")
            else:
                cells.append(_fmt(mean))
        lines.append(f"| {split} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _markdown_pooled(pooled: pd.DataFrame, wanted) -> str:
    lines = [
        "| split | seeds | " + " | ".join(wanted) + " |",
        "|" + "---|" * (2 + len(wanted)),
    ]
    for split, group in pooled.groupby("split", sort=True):
        cells = []
        for metric in wanted:
            row = group[group["metric"] == metric]
            if row.empty:
                cells.append("n/a")
                continue
            row = row.iloc[0]
            cells.append(_fmt_cell(row["point"], row["ci_low"], row["ci_high"]))
        lines.append(f"| {split} | {int(group.iloc[0]['n_seeds'])} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _markdown_group_diag(group_diag: dict) -> str:
    """One row per distinct cluster structure (runs of a split share one key)."""
    unique = {}
    for run_name in sorted(group_diag):
        info = group_diag[run_name]
        key = (info["unit"], info["n_groups"], info["size_min"], info["size_median"],
               round(info["size_mean"], 3), info["size_max"], info["n_singletons"])
        unique.setdefault(key, []).append(run_name)
    lines = [
        "| cluster key | runs | clusters | min | median | mean | max | singletons |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for (unit, n_groups, s_min, s_med, s_mean, s_max, n_single), names in unique.items():
        count = len(names) if len(names) > 1 else 1
        label = f"{count} run(s)" if count > 1 else names[0]
        lines.append(
            f"| {unit} | {label} | {n_groups} | {s_min} | {s_med:.0f} | {s_mean:.1f} | "
            f"{s_max} | {n_single} |"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def discover_run_dirs(root: str):
    if isinstance(root, str) and root.startswith("hf://"):
        from crossvoi.core import hf_checkpoint
        root_path = hf_checkpoint.resolve_runs_root(root)
    else:
        root_path = Path(root)
    if not root_path.exists():
        return []
    found = []
    for child in sorted(root_path.iterdir()):
        if not child.is_dir():
            continue
        if (child / "oof_preds.csv").exists() or any(child.glob("fold_*_preds.csv")):
            found.append(str(child))
    return found


def collect_run_dirs(args):
    dirs = []
    for pattern in (args.pattern or []):
        matched = sorted(glob.glob(pattern))
        if not matched:
            log(f"[warn] pattern matched nothing: {pattern}")
        dirs.extend(matched)
    if args.runs_root:
        discovered = discover_run_dirs(args.runs_root)
        if not discovered:
            log(f"[warn] no run directories with OOF predictions under {args.runs_root}")
        dirs.extend(discovered)
    for path in (args.run_dir or []):
        if path.startswith("hf://"):
            from crossvoi.core import hf_checkpoint
            dirs.append(str(hf_checkpoint.resolve_run_dir(path)))
        elif any(ch in path for ch in "*?["):
            matched = sorted(glob.glob(path))
            if not matched:
                log(f"[warn] path matched nothing: {path}")
            dirs.extend(matched)
        else:
            dirs.append(path)

    seen, unique = set(), []
    for path in dirs:
        key = os.path.abspath(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def parse_metrics_arg(raw: str):
    wanted = []
    for token in raw.split(","):
        name = token.strip().lower()
        if not name:
            continue
        name = ALIASES.get(name, name)
        if name not in METRIC_NAMES:
            raise SystemExit(f"Unknown metric '{name}'. Choose from: {', '.join(METRIC_NAMES)}")
        if name not in wanted:
            wanted.append(name)
    if not wanted:
        raise SystemExit("No metrics selected.")
    # Keep a stable, readable order.
    return [m for m in METRIC_NAMES if m in wanted]


def build_parser():
    parser = argparse.ArgumentParser(
        description="Recompute cross-validation metrics from OOF predictions and attach bootstrap confidence intervals.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python3 tools/cv_report.py --run_dir runs/random_cv_seed1_20261016_203920\n"
            "  python3 tools/cv_report.py --runs_root runs --pool_seeds \\\n"
            "      --dataset_path data/Origin_data.csv --out_dir reports/cv\n"
            "  python3 tools/cv_report.py --pattern 'runs/sequence_cv_seed*' --bootstrap_unit fold\n"
            "  python3 tools/cv_report.py --runs_root runs --resample_unit sample   # old behaviour\n"
        ),
    )
    parser.add_argument("--run_dir", nargs="+", default=None,
                        help="One or more run directories (glob allowed).")
    parser.add_argument("--pattern", nargs="+", default=None,
                        help="One or more glob patterns, e.g. 'runs/*_cv_seed*'.")
    parser.add_argument("--runs_root", type=str, default=None,
                        help="Directory whose immediate subdirectories are searched for OOF predictions.")
    parser.add_argument("--out_dir", type=str, default=None,
                        help="Where to write the report (default: reports/cv_<timestamp>).")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Override the decision threshold for every run (default: each run's own threshold).")
    parser.add_argument("--n_bootstrap", type=int, default=2000,
                        help="Number of bootstrap resamples (default: 2000).")
    parser.add_argument("--ci", type=float, default=0.95,
                        help="Confidence level for the percentile interval (default: 0.95).")
    parser.add_argument("--bootstrap_unit", type=str, default="sample", choices=["sample", "fold"],
                        help="'sample' resamples OOF samples, 'fold' resamples per-fold metrics (default: sample).")
    parser.add_argument("--resample_unit", type=str, default="auto", choices=["auto", "sample", "group"],
                        help="Inside --bootstrap_unit=sample: 'group' resamples whole clusters instead of "
                             "individual rows, 'sample' keeps per-row resampling, 'auto' picks per split "
                             "(random->row, sequence->Sequence, smiles->SMILES). Ignored by --bootstrap_unit=fold. "
                             "Grouped modes require --dataset_path. (default: auto)")
    parser.add_argument("--group_column", type=str, default=None,
                        help="Force one dataset column as the cluster key for every run "
                             "(overrides the per-split choice made by --resample_unit=auto).")
    parser.add_argument("--metrics", type=str, default=",".join(METRIC_NAMES),
                        help="Comma-separated metrics (default: all). Aliases: auc, ap, acc.")
    parser.add_argument("--pool_seeds", action="store_true",
                        help="Also bootstrap the OOF predictions pooled across seeds of the same split.")
    parser.add_argument("--split_regex", type=str, default=None,
                        help=f"Regex with named groups 'split' and 'seed' used to label runs (default: {DEFAULT_SPLIT_REGEX}).")
    parser.add_argument("--dataset_path", type=str, default=None,
                        help="Optional dataset CSV; if given, the OOF index coverage is checked against it.")
    parser.add_argument("--allow_non_cv", action="store_true",
                        help="Also accept runs whose metrics.json records cross_validation=false "
                             "(single-split test sets). Off by default: they do not cover the dataset.")
    parser.add_argument("--allow_partial", action="store_true",
                        help="Also accept OOF tables that do not cover every dataset sample. "
                             "Only meaningful together with --dataset_path.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for the bootstrap resampling (default: 42).")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-run progress messages.")
    return parser


def load_expected_idx(dataset_path: str):
    """Return the set of sample indices the dataset defines, or None if unknown."""
    if not dataset_path or not os.path.exists(dataset_path):
        return None
    frame = pd.read_csv(dataset_path)
    lower = {c.lower(): c for c in frame.columns}
    if "idx" in lower:
        return set(frame[lower["idx"]].astype(np.int64).tolist())
    return set(range(len(frame)))


# --------------------------------------------------------------------------- #
# Cluster (group) definition
# --------------------------------------------------------------------------- #
# Which dataset column defines the independent unit for each split strategy.
# "random" splits rows directly, so every pair is its own unit.
# The similarity splits are only used with a single seed (see runs_poolfix), but
# they still contain repeated sequences/molecules, so the same cluster keys apply.
GROUP_COLUMN_BY_SPLIT = {
    "random": None,
    "sequence": "Sequence",
    "smiles": "SMILES",
    "seqsim_t70": "Sequence",
    "ligsim_t70": "SMILES",
}


def load_group_keys(dataset_path: str, wanted_columns):
    """Return ``(frame, {column: codes})`` mapping each idx to a contiguous group id.

    The dataset is read once; ``codes`` are integers so a replicate's per-row
    weights can be obtained with ``np.repeat`` of the per-group multiplicities.
    """
    if not dataset_path or not os.path.exists(dataset_path):
        return None, {}
    frame = pd.read_csv(dataset_path)
    lower = {c.lower(): c for c in frame.columns}
    if "idx" not in lower:
        frame = frame.copy()
        frame["idx"] = np.arange(len(frame), dtype=np.int64)
        lower["idx"] = "idx"
    frame = frame.set_index(frame[lower["idx"]].astype(np.int64))
    codes = {}
    for column in wanted_columns:
        if column.lower() not in lower:
            continue
        actual = lower[column.lower()]
        values = frame[actual].astype(str)
        factorized, _ = pd.factorize(values, sort=True)
        codes[column] = pd.Series(factorized, index=frame.index, dtype=np.int64)
    return frame, codes


def resolve_group_column(split, resample_unit: str, group_column: str = None):
    """Decide which column defines the resampling unit for a run.

    Returns ``None`` when the split's rows are already independent (so the
    bootstrap must fall back to per-sample resampling).
    """
    if resample_unit == "sample":
        return None
    if group_column:
        return group_column
    key = str(split).lower()
    if key in GROUP_COLUMN_BY_SPLIT:
        return GROUP_COLUMN_BY_SPLIT[key]
    # Unknown split label: treat the rows as independent rather than guessing.
    return None


def group_stats(codes: np.ndarray):
    """Summarise the group structure of a run (count, sizes)."""
    if codes is None or codes.size == 0:
        return None
    sizes = np.bincount(codes)
    sizes = sizes[sizes > 0]
    return {
        "n_groups": int(sizes.size),
        "size_min": int(sizes.min()),
        "size_median": float(np.median(sizes)),
        "size_mean": float(sizes.mean()),
        "size_max": int(sizes.max()),
        "n_singletons": int(np.count_nonzero(sizes == 1)),
    }


def check_coverage(runs, dataset_path: str):
    if not dataset_path:
        return None
    if not os.path.exists(dataset_path):
        log(f"[warn] dataset not found, skipping coverage check: {dataset_path}")
        return None
    expected = load_expected_idx(dataset_path)
    report = {}
    for run in runs:
        observed = set(run["df"]["idx"].astype(np.int64).tolist())
        report[run["run_name"]] = {
            "n_expected": len(expected),
            "n_observed": len(observed),
            "n_missing": len(expected - observed),
            "n_extra": len(observed - expected),
        }
        info = report[run["run_name"]]
        if info["n_missing"] or info["n_extra"]:
            log(f"[warn] {run['run_name']}: missing={info['n_missing']} extra={info['n_extra']} "
                f"rows vs {dataset_path}")
    return report


def run(args, command=None) -> int:

    run_dirs = collect_run_dirs(args)
    if not run_dirs:
        raise SystemExit("No run directories given. Use --run_dir, --pattern or --runs_root.")

    wanted = parse_metrics_arg(args.metrics)
    regex_given = args.split_regex is not None
    split_regex = args.split_regex if regex_given else DEFAULT_SPLIT_REGEX

    runs = load_runs(run_dirs, split_regex, regex_given, args.threshold, quiet=args.quiet,
                     expected_idx=load_expected_idx(args.dataset_path),
                     allow_non_cv=args.allow_non_cv,
                     allow_partial=args.allow_partial)
    if not runs:
        raise SystemExit("None of the given directories contain out-of-fold predictions.")

    # ---- work out the cluster (group) definition for every run ------------- #
    group_frame, group_codes = None, {}
    group_diag = {}
    effective_resample = args.resample_unit
    if args.bootstrap_unit == "fold":
        effective_resample = "sample"          # fold mode resamples folds, not rows
    else:
        columns = set()
        for run in runs:
            column = resolve_group_column(run["split"], args.resample_unit, args.group_column)
            run["group_column"] = column
            run["group_frame"] = None
            run["group_codes"] = None
            if column:
                columns.add(column)
        if columns:
            if not args.dataset_path:
                raise SystemExit(
                    "Cluster resampling needs the dataset to know which rows share a protein / "
                    "molecule: pass --dataset_path (or use --resample_unit sample)."
                )
            if not os.path.exists(args.dataset_path):
                raise SystemExit(f"--dataset_path not found: {args.dataset_path}")
            group_frame, group_codes = load_group_keys(args.dataset_path, sorted(columns))
            missing_cols = sorted(columns - set(group_codes))
            if missing_cols:
                raise SystemExit(
                    f"--dataset_path has no column(s) {missing_cols}; "
                    f"pass --resample_unit sample or --group_column to override."
                )
            for run in runs:
                column = run["group_column"]
                if column:
                    run["group_frame"] = group_frame
                    run["group_codes"] = group_codes
                    codes = build_group_codes(
                        run["df"].sort_values("idx")["idx"], column, group_frame, group_codes
                    )
                    group_diag[run["run_name"]] = {
                        "unit": column, **group_stats(codes),
                    }
                else:
                    # Rows are already independent (random split): every pair is
                    # its own cluster, so record that explicitly in the report.
                    unique_rows = run["df"]["idx"].nunique()
                    group_diag[run["run_name"]] = {
                        "unit": "(pair)", "n_groups": int(unique_rows),
                        "size_min": 1, "size_median": 1.0, "size_mean": 1.0,
                        "size_max": 1, "n_singletons": int(unique_rows),
                    }
        if not any(run.get("group_column") for run in runs):
            effective_resample = "sample"
        elif args.resample_unit == "auto":
            effective_resample = "group"

    log(f"Found {len(runs)} run(s). Metrics: {', '.join(wanted)}")
    log(f"Bootstrap: {args.n_bootstrap} resamples, unit={args.bootstrap_unit}, "
        f"resample={effective_resample}, CI={args.ci:.0%}")

    rng = np.random.default_rng(args.seed)
    results = {}
    for run in runs:
        results[run["run_name"]] = evaluate_run(run, wanted, args.n_bootstrap, args.ci,
                                                args.bootstrap_unit, rng,
                                                resample_unit=effective_resample)
        if not args.quiet:
            res = results[run["run_name"]]
            log(f"  {run['run_name']}: n={res['n']} pos={res['positives']} "
                f"folds={run['n_folds']} thr={run['threshold']:.2f}")

    # Cross-check against metrics.json where available.
    for run in runs:
        pooled = run["meta"].get("pooled_oof_metrics") if isinstance(run["meta"], dict) else None
        if not pooled:
            continue
        for metric in wanted:
            if metric not in pooled:
                continue
            stored = float(pooled[metric])
            ours = results[run["run_name"]]["point"][metric]
            if np.isfinite(ours) and abs(stored - ours) > 1e-6:
                if args.bootstrap_unit == "sample":
                    log(f"[warn] {run['run_name']} {metric}: metrics.json={stored:.6f} "
                        f"recomputed={ours:.6f} (threshold mismatch?)")

    per_run = build_per_run_rows(runs, results, wanted)
    summary = build_split_summary(per_run, wanted)
    pooled = None
    if args.pool_seeds:
        multi_seed = [r for r in runs if sum(1 for o in runs if o["split"] == r["split"]) > 1]
        if multi_seed:
            pooled = build_pooled_summary(runs, wanted, args.n_bootstrap, args.ci, rng,
                                          resample_unit=effective_resample)
        else:
            log("[warn] --pool_seeds needs at least two seeds per split; skipped.")

    coverage = check_coverage(runs, args.dataset_path)

    out_dir = Path(args.out_dir) if args.out_dir else Path("reports") / f"cv_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(out_dir / "per_run_metrics.csv", index=False)
    summary.to_csv(out_dir / "per_split_summary.csv", index=False)
    if pooled is not None:
        pooled.to_csv(out_dir / "per_split_pooled.csv", index=False)

    header = [
        "# Cross-validation report",
        "",
        f"- Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"- Runs: {len(runs)}",
        f"- Splits: {', '.join(sorted({r['split'] for r in runs}))}",
        f"- Bootstrap: {args.n_bootstrap} resamples, unit = {args.bootstrap_unit}, "
        f"CI = {args.ci:.0%}, seed = {args.seed}",
        f"- Resampling unit: {effective_resample}"
        + (" (whole clusters, see section 4)" if effective_resample == "group" else
           " (individual samples)"),
        "- Point estimates come from pooled out-of-fold predictions; "
        "bracketed values are percentile bootstrap intervals.",
        "",
        "## 1. Per-run metrics",
        "",
        _markdown_per_run(per_run, wanted),
        "",
        "## 2. Per-split summary (mean ± std over seeds)",
        "",
        _markdown_split_summary(summary, wanted),
    ]
    if pooled is not None:
        header += [
            "",
            "## 3. Bootstrap over seeds (OOF predictions pooled across seeds)",
            "",
            _markdown_pooled(pooled, wanted),
        ]

    # Footnote: some percentile intervals may be based on fewer replicates when a
    # resample happens to contain no positive (or no negative) samples.
    footnote_needed = False
    for frame in [per_run] + ([pooled] if pooled is not None else []):
        invalid = frame["n_resamples_valid"] < 0.95 * args.n_bootstrap
        if bool(invalid.any()):
            footnote_needed = True
    if footnote_needed:
        header += [
            "",
            f"† Some intervals used fewer than {int(0.95 * args.n_bootstrap)} of the "
            f"{args.n_bootstrap} replicates; the remaining resamples contained no "
            "positive or no negative sample and that metric was undefined for them. "
            "See `n_resamples_valid` in the CSVs.",
        ]

    if group_diag:
        header += [
            "",
            "## 4. Resampling unit (cluster structure)",
            "",
            "Rows that share a protein (`Sequence`) or a molecule (`SMILES`) are not "
            "independent under the corresponding splits, so the confidence intervals "
            "above resample whole clusters rather than individual pairs.",
            "",
            _markdown_group_diag(group_diag),
        ]
    header.append("")
    with open(out_dir / "cv_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(header))

    with open(out_dir / "report_config.json", "w", encoding="utf-8") as f:
        json.dump({
            "generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "run_dirs": [str(r["run_dir"]) for r in runs],
            "metrics": wanted,
            "n_bootstrap": args.n_bootstrap,
            "bootstrap_unit": args.bootstrap_unit,
            "resample_unit": args.resample_unit,
            "resample_unit_effective": effective_resample,
            "group_columns": sorted({r["group_column"] for r in runs if r.get("group_column")}),
            "group_column_override": args.group_column,
            "ci": args.ci,
            "seed": args.seed,
            "threshold_override": args.threshold,
            "pool_seeds": bool(args.pool_seeds),
            "per_run": {
                r["run_name"]: {
                    "split": r["split"], "seed": r["seed"], "threshold": r["threshold"],
                    "n": results[r["run_name"]]["n"],
                    "positives": results[r["run_name"]]["positives"],
                    "folds": results[r["run_name"]]["fold_counts"],
                    "oof_source": r["source"],
                    "group_column": r.get("group_column"),
                    "group_stats": group_diag.get(r["run_name"]),
                } for r in runs
            },
            "coverage": coverage,
        }, f, indent=2)

    manifest = build_manifest(
        "cv_report",
        probe="cv_report",
        config={
            "metrics": list(wanted),
            "n_bootstrap": int(args.n_bootstrap),
            "ci": float(args.ci),
            "bootstrap_unit": args.bootstrap_unit,
            "resample_unit": args.resample_unit,
            "resample_unit_effective": effective_resample,
            "group_column": args.group_column,
            "threshold": args.threshold,
            "pool_seeds": bool(args.pool_seeds),
            "split_regex": split_regex,
            "seed": int(args.seed),
            "allow_non_cv": bool(args.allow_non_cv),
            "allow_partial": bool(args.allow_partial),
        },
        inputs={
            "runs_root": args.runs_root,
            "run_dir": list(args.run_dir or []),
            "pattern": list(args.pattern or []),
            "dataset_path": args.dataset_path,
        },
        extra={
            "n_runs": len(runs),
            "splits": sorted({r["split"] for r in runs}),
            "files": [
                "per_run_metrics.csv",
                "per_split_summary.csv",
                "cv_report.md",
                "report_config.json",
            ] + (["per_split_pooled.csv"] if pooled is not None else []),
        },
        command=command,
    )
    write_manifest(out_dir, manifest)

    # Console summary in long format so it stays readable for many runs.
    log("")
    log("Per-run metrics (point [ci_low, ci_high]):")
    log(f"{'split':<10}{'seed':<6}{'metric':<11}{'point':>9}{'ci_low':>10}{'ci_high':>10}{'n_valid':>9}")
    for row in per_run.itertuples(index=False):
        seed_text = "-" if pd.isna(row.seed) else str(int(row.seed))
        log(f"{row.split:<10}{seed_text:<6}{row.metric:<11}{row.point:>9.4f}"
            f"{row.ci_low:>10.4f}{row.ci_high:>10.4f}{row.n_resamples_valid:>9}")

    log("")
    log("Per-split summary (mean ± std over seeds):")
    for metric in wanted:
        log(f"  {metric}")
        for split, group in summary.groupby("split", sort=True):
            row = group[group["metric"] == metric]
            if row.empty:
                continue
            row = row.iloc[0]
            std = row["std"]
            std_text = f"{std:.4f}" if np.isfinite(std) else "n/a"
            log(f"    {split:<10} {row['mean']:.4f} ± {std_text}  "
                f"(n_seeds={int(row['n_seeds'])}, min={row['min']:.4f}, max={row['max']:.4f})")

    if pooled is not None:
        log("")
        log("Pooled across seeds (point [ci_low, ci_high]):")
        log(f"{'split':<10}{'metric':<11}{'point':>9}{'ci_low':>10}{'ci_high':>10}")
        for row in pooled.itertuples(index=False):
            log(f"{row.split:<10}{row.metric:<11}{row.point:>9.4f}"
                f"{row.ci_low:>10.4f}{row.ci_high:>10.4f}")

    log("")
    log(f"Report written to {out_dir}/  (cv_report.md, per_run_metrics.csv, per_split_summary.csv"
        + (", per_split_pooled.csv" if pooled is not None else "") + ", report_config.json)")


    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return run(args, command=" ".join(sys.argv))


if __name__ == "__main__":
    raise SystemExit(main())
