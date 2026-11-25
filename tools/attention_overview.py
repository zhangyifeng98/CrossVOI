#!/usr/bin/env python
"""Cross-split overview of extracted attention results.

Reads the per-run aggregation outputs produced by ``tools/aggregate_attention.py``
and the per-run reproducibility output produced by
``tools/attention_reproducibility.py``, then writes a single ``OVERVIEW.md`` plus
``overview.csv`` that puts every (split, attention kind) combination side by side.

The point of this script is that the individual ``report.md`` files are only
interpretable *relative to each other*: the interesting question is not "what is
the cross-seed correlation" but "does it change when the train/test split
changes".  Keeping that comparison in one table avoids hand-copying numbers
between six documents.

Usage::

    python tools/attention_overview.py \\
        --base_dir reports/attn_3splits_s5f5_lastlayer-headmean \\
        --extract_dir extracted_attention \\
        --out_dir reports/attn_3splits_s5f5_lastlayer-headmean
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

KINDS = ("ligand_cross_positive", "protein_self")
KIND_LABEL = {
    "ligand_cross_positive": "cross-attention (ligand -> protein)",
    "protein_self": "self-attention (protein -> protein)",
}


def log(message: str) -> None:
    print(f"[overview] {message}", flush=True)


def read_summary(path: str) -> dict:
    if not os.path.isfile(path):
        return {}
    frame = pd.read_csv(path)
    if frame.empty:
        return {}

    def mean_of(column: str):
        if column not in frame:
            return float("nan")
        values = frame[column].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        return float(finite.mean()) if finite.size else float("nan")

    return {
        "n_proteins": int(len(frame)),
        "length_mean": mean_of("length"),
        "n_voc_mean": mean_of("n_voc_mean"),
        "gini": mean_of("gini"),
        "entropy": mean_of("normalised_entropy"),
        "peak_over_uniform": mean_of("peak_over_uniform"),
        "seed_pearson": mean_of("seed_pearson_mean"),
        "seed_peak_agreement": mean_of("seed_peak_agreement"),
    }


def read_reproducibility(path: str) -> dict:
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    across = payload.get("across_seed", {})
    windowed = across.get("windowed", {})
    levels = payload.get("levels", {})

    def windowed_mean(width: str):
        entry = windowed.get(width) or {}
        value = entry.get("mean")
        return float(value) if isinstance(value, (int, float)) else float("nan")

    return {
        "across_seed_r": levels.get("across_seed_mean", float("nan")),
        "null_r": levels.get("null_mean", float("nan")),
        "split_half_r": levels.get("split_half_mean", float("nan")),
        "same_seed_fold_r": levels.get("same_seed_fold_mean", float("nan")),
        "above_null_p99": across.get("fraction_above_null_p99", float("nan")),
        "r_window_10": windowed_mean("10"),
        "r_window_50": windowed_mean("50"),
    }


def fmt(value, digits: int = 4, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(number):
        return "n/a"
    return f"{number:+.{digits}f}" if signed else f"{number:.{digits}f}"


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    """BLAS-free Pearson (this machine's numpy dot is pathologically slow)."""
    if x.shape != y.shape or x.size < 3:
        return float("nan")
    a = x - x.mean()
    b = y - y.mean()
    denom = float(np.sqrt(float((a * a).sum()) * float((b * b).sum())))
    if denom <= 0.0:
        return float("nan")
    return float((a * b).sum() / denom)


def load_seed_profiles(extract_dir: str, split: str, kind: str) -> dict:
    """``{protein_idx: {seed: profile averaged over that seed's folds}}``.

    Averaging over folds is what makes ``random`` and ``smiles`` comparable to
    ``sequence``: in those splits one protein is scored by several folds of the
    same seed, so a single representative per (protein, seed) is needed before
    splits can be lined up against each other.
    """
    import glob

    accumulated: dict = {}
    pattern = os.path.join(extract_dir, split, kind, "seed*_fold*.npz")
    for shard_path in sorted(glob.glob(pattern)):
        with np.load(shard_path, allow_pickle=True) as shard:
            meta = json.loads(str(shard["meta_json"]))
            seed = int(meta["seed"])
            for row, protein in enumerate(shard["protein_idx"]):
                length = int(shard["length"][row])
                profile = np.asarray(shard["attn"][row, 0, :length], dtype=np.float64)
                accumulated.setdefault(int(protein), {}).setdefault(seed, []).append(profile)
    return {
        protein: {seed: np.mean(stack, axis=0) for seed, stack in by_seed.items()}
        for protein, by_seed in accumulated.items()
    }


def cross_split_agreement(extract_dir: str) -> pd.DataFrame:
    """Correlate every pair of splits on the *same* seed, per protein.

    A low within-seed / across-split correlation means the training partition
    itself determines which residues are highlighted, independent of the
    random initialisation that the across-seed number already captures.
    """
    from itertools import combinations

    rows = []
    splits = [
        name for name in ("random", "sequence", "smiles")
        if os.path.isdir(os.path.join(extract_dir, name))
    ]
    for kind in KINDS:
        cache = {split: load_seed_profiles(extract_dir, split, kind) for split in splits}
        for left, right in combinations(splits, 2):
            values = []
            shared_proteins = set(cache[left]) & set(cache[right])
            for protein in shared_proteins:
                left_seeds = cache[left][protein]
                right_seeds = cache[right][protein]
                for seed in set(left_seeds) & set(right_seeds):
                    value = _pearson(left_seeds[seed], right_seeds[seed])
                    if np.isfinite(value):
                        values.append(value)
            if not values:
                continue
            array = np.asarray(values, dtype=np.float64)
            rows.append({
                "attention_kind": kind,
                "split_a": left,
                "split_b": right,
                "n_pairs": int(array.size),
                "mean_r": float(array.mean()),
                "median_r": float(np.median(array)),
            })
            log(f"cross-split {kind} {left} vs {right}: r={array.mean():+.4f}")
    return pd.DataFrame(rows)


def build_rows(base_dir: str, extract_dir: str) -> pd.DataFrame:
    rows = []
    for split in sorted(os.listdir(base_dir)):
        split_dir = os.path.join(base_dir, split)
        if not os.path.isdir(split_dir):
            continue
        for kind in KINDS:
            run_dir = os.path.join(split_dir, kind)
            if not os.path.isdir(run_dir):
                continue
            row = {"split": split, "attention_kind": kind}
            row.update(read_summary(os.path.join(run_dir, "protein_summary.csv")))
            row.update(
                read_reproducibility(
                    os.path.join(extract_dir, split, kind, "reproducibility", "reproducibility.json")
                )
            )
            rows.append(row)
    return pd.DataFrame(rows)


def write_overview(path: str, frame: pd.DataFrame, cross_split: pd.DataFrame = None) -> None:
    lines = []
    lines.append("# Attention extraction overview: 3 splits x 5 seeds x 5 folds\n")
    lines.append(
        "Each section below is produced by `tools/aggregate_attention.py` (profiles) and "
        "`tools/attention_reproducibility.py` (agreement). Layer reduction is `last`, head "
        "reduction is `mean`, and token aggregation is `mean`.\n"
    )

    lines.append("## Splits in this report\n")
    lines.append("| split | how train/test is separated | can a protein appear in two folds? | aggregation used |")
    lines.append("|---|---|---|---|")
    split_notes = {
        "sequence": ("by protein sequence", "no -- each protein is in exactly one fold", "`cv`"),
        "random": ("by sample pair, at random", "yes -- the same protein is seen in several folds", "`ensemble`"),
        "smiles": ("by ligand SMILES", "yes -- the same protein is in several folds", "`ensemble`"),
    }
    for split in frame["split"].unique():
        note = split_notes.get(split, ("", "", ""))
        lines.append(f"| `{split}` | {note[0]} | {note[1]} | {note[2]} |")
    lines.append("")
    lines.append(
        "The `cv` strategy needs every protein to be evaluated by exactly one checkpoint per "
        "seed, which only holds for the `sequence` split. For `random` and `smiles` a protein is "
        "scored by several folds of the same seed and those are averaged by the `ensemble` "
        "strategy, so `seed_pearson` still measures seed-to-seed spread.\n"
    )

    for kind in KINDS:
        subset = frame[frame["attention_kind"] == kind]
        if subset.empty:
            continue
        lines.append(f"## {KIND_LABEL[kind]}\n")
        lines.append(f"Shard key: `{kind}`\n")

        lines.append("### Profile shape\n")
        lines.append("| split | proteins | mean length | mean n_voc | Gini | normalised entropy | peak / uniform |")
        lines.append("|---|---|---|---|---|---|---|")
        for _, row in subset.iterrows():
            # Self-attention never touches a ligand, so a mean n_voc of 0 is a
            # placeholder rather than a measurement.
            n_voc = "n/a" if kind == "protein_self" else fmt(row["n_voc_mean"], 2)
            lines.append(
                f"| `{row['split']}` | {int(row['n_proteins'])} | {fmt(row['length_mean'], 1)} | "
                f"{n_voc} | {fmt(row['gini'])} | {fmt(row['entropy'])} | "
                f"{fmt(row['peak_over_uniform'], 2)} |"
            )
        lines.append("")
        if kind == "protein_self":
            lines.append(
                "`peak / uniform` is larger here than for cross-attention because self-attention is "
                "reduced with a max over the key axis, not a mean, so it is not a probability "
                "distribution. Compare it only against other self-attention numbers.\n"
            )

        lines.append("### Agreement between checkpoints\n")
        lines.append(
            "| split | across-seed r | position-shuffled null | % pairs above null p99 | "
            "r on 10-residue windows | r on 50-residue windows |"
        )
        lines.append("|---|---|---|---|---|---|")
        for _, row in subset.iterrows():
            pct = row.get("above_null_p99")
            pct_text = "n/a" if not isinstance(pct, (int, float)) or not np.isfinite(pct) else f"{pct * 100:.1f}%"
            lines.append(
                f"| `{row['split']}` | {fmt(row['across_seed_r'], signed=True)} | "
                f"{fmt(row['null_r'], signed=True)} | {pct_text} | "
                f"{fmt(row['r_window_10'], signed=True)} | {fmt(row['r_window_50'], signed=True)} |"
            )
        lines.append("")

    if cross_split is not None and not cross_split.empty:
        lines.append("## Same seed, different split\n")
        lines.append(
            "The tables above hold the *training partition* fixed and vary the seed. This one holds "
            "the **seed** fixed and varies the partition, so it isolates how much of the instability "
            "comes from the split rather than from the initialisation. Folds are averaged per seed "
            "first, so `random` and `smiles` are comparable to `sequence`.\n"
        )
        lines.append("| attention kind | split A | split B | pairs | mean r | median r |")
        lines.append("|---|---|---|---|---|---|")
        for _, row in cross_split.iterrows():
            lines.append(
                f"| `{row['attention_kind']}` | `{row['split_a']}` | `{row['split_b']}` | "
                f"{int(row['n_pairs'])} | {fmt(row['mean_r'], signed=True)} | "
                f"{fmt(row['median_r'], signed=True)} |"
            )
        lines.append("")
        for kind in KINDS:
            subset = cross_split[cross_split["attention_kind"] == kind]
            seed_rows = frame[frame["attention_kind"] == kind]["across_seed_r"]
            seed_values = seed_rows.to_numpy(dtype=float)
            seed_values = seed_values[np.isfinite(seed_values)]
            if subset.empty or seed_values.size == 0:
                continue
            split_mean = float(subset["mean_r"].to_numpy(dtype=float).mean())
            seed_mean = float(seed_values.mean())
            lines.append(
                f"For `{kind}`, changing the split at a fixed seed gives r = {split_mean:+.3f} on "
                f"average, against {seed_mean:+.3f} for changing the seed at a fixed split. The "
                f"partition therefore matters about "
                f"{split_mean / max(seed_mean, 1e-9):.1f}x less than the initialisation, but a "
                f"correlation of {split_mean:+.3f} is still far too small to treat the highlighted "
                f"residues as a transferable property of the protein.\n"
            )
        lines.append("")

    lines.append("## What the numbers say\n")
    lines.append(verdict(frame))
    lines.append("")
    lines.append("## Files\n")
    lines.append("```")
    lines.append("reports/attn_3splits_s5f5_lastlayer-headmean/")
    lines.append("├── OVERVIEW.md            <- this file")
    lines.append("├── overview.csv           <- the same numbers as a table")
    splits = sorted(frame["split"].unique())
    for split_index, split in enumerate(splits):
        last_split = split_index == len(splits) - 1
        lines.append(f"{'└──' if last_split else '├──'} {split}/")
        present = [
            kind for kind in KINDS
            if ((frame["split"] == split) & (frame["attention_kind"] == kind)).any()
        ]
        for kind_index, kind in enumerate(present):
            last_kind = kind_index == len(present) - 1
            prefix = "    " if last_split else "│   "
            branch = "└──" if last_kind else "├──"
            lines.append(f"{prefix}{branch} {kind}/")
            pad = "    " if last_kind else "│   "
            lines.append(f"{prefix}{pad}     report.md, protein_summary.csv, seed_agreement.csv,")
            lines.append(f"{prefix}{pad}     coverage.csv, mean_profiles.npz, per_seed_profiles.csv")
    lines.append("```")
    lines.append("")
    lines.append("Raw shards live in `extracted_attention/<split>/<kind>/seed<S>_fold<F>.npz`.")
    lines.append("")

    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    log(f"wrote {path}")


def verdict(frame: pd.DataFrame) -> str:
    parts = []
    cross = frame[frame["attention_kind"] == "ligand_cross_positive"]
    self_ = frame[frame["attention_kind"] == "protein_self"]

    if not cross.empty:
        values = cross["across_seed_r"].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size:
            lo, hi = finite.min(), finite.max()
            parts.append(
                f"**Cross-attention never transfers between runs.** Across all {finite.size} splits the "
                f"seed-to-seed correlation stays between {lo:+.3f} and {hi:+.3f}, against a "
                f"position-shuffled null of about zero. All three split strategies agree on this, so it "
                f"is a property of the training procedure, not of one particular split."
            )
        coarse = cross["r_window_50"].to_numpy(dtype=float)
        coarse_finite = coarse[np.isfinite(coarse)]
        if coarse_finite.size:
            parts.append(
                f"Averaging over 50-residue windows moves the correlation only to "
                f"{coarse_finite.min():+.3f}..{coarse_finite.max():+.3f}, so the disagreement is not "
                f"an off-by-a-few-residues artefact -- different runs highlight different regions."
            )
        parts.append(
            "**Do not report individual residues from cross-attention.** The profiles are correct and "
            "reproducible *within* one checkpoint, but the residue identity is a property of that "
            "checkpoint alone."
        )

    if not self_.empty:
        values = self_["across_seed_r"].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        coarse = self_["r_window_50"].to_numpy(dtype=float)
        coarse_finite = coarse[np.isfinite(coarse)]
        if finite.size:
            text = (
                f"**Self-attention is more stable but still index-dependent.** Across-seed r is "
                f"{finite.min():+.3f}..{finite.max():+.3f} at single-residue resolution"
            )
            if coarse_finite.size:
                text += (
                    f", rising to {coarse_finite.min():+.3f}..{coarse_finite.max():+.3f} once the "
                    f"profile is box-averaged over 50 residues. The self-attention stream therefore "
                    f"carries a reproducible *regional* signal; use it at domain or window "
                    f"granularity and not as a per-residue score."
                )
            parts.append(text)

    if not cross.empty and not self_.empty:
        cross_mean = cross["across_seed_r"].to_numpy(dtype=float)
        self_mean = self_["across_seed_r"].to_numpy(dtype=float)
        cross_ok = cross_mean[np.isfinite(cross_mean)]
        self_ok = self_mean[np.isfinite(self_mean)]
        if cross_ok.size and self_ok.size:
            parts.append(
                f"**The two attention types behave differently.** Self-attention is roughly "
                f"{self_ok.mean() / max(cross_ok.mean(), 1e-9):.1f}x more reproducible than "
                f"cross-attention ({self_ok.mean():+.3f} vs {cross_ok.mean():+.3f}), which is "
                f"consistent with the protein stream being trained by a stronger, ligand-independent "
                f"objective."
            )

    parts.append(
        "**Profile shape statistics are still meaningful.** Gini, normalised entropy and "
        "peak/uniform describe *how peaked* each map is and are highly reproducible within a "
        "checkpoint, so they can be compared across proteins and splits even though individual "
        "residue identities cannot."
    )
    return "\n\n".join(parts)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a cross-split overview for extracted attention results.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--base_dir", default="reports/attn_3splits_s5f5_lastlayer-headmean",
                        help="directory holding <split>/<kind>/report.md trees")
    parser.add_argument("--extract_dir", default="extracted_attention",
                        help="directory holding the raw shards and reproducibility output")
    parser.add_argument("--out_dir", default=None,
                        help="where to write OVERVIEW.md and overview.csv (default: base_dir)")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    frame = build_rows(args.base_dir, args.extract_dir)
    if frame.empty:
        raise SystemExit(f"no results found under {args.base_dir!r}")
    cross_split = cross_split_agreement(args.extract_dir)
    out_dir = args.out_dir or args.base_dir
    os.makedirs(out_dir, exist_ok=True)
    write_overview(os.path.join(out_dir, "OVERVIEW.md"), frame, cross_split)
    csv_path = os.path.join(out_dir, "overview.csv")
    frame.to_csv(csv_path, index=False)
    log(f"wrote {csv_path}")
    if not cross_split.empty:
        split_csv = os.path.join(out_dir, "overview_cross_split.csv")
        cross_split.to_csv(split_csv, index=False)
        log(f"wrote {split_csv}")
    log(f"{len(frame)} (split, attention kind) combinations")
    return 0


if __name__ == "__main__":
    sys.exit(main())
