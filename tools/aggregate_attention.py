# -*- coding: utf-8 -*-
"""Aggregate the per-shard attention shards written by extract_multi_attention.py.

WHAT IT DOES
------------
``tools/extract_multi_attention.py`` writes one ``.npz`` per (seed, fold). Each
file only contains the proteins that were in that fold's **validation** set, so
a protein appears in exactly one shard per seed and is always scored by a
checkpoint that never trained on it.

This script turns those 25 files into per-protein summaries:

``--strategy cv`` (default, the defensible one)
    For every protein, collect the 5 estimates obtained from the 5 seeds (each
    from the fold that excluded it). Report mean, dispersion and cross-seed
    agreement. A protein needs ``--min_seeds`` estimates to be reported.

``--strategy ensemble``
    Ignore the fold origin and average all 25 checkpoints. This leaks: 20 of
    the 25 checkpoints were trained on the protein. Kept only so the size of the
    leak can be quantified against the CV numbers.

OUTPUTS (in ``--out_dir``)
--------------------------
``per_seed_profiles.csv``  long format, one row per (protein, seed, residue).
                           Use for plotting; can get large.
``protein_summary.csv``    one row per protein: peak residue, entropy, Gini,
                           centre of mass, cross-seed correlation, ...
``seed_agreement.csv``     pairwise Pearson r between the 5 seeds per protein.
``coverage.csv``           how many seeds contributed to each protein.
``report.md``              the human readable digest, including the caveats.
``run_meta.json``          the exact command line and input fingerprints.

USAGE
-----
    python tools/aggregate_attention.py \\
        --input_dir extracted_attention/sequence/ligand_cross_positive \\
        --out_dir reports/attn_3splits_s5f5_lastlayer-headmean/sequence/ligand_cross_positive

    python tools/aggregate_attention.py \\
        --input_dir extracted_attention/sequence/protein_self \\
        --out_dir reports/attn_3splits_s5f5_lastlayer-headmean/sequence/protein_self --min_seeds 5

NOTE
----
Padding is stripped using the stored ``length``. Residue indices are reported
1-based (``residue`` = position in the full protein sequence), because that is
how they line up with the sequence and with structural annotations.
"""

import argparse
import glob
import json
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def log(message: str) -> None:
    print(message, flush=True)


def safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson r without BLAS.

    This host has a pathological BLAS (``np.dot`` on large vectors is ~100x
    slower than elementwise ops), so the correlation is computed from explicit
    elementwise products. Vectors here are a few hundred elements long.
    """
    if x.size != y.size or x.size < 2:
        return float("nan")
    a = x - x.mean()
    b = y - y.mean()
    denominator = np.sqrt(float((a * a).sum()) * float((b * b).sum()))
    if denominator <= 0:
        return float("nan")
    return float((a * b).sum() / denominator)


def normalised_entropy(profile: np.ndarray) -> float:
    """Shannon entropy of the profile divided by ``log(length)``.

    1.0 means attention is spread uniformly over every residue; values near 0
    mean it concentrates on a handful of positions.
    """
    if profile.size < 2:
        return float("nan")
    positive = profile[profile > 0]
    if positive.size == 0:
        return float("nan")
    entropy = -float((positive * np.log(positive)).sum())
    return entropy / float(np.log(profile.size))


def gini_coefficient(profile: np.ndarray) -> float:
    """Gini coefficient of the profile (0 = uniform, 1 = all mass on one residue)."""
    if profile.size < 2:
        return float("nan")
    ordered = np.sort(profile)
    count = ordered.size
    cumulative = np.cumsum(ordered)
    total = float(cumulative[-1])
    if total <= 0:
        return float("nan")
    index = np.arange(1, count + 1, dtype=np.float64)
    return float((2.0 * float((index * ordered).sum())) / (count * total) - (count + 1.0) / count)


def centre_of_mass(profile: np.ndarray) -> float:
    """Mean residue position weighted by attention (1-based)."""
    total = float(profile.sum())
    if total <= 0:
        return float("nan")
    positions = np.arange(1, profile.size + 1, dtype=np.float64)
    return float((positions * profile).sum() / total)


def top_indices(profile: np.ndarray, k: int) -> List[int]:
    """1-based indices of the k highest-attention residues."""
    if profile.size == 0:
        return []
    k = min(int(k), profile.size)
    # argpartition is O(n); sort only the selected block.
    selected = np.argpartition(-profile, k - 1)[:k]
    selected = selected[np.argsort(-profile[selected])]
    return [int(index) + 1 for index in selected]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_shards(input_dir: Path) -> Dict[str, Dict[str, object]]:
    """Read every ``seed<S>_fold<K>.npz`` under ``input_dir``.

    Returns ``{shard_name: {seed, fold, idx, profiles, length, n_voc, name, meta}}``
    where ``profiles`` keeps the padding so indices stay aligned.
    """
    paths = sorted(input_dir.glob("seed*_fold*.npz"))
    if not paths:
        raise SystemExit(f"No shards found in {input_dir}")
    shards: Dict[str, Dict[str, object]] = {}
    for path in paths:
        if path.name.endswith(".PARTIAL.npz"):
            log(f"[warn] ignoring partial shard {path.name}")
            continue
        payload = np.load(path, allow_pickle=True)
        meta = json.loads(str(payload["meta_json"]))
        attn = np.asarray(payload["attn"])
        if attn.ndim != 3:
            raise SystemExit(f"{path.name}: expected 3-D attn (N, layers, residues)")
        if attn.shape[1] != 1:
            raise SystemExit(
                f"{path.name}: attn has {attn.shape[1]} layer slots; aggregate only "
                "after --layer_reduction last/mean/first"
            )
        shards[path.stem] = {
            "seed": int(meta["seed"]),
            "fold": int(meta["fold"]),
            "idx": np.asarray(payload["protein_idx"], dtype=np.int64),
            "profiles": attn[:, 0, :],
            "length": np.asarray(payload["length"], dtype=np.int64),
            "n_voc": np.asarray(payload["n_voc"], dtype=np.int64),
            "name": np.asarray(payload["name"]).astype(str),
            "sequence": np.asarray(payload["sequence"]).astype(str),
            "meta": meta,
        }
    return shards


def group_by_seed(shards: Dict[str, Dict[str, object]]) -> Dict[int, List[Dict[str, object]]]:
    grouped: Dict[int, List[Dict[str, object]]] = {}
    for shard in shards.values():
        grouped.setdefault(int(shard["seed"]), []).append(shard)
    for seed in grouped:
        grouped[seed].sort(key=lambda item: int(item["fold"]))
    return grouped


def collect_cv_profiles(
    grouped: Dict[int, List[Dict[str, object]]],
) -> Dict[int, Dict[int, Dict[str, object]]]:
    """``{protein_idx: {seed: {profile, length, name, sequence, n_voc}}}``.

    Within one seed a protein must appear in at most one fold; that is what
    makes the CV estimate unbiased, so it is checked rather than assumed.
    """
    per_protein: Dict[int, Dict[int, Dict[str, object]]] = {}
    for seed, shards in grouped.items():
        seen: Dict[int, str] = {}
        for shard in shards:
            for row, protein in enumerate(shard["idx"]):
                protein = int(protein)
                if protein in seen:
                    raise SystemExit(
                        f"protein {protein} appears in both {seen[protein]} and "
                        f"fold {shard['fold']} of seed {seed}: the fold split is "
                        "not a partition"
                    )
                seen[protein] = f"fold {shard['fold']}"
                length = int(shard["length"][row])
                entry = per_protein.setdefault(protein, {})
                entry[seed] = {
                    "profile": np.asarray(shard["profiles"][row, :length], dtype=np.float64),
                    "length": length,
                    "name": str(shard["name"][row]),
                    "sequence": str(shard["sequence"][row]),
                    "n_voc": int(shard["n_voc"][row]),
                    "fold": int(shard["fold"]),
                }
    return per_protein


def collect_ensemble_profiles(
    shards: Dict[str, Dict[str, object]],
) -> Dict[int, Dict[int, Dict[str, object]]]:
    """``{protein_idx: {seed: ...}}`` using *every* checkpoint.

    A protein can then be scored by five folds of the same seed; they are
    averaged into one entry per seed so ``--strategy ensemble`` still reports a
    seed-level spread.
    """
    accumulator: Dict[int, Dict[int, List[np.ndarray]]] = {}
    meta_by_key: Dict[Tuple[int, int], Dict[str, object]] = {}
    for shard in shards.values():
        seed = int(shard["seed"])
        for row, protein in enumerate(shard["idx"]):
            protein = int(protein)
            length = int(shard["length"][row])
            accumulator.setdefault(protein, {}).setdefault(seed, []).append(
                np.asarray(shard["profiles"][row, :length], dtype=np.float64)
            )
            meta_by_key.setdefault(
                (protein, seed),
                {
                    "length": length,
                    "name": str(shard["name"][row]),
                    "sequence": str(shard["sequence"][row]),
                    "n_voc": int(shard["n_voc"][row]),
                },
            )

    collected: Dict[int, Dict[int, Dict[str, object]]] = {}
    for protein, by_seed in accumulator.items():
        for seed, profiles in by_seed.items():
            stacked = np.stack(profiles, axis=0)
            base = meta_by_key[(protein, seed)]
            collected.setdefault(protein, {})[seed] = {
                "profile": stacked.mean(axis=0),
                "length": base["length"],
                "name": base["name"],
                "sequence": base["sequence"],
                "n_voc": base["n_voc"],
                "n_models": len(profiles),
            }
    return collected


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def summarise(
    per_protein: Dict[int, Dict[int, Dict[str, object]]],
    min_seeds: int,
    top_k: Sequence[int],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[int, np.ndarray]]:
    """Build the summary tables.

    Returns ``(summary, agreement, long_rows, coverage, mean_profiles)``.
    """
    summary_rows: List[Dict[str, object]] = []
    agreement_rows: List[Dict[str, object]] = []
    long_rows: List[Dict[str, object]] = []
    coverage_rows: List[Dict[str, object]] = []
    mean_profiles: Dict[int, np.ndarray] = {}

    max_top = max(top_k) if top_k else 0

    for protein in sorted(per_protein):
        by_seed = per_protein[protein]
        seeds = sorted(by_seed)
        any_entry = by_seed[seeds[0]]
        length = int(any_entry["length"])

        coverage_rows.append(
            {
                "protein_idx": protein,
                "name": any_entry["name"],
                "length": length,
                "n_seeds": len(seeds),
                "seeds": " ".join(str(seed) for seed in seeds),
            }
        )
        if len(seeds) < max(int(min_seeds), 1):
            continue

        stacked = np.stack([by_seed[seed]["profile"] for seed in seeds], axis=0)  # (S, L)
        mean_profile = stacked.mean(axis=0)
        std_profile = stacked.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros(length)
        mean_profiles[protein] = mean_profile

        # --- cross-seed agreement ---------------------------------------
        correlations: List[float] = []
        for first, second in combinations(range(len(seeds)), 2):
            r = safe_pearson(stacked[first], stacked[second])
            correlations.append(r)
            agreement_rows.append(
                {
                    "protein_idx": protein,
                    "name": any_entry["name"],
                    "seed_a": seeds[first],
                    "seed_b": seeds[second],
                    "pearson_r": r,
                }
            )
        finite_correlations = [value for value in correlations if np.isfinite(value)]

        # --- shape statistics on the seed-averaged profile --------------
        row: Dict[str, object] = {
            "protein_idx": protein,
            "name": any_entry["name"],
            "length": length,
            "n_seeds": len(seeds),
            "n_voc_mean": float(np.mean([by_seed[seed]["n_voc"] for seed in seeds])),
            "profile_sum": float(mean_profile.sum()),
            "peak_residue": int(np.argmax(mean_profile)) + 1,
            "peak_value": float(mean_profile.max()),
            "peak_over_uniform": float(mean_profile.max() * length),
            "normalised_entropy": normalised_entropy(mean_profile / mean_profile.sum()),
            "gini": gini_coefficient(mean_profile / mean_profile.sum()),
            "centre_of_mass": centre_of_mass(mean_profile / mean_profile.sum()),
            "n_terminal_half_mass": float(mean_profile[: length // 2].sum()),
            "c_terminal_half_mass": float(mean_profile[length // 2:].sum()),
            "seed_pearson_mean": float(np.mean(finite_correlations)) if finite_correlations else float("nan"),
            "seed_pearson_min": float(np.min(finite_correlations)) if finite_correlations else float("nan"),
            "seed_peak_agreement": float(
                np.mean([int(np.argmax(by_seed[seed]["profile"])) == int(np.argmax(mean_profile))
                         for seed in seeds])
            ),
            "profile_std_mean": float(std_profile.mean()),
            "sequence": any_entry["sequence"],
        }
        for k in top_k:
            row[f"top{k}_residues"] = ";".join(str(index) for index in top_indices(mean_profile, k))
        # Keep the top-k list consistent even if a smaller protein appears.
        _ = max_top
        summary_rows.append(row)

        for seed in seeds:
            profile = by_seed[seed]["profile"]
            for residue in range(length):
                long_rows.append(
                    {
                        "protein_idx": protein,
                        "name": any_entry["name"],
                        "seed": seed,
                        "residue": residue + 1,
                        "attention": float(profile[residue]),
                    }
                )

    summary = pd.DataFrame(summary_rows)
    agreement = pd.DataFrame(agreement_rows)
    long_frame = pd.DataFrame(long_rows)
    coverage = pd.DataFrame(coverage_rows)
    return summary, agreement, long_frame, coverage, mean_profiles


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def load_reproducibility(input_dir: Path) -> Dict[str, object]:
    """Load the companion reproducibility report, if it has been generated.

    ``tools/attention_reproducibility.py`` writes
    ``<input_dir>/reproducibility/reproducibility.json``.  Reading it here keeps
    the headline summary and the reliability numbers in one document instead of
    leaving the reader to reconcile two files.
    """
    candidate = Path(input_dir) / "reproducibility" / "reproducibility.json"
    if not candidate.is_file():
        return {}
    try:
        with candidate.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return {}


def write_report(
    path: Path,
    args,
    summary: pd.DataFrame,
    agreement: pd.DataFrame,
    coverage: pd.DataFrame,
    shards: Dict[str, Dict[str, object]],
) -> None:
    lines: List[str] = []
    kind = shards[next(iter(shards))]["meta"]["attention_kind"]
    lines.append("# Attention extraction summary\n")
    lines.append(f"* attention kind: `{kind}`")
    lines.append(f"* input: `{args.input_dir}`")
    lines.append(f"* strategy: `{args.strategy}`")
    lines.append(f"* shards read: {len(shards)}")
    lines.append(f"* proteins reported: {len(summary)}")
    lines.append(f"* minimum seeds per protein: {args.min_seeds}\n")

    seeds_present = sorted({int(shard["seed"]) for shard in shards.values()})
    lines.append(f"Seeds: {', '.join(str(seed) for seed in seeds_present)}\n")

    # --- coverage -----------------------------------------------------
    lines.append("## Coverage\n")
    distribution = coverage["n_seeds"].value_counts().sort_index()
    lines.append("| seeds contributing | proteins |")
    lines.append("|---|---|")
    for seed_count, protein_count in distribution.items():
        lines.append(f"| {seed_count} | {protein_count} |")
    lines.append("")

    if summary.empty:
        path.write_text("\n".join(lines), encoding="utf-8")
        return

    # --- headline statistics ------------------------------------------
    lines.append("## Headline statistics\n")
    lines.append("| metric | mean | median | min | max |")
    lines.append("|---|---|---|---|---|")
    for column in ("length", "n_voc_mean", "normalised_entropy", "gini",
                   "peak_over_uniform", "seed_pearson_mean", "seed_peak_agreement"):
        if column not in summary:
            continue
        values = summary[column].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            continue
        lines.append(
            f"| {column} | {finite.mean():.4f} | {np.median(finite):.4f} | "
            f"{finite.min():.4f} | {finite.max():.4f} |"
        )
    lines.append("")

    # --- most / least concentrated -------------------------------------
    lines.append("## Most concentrated attention profiles\n")
    lines.append("| protein | length | Gini | normalised entropy | peak residue | peak/uniform |")
    lines.append("|---|---|---|---|---|---|")
    for _, row in summary.nlargest(10, "gini").iterrows():
        lines.append(
            f"| {row['name']} | {int(row['length'])} | {row['gini']:.4f} | "
            f"{row['normalised_entropy']:.4f} | {int(row['peak_residue'])} | "
            f"{row['peak_over_uniform']:.2f} |"
        )
    lines.append("")

    if not agreement.empty:
        lines.append("## Cross-seed reproducibility\n")
        correlations = agreement["pearson_r"].to_numpy(dtype=float)
        finite = correlations[np.isfinite(correlations)]
        if finite.size:
            lines.append(f"Pairwise Pearson r over {finite.size} (protein, seed-pair) combinations:")
            lines.append(
                f"mean {finite.mean():.4f}, median {np.median(finite):.4f}, "
                f"p10 {np.percentile(finite, 10):.4f}, p90 {np.percentile(finite, 90):.4f}"
            )
        lines.append("")

    # --- reliability context ------------------------------------------
    repro = load_reproducibility(Path(args.input_dir))
    levels = repro.get("levels") or {}
    if levels:
        lines.append("## Why the cross-seed number is what it is\n")
        lines.append(
            "Pearson r between two residue profiles is only interpretable next to the "
            "noise floor it should be compared with. The nested comparisons below "
            "separate the sources of disagreement:\n"
        )
        lines.append("| comparison | what varies | Pearson r (mean) |")
        lines.append("|---|---|---|")
        labels = [
            ("split_half_mean", "same checkpoint, split ligand halves",
             "nothing but the ligand subsample"),
            ("same_seed_fold_mean", "same seed, different fold checkpoint",
             "training rows"),
            ("across_seed_mean", "different seed, different fold",
             "training rows + initialisation"),
            ("null_mean", "position-shuffled null", "no positional signal at all"),
        ]
        for key, what, varies in labels:
            value = levels.get(key)
            if value is None:
                continue
            cell = f"{value:+.4f}" if isinstance(value, (int, float)) and np.isfinite(value) else "n/a"
            lines.append(f"| {what} | {varies} | {cell} |")
        lines.append("")
        verdict = repro.get("verdict")
        if verdict:
            lines.append(str(verdict))
            lines.append("")
        hint = f"`python tools/attention_reproducibility.py --input_dir {args.input_dir}`"
        note = ""
        if "split_half_mean" in levels:
            note = " (the `--split_half` flag, which needs a GPU, produced the first two rows)"
        elif "split_half_mean" not in levels and levels.get("across_seed_mean") is not None:
            note = (" (add `--split_half` with a GPU to also check ligand split-half and "
                    "same-seed/different-fold agreement, which apply to cross-attention only)")
        lines.append(
            "Full diagnostics, including the coarse-graining table and the permutation "
            f"null, are in `reproducibility/reproducibility.md`. Regenerate with {hint}{note}."
        )
        lines.append("")
    else:
        lines.append("## Reliability not yet quantified\n")
        lines.append(
            "The correlation above has no noise floor attached. Run "
            "`python tools/attention_reproducibility.py --input_dir "
            f"{args.input_dir} --split_half` to compare it against split-half "
            "reliability and a position-shuffled null before interpreting it."
        )
        lines.append("")

    # --- mandatory caveats --------------------------------------------
    lines.append("## Caveats that must travel with these numbers\n")
    if kind == "ligand_cross":
        lines.append(
            "1. **Coverage.** Only proteins with at least one positive ligand can be "
            "scored. In `Origin_data` that is 547 of 1205 proteins (45.4%); the "
            "remaining 658 are absent from every table here. Any statement of the "
            "form 'OR residues are generally important at position X' is therefore "
            "conditioned on the protein being a validated responder to *something*."
        )
        lines.append(
            "2. **Each profile sums to 1.** The vector is a probability distribution "
            "over residues, obtained by averaging over ligands and over the ligand "
            "token axis. Raw magnitudes are not comparable across proteins; compare "
            "shape (peak/uniform, Gini, entropy), never the peak value itself."
        )
        lines.append(
            "3. **Selection bias.** Only `Responsive == 1` ligands enter the average. "
            "A protein with one positive ligand gets a single-ligand profile, a "
            "protein with 137 gets a heavily smoothed one. `n_voc_mean` is reported "
            "for exactly this reason and should be used as a covariate, or the "
            "analysis restricted to proteins with a comparable count."
        )
        lines.append(
            "4. **Ligand-length effect is removed by construction.** Averaging over "
            "the true token count cancels the `1/T_v` scale, so a 2-token and a "
            "139-token ligand contribute on the same scale. Residual differences can "
            "still come from the ligand distribution, not from length."
        )
        lines.append(
            "5. **Direction.** This is *ligand attends to protein* "
            "(`attention_weights['ligand_cross']`, softmax over residues). It answers "
            "'which residues does the ligand look at'. The reverse direction "
            "(`protein_cross`) has its softmax over ligand tokens and cannot yield a "
            "residue-importance profile."
        )
        lines.append(
            "6. **Residue-level reproducibility is very low.** Agreement between the "
            "five seed estimates is close to the position-shuffled null, while the "
            "*same* checkpoint reproduces its own profile almost perfectly when the "
            "ligand set is split in half. That combination means the profiles are "
            "computed correctly and are stable per checkpoint, but the identity of the "
            "attended residues is not a property of the protein-ligand pair -- it is a "
            "property of whichever checkpoint was trained. Do not report single "
            "residues as findings; see the reliability table above and "
            "`reproducibility/reproducibility.md`."
        )
    else:
        lines.append(
            "1. **Coverage.** All 1205 unique proteins appear, because self-attention "
            "needs no ligand."
        )
        lines.append(
            "2. **Aggregation is a max over the key axis.** Each query residue reports "
            "the strongest attention it pays to any other residue. This does not sum "
            "to 1 and the magnitudes are not probabilities."
        )
        lines.append(
            "3. **Ligand independence.** The protein self-attention stream does not "
            "see the ligand, which was verified to be bit-identical across ligands, "
            "so no ligand-selection bias applies here."
        )
        lines.append(
            "4. **Reproducibility is better than cross-attention but still limited at "
            "single-residue resolution.** Seeds agree only weakly residue-by-residue, "
            "yet agreement rises sharply once the profile is averaged over windows of "
            "tens of residues, so the self-attention stream carries a reproducible "
            "*regional* signal but not a reproducible per-residue one. Use it at "
            "region granularity; see `reproducibility/reproducibility.md`."
        )
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate per-shard attention npz files into per-protein summaries.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Directory produced by extract_multi_attention.py.")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--strategy", type=str, default="cv", choices=["cv", "ensemble"],
                        help="cv = one estimate per seed from the fold that excluded the "
                             "protein (unbiased). ensemble = average all checkpoints "
                             "(leaks, for reference only).")
    parser.add_argument("--min_seeds", type=int, default=3,
                        help="Proteins with fewer seed estimates are counted in "
                             "coverage.csv but excluded from the summary.")
    parser.add_argument("--top_k", type=int, nargs="+", default=[5, 10],
                        help="Report the k highest-attention residues per protein.")
    parser.add_argument("--no_long", action="store_true",
                        help="Skip per_seed_profiles.csv (large).")
    parser.add_argument("--top_n_plot", type=int, default=0,
                        help="If > 0 and matplotlib is available, write a PNG with the "
                             "attention profile of the N longest proteins.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    started = time.time()

    input_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shards = load_shards(input_dir)
    log(f"[load] {len(shards)} shard(s) from {input_dir}")
    grouped = group_by_seed(shards)
    log(f"[load] seeds: {', '.join(str(seed) for seed in sorted(grouped))}")

    if args.strategy == "cv":
        per_protein = collect_cv_profiles(grouped)
        log("[cv] verified: within each seed every protein came from exactly one fold")
    else:
        per_protein = collect_ensemble_profiles(shards)
        log("[ensemble] WARNING: 20 of 25 checkpoints trained on each protein")

    log(f"[aggregate] {len(per_protein)} unique proteins")
    summary, agreement, long_frame, coverage, mean_profiles = summarise(
        per_protein, args.min_seeds, args.top_k
    )

    summary.to_csv(out_dir / "protein_summary.csv", index=False)
    agreement.to_csv(out_dir / "seed_agreement.csv", index=False)
    coverage.to_csv(out_dir / "coverage.csv", index=False)
    if not args.no_long and not long_frame.empty:
        long_frame.to_csv(out_dir / "per_seed_profiles.csv", index=False)

    meta = {
        "command": " ".join(sys.argv),
        "input_dir": str(input_dir),
        "strategy": args.strategy,
        "min_seeds": args.min_seeds,
        "top_k": list(args.top_k),
        "n_shards": len(shards),
        "n_proteins_total": len(per_protein),
        "n_proteins_reported": int(len(summary)),
        "seeds": sorted(int(seed) for seed in grouped),
        "elapsed_seconds": round(time.time() - started, 2),
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    write_report(out_dir / "report.md", args, summary, agreement, coverage, shards)

    # Dump the seed-averaged profiles once, for downstream statistics.
    if mean_profiles:
        max_length = max(profile.size for profile in mean_profiles.values())
        proteins = sorted(mean_profiles)
        matrix = np.zeros((len(proteins), max_length), dtype=np.float32)
        lengths = np.zeros(len(proteins), dtype=np.int32)
        for row, protein in enumerate(proteins):
            profile = mean_profiles[protein]
            matrix[row, : profile.size] = profile
            lengths[row] = profile.size
        np.savez_compressed(
            out_dir / "mean_profiles.npz",
            protein_idx=np.asarray(proteins, dtype=np.int32),
            length=lengths,
            attn=matrix,
            names=np.asarray([per_protein[p][sorted(per_protein[p])[0]]["name"] for p in proteins]),
        )

    log(f"[write] {out_dir}")
    for name in ("protein_summary.csv", "seed_agreement.csv", "coverage.csv",
                 "per_seed_profiles.csv", "mean_profiles.npz", "report.md", "run_meta.json"):
        target = out_dir / name
        if target.exists():
            log(f"  {name:24s} {target.stat().st_size / 1024:.1f} KiB")
    log(f"[done] {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
