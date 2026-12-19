# -*- coding: utf-8 -*-
"""Aggregate per-shard attention profiles into per-protein summaries.

The shards are the ``seed<S>_fold<K>.npz`` files written by
``tools/extract_multi_attention.py``. Each file only contains the proteins that
were in that fold's validation set, so a protein appears in exactly one shard
per seed and is always scored by a checkpoint that never trained on it.

``strategy='cv'`` (default, the defensible one)
    For every protein, collect one estimate per seed (from the fold that
    excluded it). Report mean, dispersion and cross-seed agreement. A protein
    needs ``min_seeds`` estimates to be reported.

``strategy='ensemble'``
    Ignore the fold origin and average all checkpoints. This leaks; kept only
    so the size of the leak can be quantified against the CV numbers.

Padding is stripped using the stored ``length``; residue indices are 1-based.
"""

from __future__ import annotations

import json
import time
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from crossvoi.core import schema
from crossvoi.core.artifacts import command_line, ensure_dir, write_json
from crossvoi.core.model import log
from crossvoi.metrics import stats as _stats

# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_shards(input_dir: Path) -> Dict[str, Dict[str, object]]:
    """Read every ``seed<S>_fold<K>.npz`` under ``input_dir``.

    Returns ``{shard_name: {seed, fold, idx, profiles, length, n_voc, name, meta}}``
    where ``profiles`` keeps the padding so indices stay aligned.
    """
    paths = sorted(Path(input_dir).glob("seed*_fold*.npz"))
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
    """``{protein_idx: {seed: ...}}`` using *every* checkpoint."""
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
            r = _stats.safe_pearson(stacked[first], stacked[second])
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
            "normalised_entropy": _stats.normalised_entropy(mean_profile / mean_profile.sum()),
            "gini": _stats.gini_coefficient(mean_profile / mean_profile.sum()),
            "centre_of_mass": _stats.centre_of_mass(mean_profile / mean_profile.sum()),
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
            row[f"top{k}_residues"] = ";".join(
                str(index) for index in _stats.top_indices(mean_profile, k))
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
    agreement = pd.DataFrame(
        agreement_rows,
        columns=["protein_idx", "name", "seed_a", "seed_b", "pearson_r"],
    )
    long_frame = pd.DataFrame(long_rows)
    coverage = pd.DataFrame(coverage_rows)
    return summary, agreement, long_frame, coverage, mean_profiles


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def load_reproducibility(input_dir: Path) -> Dict[str, object]:
    """Load the companion reproducibility report, if it has been generated."""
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
    input_dir,
    strategy: str,
    min_seeds: int,
    summary: pd.DataFrame,
    agreement: pd.DataFrame,
    coverage: pd.DataFrame,
    shards: Dict[str, Dict[str, object]],
) -> None:
    lines: List[str] = []
    kind = shards[next(iter(shards))]["meta"]["attention_kind"]
    lines.append("# Attention extraction summary\n")
    lines.append(f"* attention kind: `{kind}`")
    lines.append(f"* input: `{input_dir}`")
    lines.append(f"* strategy: `{strategy}`")
    lines.append(f"* shards read: {len(shards)}")
    lines.append(f"* proteins reported: {len(summary)}")
    lines.append(f"* minimum seeds per protein: {min_seeds}\n")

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
    repro = load_reproducibility(Path(input_dir))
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
        hint = f"`python tools/attention_reproducibility.py --input_dir {input_dir}`"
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
            f"{input_dir} --split_half` to compare it against split-half "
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
# Driver
# ---------------------------------------------------------------------------
def run(
    input_dir,
    out_dir,
    strategy: str = "cv",
    min_seeds: int = 3,
    top_k: Sequence[int] = (5, 10),
    no_long: bool = False,
    command: Optional[str] = None,
) -> Dict[str, object]:
    """Aggregate shards in ``input_dir`` and write all outputs into ``out_dir``."""
    started = time.time()
    input_dir = Path(input_dir)
    out_dir = ensure_dir(out_dir)

    shards = load_shards(input_dir)
    log(f"[load] {len(shards)} shard(s) from {input_dir}")
    grouped = group_by_seed(shards)
    log(f"[load] seeds: {', '.join(str(seed) for seed in sorted(grouped))}")

    if strategy == "cv":
        per_protein = collect_cv_profiles(grouped)
        log("[cv] verified: within each seed every protein came from exactly one fold")
    else:
        per_protein = collect_ensemble_profiles(shards)
        log("[ensemble] WARNING: 20 of 25 checkpoints trained on each protein")

    log(f"[aggregate] {len(per_protein)} unique proteins")
    summary, agreement, long_frame, coverage, mean_profiles = summarise(
        per_protein, min_seeds, top_k
    )

    summary.to_csv(out_dir / "protein_summary.csv", index=False)
    agreement.to_csv(out_dir / "seed_agreement.csv", index=False)
    coverage.to_csv(out_dir / "coverage.csv", index=False)
    if not no_long and not long_frame.empty:
        long_frame.to_csv(out_dir / "per_seed_profiles.csv", index=False)

    seeds_present = sorted(int(seed) for seed in grouped)
    attention_kind = shards[next(iter(shards))]["meta"]["attention_kind"]
    elapsed = round(time.time() - started, 2)
    meta = {
        "command": command or command_line(),
        "input_dir": str(input_dir),
        "strategy": strategy,
        "min_seeds": min_seeds,
        "top_k": list(top_k),
        "n_shards": len(shards),
        "n_proteins_total": len(per_protein),
        "n_proteins_reported": int(len(summary)),
        "seeds": seeds_present,
        "elapsed_seconds": elapsed,
    }
    manifest = schema.build_manifest(
        "attention_profile",
        probe="aggregate_attention",
        config={
            "strategy": strategy, "min_seeds": min_seeds,
            "top_k": list(top_k), "n_shards": len(shards),
            "seeds": seeds_present, "no_long": bool(no_long),
            "attention_kind": attention_kind,
        },
        command=command,
        inputs={"input_dir": str(input_dir)},
    )
    # Keep the historical flat keys at top level for backward compatibility.
    for key, value in meta.items():
        if key != "command":
            manifest.setdefault(key, value)
    schema.write_manifest(out_dir, manifest)

    summary_payload = schema.stamp_summary(
        {
            "config": {
                "strategy": strategy, "min_seeds": min_seeds,
                "top_k": list(top_k), "n_shards": len(shards),
                "seeds": seeds_present, "no_long": bool(no_long),
                "attention_kind": attention_kind,
            },
            "n_shards": len(shards),
            "n_proteins_total": len(per_protein),
            "n_proteins_reported": int(len(summary)),
            "seeds": seeds_present,
            "elapsed_seconds": elapsed,
        },
        "attention_profile",
    )
    schema.validate_summary("attention_profile", summary_payload)
    write_json(out_dir / schema.SUMMARY_FILENAME, summary_payload)

    write_report(out_dir / "report.md", input_dir, strategy, min_seeds,
                 summary, agreement, coverage, shards)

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

    if mean_profiles:
        schema.validate_tables("attention_profile", out_dir)

    log(f"[write] {out_dir}")
    for name in ("protein_summary.csv", "seed_agreement.csv", "coverage.csv",
                 "per_seed_profiles.csv", "mean_profiles.npz", "SUMMARY.json",
                 "report.md", "run_meta.json"):
        target = out_dir / name
        if target.exists():
            log(f"  {name:24s} {target.stat().st_size / 1024:.1f} KiB")
    log(f"[done] {time.time() - started:.1f}s")
    return manifest
