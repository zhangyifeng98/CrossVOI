#!/usr/bin/env python
"""Reproducibility diagnostics for extracted cross-attention residue profiles.

The aggregator (``tools/aggregate_attention.py``) answers *what* the profiles look
like.  This script answers the harder question: *how much of a profile is signal?*

It separates three sources of variation:

1. **Ligand sampling noise** -- same checkpoint, the positive ligand set split in
   two halves.  Needs the GPU + checkpoints (``--split_half``).
2. **Training-split noise** -- same seed, different fold checkpoint.  Needs the
   GPU + checkpoints (``--split_half`` also computes this).
3. **Checkpoint-independent noise** -- different seed, different fold.  Computed
   from the extracted shards alone, so it always runs.

A fourth, purely arithmetic baseline is reported too: the same across-shard
correlation after randomly permuting residue positions of one profile.  That is
the null distribution for "no positional correspondence at all", which matters
because these profiles are extremely peaked (Gini ~ 0.77) and two independent
peaked vectors can already correlate slightly.

Finally the across-seed correlation is recomputed after box-averaging the
profiles over windows of several widths.  If the per-residue correlation is low
but the windowed correlation is high, the model agrees on *regions* and merely
disagrees on exact indices.

Outputs ``reproducibility.md`` and ``reproducibility.json`` in ``--out_dir``.

This script performs no linear algebra through BLAS (no ``@`` / ``np.dot``) on
purpose: the host reproduces numpy BLAS calls roughly 100x slower than expected.
All inner products are elementwise products summed with ``.sum()``.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from itertools import combinations

import numpy as np

# The project modules (``attention_extraction``, ``models``) live in the repository
# root, one level above this file.  Make them importable no matter where the script
# is invoked from.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

DEFAULT_FEATURE_CACHE = "data/Origin_data_features.npz"
DEFAULT_DATASET = "data/Origin_data.csv"
DEFAULT_RUNS_ROOT = "runs"


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def log(msg):
    print(f"[repro] {msg}", flush=True)


def fmt_duration(seconds):
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes, sec = divmod(int(round(seconds)), 60)
    if minutes < 60:
        return f"{minutes}:{sec:02d}"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{sec:02d}"


def pearson(x, y):
    """BLAS-free Pearson correlation; returns nan for degenerate input."""
    if x.shape != y.shape or x.size < 3:
        return float("nan")
    a = x - x.mean()
    b = y - y.mean()
    denom = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    if not np.isfinite(denom) or denom <= 0.0:
        return float("nan")
    return float((a * b).sum() / denom)


def describe(values):
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "p10": float(np.percentile(v, 10)),
        "p90": float(np.percentile(v, 90)),
        "min": float(v.min()),
        "max": float(v.max()),
    }


def fmt_stats(stats):
    if stats.get("n", 0) == 0:
        return "n=0"
    return (
        f"n={stats['n']}, mean {stats['mean']:+.4f}, median {stats['median']:+.4f}, "
        f"p10 {stats['p10']:+.4f}, p90 {stats['p90']:+.4f}"
    )


def box_smooth(vec, width):
    """Average consecutive non-overlapping blocks of ``width`` residues."""
    width = int(width)
    if width <= 1 or vec.size <= width:
        return vec.astype(np.float64, copy=True)
    n_blocks = int(math.ceil(vec.size / float(width)))
    out = np.empty(n_blocks, dtype=np.float64)
    for i in range(n_blocks):
        out[i] = vec[i * width:(i + 1) * width].mean()
    return out


# --------------------------------------------------------------------------- #
# shard loading
# --------------------------------------------------------------------------- #
def load_shards(input_dir):
    """Load every non-partial shard and index profiles by protein then seed."""
    paths = sorted(glob.glob(os.path.join(input_dir, "*.npz")))
    usable = [p for p in paths if not p.endswith(".PARTIAL.npz")]
    skipped = [p for p in paths if p.endswith(".PARTIAL.npz")]
    if skipped:
        log(f"ignoring {len(skipped)} partial shard(s)")
    if not usable:
        raise SystemExit(f"no usable shards found in {input_dir!r}")

    by_protein = {}
    by_seed_protein = {}
    n_profiles = 0
    for path in usable:
        data = np.load(path, allow_pickle=True)
        for key in ("protein_idx", "attn", "length"):
            if key not in data:
                raise SystemExit(f"{path}: missing required key {key!r}")
        try:
            meta = json.loads(str(data["meta_json"]))
        except Exception:
            meta = {}
        seed = meta.get("seed", os.path.basename(path))
        fold = meta.get("fold", "")

        n = len(data["length"])
        for row in range(n):
            length = int(data["length"][row])
            if length <= 0:
                continue
            prof = np.asarray(data["attn"][row], dtype=np.float64)
            profile = np.zeros(length, dtype=np.float64)
            for i in range(length):
                profile[i] = prof[0][i]
            pid = int(data["protein_idx"][row])
            by_protein.setdefault(pid, {})[seed] = profile
            by_seed_protein[(pid, seed)] = profile
            n_profiles += 1
    log(f"loaded {n_profiles} profiles over {len(by_protein)} proteins from {len(usable)} shard(s)")
    return by_protein, by_seed_protein, len(usable), len(skipped)


# --------------------------------------------------------------------------- #
# diagnostic 1: across-seed correlation + permutation null + windowed variant
# --------------------------------------------------------------------------- #
def across_seed_diagnostics(by_protein, windows, seed_for_null=0):
    rng = np.random.default_rng(seed_for_null)
    observed = []
    null = []
    n_pairs = 0
    for pid in sorted(by_protein):
        profiles = by_protein[pid]
        seeds = sorted(profiles)
        if len(seeds) < 2:
            continue
        for i, j in combinations(range(len(seeds)), 2):
            a, b = profiles[seeds[i]], profiles[seeds[j]]
            if a.shape != b.shape:
                continue
            r = pearson(a, b)
            if not np.isfinite(r):
                continue
            observed.append(r)
            null.append(pearson(a, rng.permutation(b)))
            n_pairs += 1

    win = {}
    for width in windows:
        vals = []
        for pid in sorted(by_protein):
            profiles = by_protein[pid]
            seeds = sorted(profiles)
            for i, j in combinations(range(len(seeds)), 2):
                a, b = profiles[seeds[i]], profiles[seeds[j]]
                if a.shape != b.shape:
                    continue
                r = pearson(box_smooth(a, width), box_smooth(b, width))
                if np.isfinite(r):
                    vals.append(r)
        win[int(width)] = describe(vals)

    obs_stats = describe(observed)
    null_stats = describe(null)
    null_arr = np.asarray([x for x in null if np.isfinite(x)], dtype=np.float64)
    obs_arr = np.asarray([x for x in observed if np.isfinite(x)], dtype=np.float64)
    exceed = float("nan")
    if null_arr.size > 0 and obs_arr.size > 0:
        cutoff = float(np.percentile(null_arr, 99))
        exceed = float((obs_arr > cutoff).mean())
    return {
        "n_pairs": n_pairs,
        "observed": obs_stats,
        "null": null_stats,
        "null_p99": float(np.percentile(null_arr, 99)) if null_arr.size else None,
        "fraction_above_null_p99": exceed,
        "windowed": win,
    }


# --------------------------------------------------------------------------- #
# diagnostic 2: split-half (ligand sampling) and same-seed/different-fold
# --------------------------------------------------------------------------- #
def profile_from_ligands(model, cache, device, pid, length, ligand_ids, torch_mod, true_length_fn):
    """Recompute one residue profile straight from the checkpoint."""
    torch = torch_mod
    acc = np.zeros(length, dtype=np.float64)
    prot = torch.from_numpy(cache["protein"][pid:pid + 1]).to(device)
    pmask = torch.from_numpy(cache["protein_mask"][pid:pid + 1]).to(device)
    for lid in ligand_ids:
        lig = torch.from_numpy(cache["ligand"][lid:lid + 1]).to(device)
        lmask = torch.from_numpy(cache["ligand_mask"][lid:lid + 1]).to(device)
        n_tok = true_length_fn(cache["ligand_mask"][int(lid)])
        with torch.no_grad():
            model(prot, lig, pmask, lmask, save_attention=True, average_attn_weights=True)
        weights = model.attention_weights["ligand_cross"][-1][0].float().cpu().numpy()
        block = weights[:n_tok, :length]
        for j in range(n_tok):
            for i in range(length):
                acc[i] += block[j, i]
    return acc / float(len(ligand_ids))


def checkpoint_diagnostics(args, by_seed_protein):
    try:
        import torch
        import pandas as pd
        from attention_extraction import (
            load_run_config,
            build_arch_config,
            load_model,
            load_feature_cache,
            true_length,
        )
    except Exception as exc:  # pragma: no cover
        raise SystemExit(f"checkpoint diagnostics need torch/pandas/attention_extraction: {exc}")

    cache = load_feature_cache(args.feature_cache)
    p_dim = int(cache["protein"].shape[2])
    l_dim = int(cache["ligand"].shape[2])

    if args.device == "cpu":
        device = torch.device("cpu")
    else:
        if not torch.cuda.is_available():
            raise SystemExit("--split_half requested but CUDA is unavailable")
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        if args.gpu_fraction and 0.0 < args.gpu_fraction < 1.0:
            torch.cuda.set_per_process_memory_fraction(args.gpu_fraction, device)

    frame = pd.read_csv(args.dataset_path)
    responsive = frame["Responsive"].to_numpy()
    prot_idx = cache["protein_indices"]
    lig_idx = cache["ligand_indices"]

    # positive ligand ids per protein, from the same row-aligned cache
    vocs_for = {}
    for pid in sorted(set(int(p) for p in prot_idx)):
        rows = np.where(prot_idx == pid)[0]
        keep = rows[responsive[rows] == 1]
        if keep.size == 0:
            continue
        vocs_for[pid] = np.unique(lig_idx[keep])

    run_dir = os.path.join(args.runs_root, f"sequence_cv_seed{args.split_half_seed}_{args.split_half_run_suffix}")
    if not os.path.isdir(run_dir):
        candidates = sorted(glob.glob(os.path.join(args.runs_root, f"sequence_cv_seed{args.split_half_seed}_*")))
        candidates = [c for c in candidates if os.path.isdir(c)]
        if not candidates:
            raise SystemExit(f"no run directory for seed {args.split_half_seed} under {args.runs_root!r}")
        run_dir = candidates[0]
    log(f"checkpoint diagnostics using {run_dir}")

    fold_paths = [os.path.join(run_dir, f"fold_{f}.pt") for f in range(1, 6)]
    missing = [p for p in fold_paths if not os.path.isfile(p)]
    if missing:
        raise SystemExit(f"missing checkpoint(s): {missing}")

    run_config = load_run_config(run_dir)
    arch = build_arch_config(run_config, None)

    rng = np.random.default_rng(args.split_half_rng_seed)
    candidates = [pid for pid in sorted(vocs_for) if vocs_for[pid].size >= 4]
    if not candidates:
        raise SystemExit("no protein with at least 4 positive ligands; cannot split in half")
    rng.shuffle(candidates)
    split_targets = candidates[:args.split_half_samples]

    fold_targets = [pid for pid in sorted(vocs_for) if vocs_for[pid].size >= 2]
    rng.shuffle(fold_targets)
    fold_targets = fold_targets[:args.fold_samples]

    split_half_r = []
    fold_r = []

    for fold_no, path in enumerate(fold_paths, start=1):
        model = load_model(path, arch, p_dim, l_dim, device)
        started = time.time()
        for pid in split_targets:
            vocs = vocs_for[pid]
            order = rng.permutation(vocs.size)
            half = vocs.size // 2
            first = vocs[order[:half]]
            second = vocs[order[half:2 * half]]
            length = true_length(cache["protein_mask"][pid])
            a = profile_from_ligands(model, cache, device, pid, length, first, torch, true_length)
            b = profile_from_ligands(model, cache, device, pid, length, second, torch, true_length)
            r = pearson(a, b)
            if np.isfinite(r):
                split_half_r.append(r)
        for pid in fold_targets:
            length = true_length(cache["protein_mask"][pid])
            prof = profile_from_ligands(model, cache, device, pid, length, vocs_for[pid], torch, true_length)
            by_seed_protein[(pid, f"fold{fold_no}")] = prof
        log(f"  fold {fold_no}: split-half and fold profiles done in {fmt_duration(time.time() - started)}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # same seed, different fold
    per_protein = {}
    for (pid, key), prof in by_seed_protein.items():
        if isinstance(key, str) and key.startswith("fold"):
            per_protein.setdefault(pid, []).append(prof)
    target = set(fold_targets)
    for pid in sorted(per_protein):
        if pid not in target:
            continue
        vecs = per_protein[pid]
        for i, j in combinations(range(len(vecs)), 2):
            if vecs[i].shape != vecs[j].shape:
                continue
            r = pearson(vecs[i], vecs[j])
            if np.isfinite(r):
                fold_r.append(r)

    return {
        "run_dir": run_dir,
        "split_half_ligands": describe(split_half_r),
        "same_seed_different_fold": describe(fold_r),
    }


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def write_report(path, payload):
    lines = []
    lines.append("# Attention reproducibility diagnostics\n")
    lines.append(f"* input: `{payload['input_dir']}`")
    lines.append(f"* shards: {payload['n_shards']} ({payload['n_partial']} partial ignored)")
    lines.append(f"* proteins: {payload['n_proteins']}")
    lines.append(f"* seeds per protein: {payload['seed_counts']}")
    lines.append("")

    lines.append("## Summary of agreement levels\n")
    lines.append("| comparison | what varies | Pearson r (mean) |")
    lines.append("|---|---|---|")
    lv = payload["levels"]
    lines.append(f"| same checkpoint, split ligand halves | nothing but the ligand subsample | "
                 f"{lv.get('split_half_mean', float('nan')):+.4f} |")
    lines.append(f"| same seed, different fold checkpoint | training rows | "
                 f"{lv.get('same_seed_fold_mean', float('nan')):+.4f} |")
    lines.append(f"| different seed, different fold | training rows + init | "
                 f"{lv.get('across_seed_mean', float('nan')):+.4f} |")
    lines.append(f"| position-shuffled null | (no positional signal) | "
                 f"{lv.get('null_mean', float('nan')):+.4f} |")
    lines.append("")

    lines.append("## Split-half reliability (same checkpoint)\n")
    sh = payload.get("split_half_ligands")
    if sh:
        lines.append(f"{fmt_stats(sh)}\n")
        lines.append("Two disjoint halves of a protein's positive-ligand set, scored by the *same* "
                     "checkpoint. High values mean the ligand average has effectively converged and "
                     "any remaining scatter is not what limits cross-seed agreement.\n")
    else:
        lines.append("_not computed (run with `--split_half` and a GPU)._\n")

    lines.append("## Same seed, different fold\n")
    sf = payload.get("same_seed_different_fold")
    if sf:
        lines.append(f"{fmt_stats(sf)}\n")
        lines.append("Five checkpoints from the same run, each trained on a different 80% split. "
                     "This isolates the effect of the training rows from the effect of the "
                     "initialisation.\n")
    else:
        lines.append("_not computed (run with `--split_half` and a GPU)._\n")

    lines.append("## Across seeds\n")
    lines.append(f"{fmt_stats(payload['across_seed']['observed'])}\n")
    lines.append(f"Position-shuffled null: {fmt_stats(payload['across_seed']['null'])}\n")
    frac = payload["across_seed"]["fraction_above_null_p99"]
    if frac is not None and np.isfinite(frac):
        lines.append(f"Fraction of seed pairs above the null 99th percentile: {frac * 100:.2f}% "
                     f"(1% expected under the null).\n")
    lines.append("## Does coarser granularity help?\n")
    lines.append("| window (residues) | mean r | median r | p90 r |")
    lines.append("|---|---|---|---|")
    for width in sorted(payload["across_seed"]["windowed"]):
        st = payload["across_seed"]["windowed"][width]
        if st.get("n", 0) == 0:
            continue
        lines.append(f"| {width} | {st['mean']:+.4f} | {st['median']:+.4f} | {st['p90']:+.4f} |")
    lines.append("")

    lines.append("## How to read this\n")
    lines.append(payload["verdict"])
    lines.append("")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    log(f"wrote {path}")


def build_verdict(payload):
    acr = payload["across_seed"]["observed"]
    sh = payload.get("split_half_ligands")
    sf = payload.get("same_seed_different_fold")
    mean_across = acr.get("mean", float("nan"))

    parts = []
    if sh and sh.get("n", 0) and np.isfinite(sh["mean"]):
        if sh["mean"] > 0.9:
            parts.append(
                f"The ligand average is essentially converged: two disjoint halves of the positive-ligand "
                f"set give the same profile ({sh['mean']:+.3f}). Low agreement elsewhere is therefore "
                f"*not* caused by having sampled too few ligands per protein."
            )
        elif sh["mean"] > 0.5:
            parts.append(
                f"Split-half agreement is moderate ({sh['mean']:+.3f}); ligand subsampling contributes "
                f"noticeably to profile scatter, so proteins with few positive ligands carry more noise."
            )
        else:
            parts.append(
                f"Split-half agreement is low ({sh['mean']:+.3f}); a single protein's profile is dominated "
                f"by which ligands happened to be sampled, and should not be read as a converged estimate."
            )

    if sf and sf.get("n", 0) and np.isfinite(sf["mean"]):
        parts.append(
            f"Checkpoints from the same seed but different folds agree at r = {sf['mean']:+.3f}, so the "
            f"training rows alone already move the map substantially."
        )

    if np.isfinite(mean_across):
        if mean_across < 0.2:
            parts.append(
                f"Across independent runs agreement collapses to r = {mean_across:+.3f} "
                f"(r^2 = {mean_across ** 2:.3f}), i.e. the maps explain well under 1% of each other's "
                f"variance. Each checkpoint produces a plausible, internally consistent, sharply peaked "
                f"attribution, but different runs peak on *different residues*. Per-residue statements "
                f"such as 'residue X is important' are therefore properties of an individual checkpoint, "
                f"not of the protein-ligand interaction, and must not be reported as findings."
            )
        elif mean_across < 0.5:
            parts.append(
                f"Across independent runs agreement is weak (r = {mean_across:+.3f}, "
                f"r^2 = {mean_across ** 2:.3f}). Per-residue claims should be treated as unstable."
            )
        elif mean_across < 0.8:
            parts.append(
                f"Across independent runs agreement is moderate (r = {mean_across:+.3f}); the main features "
                f"recur but fine detail does not."
            )
        else:
            parts.append(
                f"Across independent runs agreement is strong (r = {mean_across:+.3f}); the maps are a "
                f"stable property of the trained model family."
            )

    frac = payload["across_seed"].get("fraction_above_null_p99")
    if frac is not None and np.isfinite(frac):
        if frac >= 0.5:
            parts.append(
                f"The positional signal is clearly real: {frac * 100:.1f}% of seed pairs beat the "
                f"position-shuffled null 99th percentile (1% expected), so what varies is *which* "
                f"positions, not whether there is any positional structure at all."
            )
        elif frac >= 0.2:
            parts.append(
                f"{frac * 100:.1f}% of seed pairs beat the position-shuffled null 99th percentile "
                f"(1% expected), so there is some shared positional structure, but most pairs are "
                f"indistinguishable from noise."
            )
        else:
            parts.append(
                f"Only {frac * 100:.1f}% of seed pairs beat the position-shuffled null 99th "
                f"percentile (1% expected), so the positional signal is weak but not literally "
                f"absent."
            )

    win = payload["across_seed"].get("windowed") or {}
    wide = [w for w in sorted(win) if w >= 20]
    if wide:
        best = max(wide, key=lambda w: win[w].get("mean", -9))
        stats = win[best]
        if stats.get("n", 0) and np.isfinite(stats.get("mean", float("nan"))):
            coarse_mean = stats["mean"]
            coarse_median = stats.get("median", float("nan"))
            if coarse_mean >= 0.4 or (np.isfinite(coarse_median) and coarse_median >= 0.5):
                parts.append(
                    f"Coarse-graining recovers a real signal: box-averaging over {best}-residue windows "
                    f"raises mean r to {coarse_mean:+.3f} (median {coarse_median:+.3f}, "
                    f"p90 {stats['p90']:+.3f}). The checkpoints do agree on *where* the emphasis sits at "
                    f"the level of tens of residues; it is the exact residue that is unstable. Report "
                    f"region-level statements, not residue indices."
                )
            elif coarse_mean >= 0.2:
                parts.append(
                    f"Coarse-graining helps but does not rescue the numbers: box-averaging over "
                    f"{best}-residue windows gives mean r = {coarse_mean:+.3f} "
                    f"(median {coarse_median:+.3f}). Even at that scale the maps are only loosely "
                    f"comparable, so region-level claims need their own error bars."
                )
            else:
                parts.append(
                    f"Coarse-graining barely helps: box-averaging over {best}-residue windows gives "
                    f"mean r = {coarse_mean:+.3f}, so the disagreement is not a sub-residue "
                    f"off-by-a-few-positions artefact; the checkpoints genuinely emphasise different "
                    f"regions."
                )
    return " ".join(parts)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser():
    parser = argparse.ArgumentParser(
        description="Reproducibility diagnostics for extracted attention profiles.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input_dir", required=True,
                        help="directory of extracted .npz shards "
                             "(e.g. extracted_attention/sequence/ligand_cross_positive)")
    parser.add_argument("--out_dir", default=None,
                        help="where to write reproducibility.md/json (default: <input_dir>/reproducibility)")
    parser.add_argument("--windows", default="1,3,5,10,20,30,50",
                        help="comma separated box-averaging widths to test")
    parser.add_argument("--max_proteins", type=int, default=0,
                        help="only use the first N proteins (0 = all), for quick checks")
    parser.add_argument("--null_rng_seed", type=int, default=0,
                        help="RNG seed for the position-shuffling null")

    gpu = parser.add_argument_group("checkpoint diagnostics (needs GPU)")
    gpu.add_argument("--split_half", action="store_true",
                     help="also recompute profiles from checkpoints to measure split-half and "
                          "same-seed/different-fold reliability")
    gpu.add_argument("--runs_root", default=DEFAULT_RUNS_ROOT)
    gpu.add_argument("--split_half_seed", type=int, default=1,
                     help="which seed's run directory to load checkpoints from")
    gpu.add_argument("--split_half_run_suffix", default="",
                     help="exact suffix of the run directory name (default: auto-detect)")
    gpu.add_argument("--split_half_samples", type=int, default=40,
                     help="proteins with >=4 positive ligands used for the split-half test")
    gpu.add_argument("--fold_samples", type=int, default=40,
                     help="proteins with >=2 positive ligands used for the fold-agreement test")
    gpu.add_argument("--split_half_rng_seed", type=int, default=0)
    gpu.add_argument("--feature_cache", default=DEFAULT_FEATURE_CACHE)
    gpu.add_argument("--dataset_path", default=DEFAULT_DATASET)
    gpu.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    gpu.add_argument("--gpu", type=int, default=0)
    gpu.add_argument("--gpu_fraction", type=float, default=0.3)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    windows = [int(w) for w in str(args.windows).split(",") if str(w).strip()]
    if not windows:
        windows = [1]
    if 1 not in windows:
        windows = [1] + windows

    by_protein, by_seed_protein, n_shards, n_partial = load_shards(args.input_dir)
    if args.max_proteins and args.max_proteins > 0:
        keep = sorted(by_protein)[:args.max_proteins]
        by_protein = {pid: by_protein[pid] for pid in keep}
        log(f"restricted to {len(by_protein)} proteins")

    seed_counts = {}
    for pid, profiles in by_protein.items():
        seed_counts[len(profiles)] = seed_counts.get(len(profiles), 0) + 1
    seed_counts = dict(sorted(seed_counts.items()))

    started = time.time()
    log("computing across-seed agreement, null baseline and windowed agreement ...")
    across = across_seed_diagnostics(by_protein, windows, seed_for_null=args.null_rng_seed)
    log(f"  {fmt_duration(time.time() - started)}")

    payload = {
        "input_dir": args.input_dir,
        "n_shards": n_shards,
        "n_partial": n_partial,
        "n_proteins": len(by_protein),
        "seed_counts": seed_counts,
        "across_seed": across,
        "levels": {"across_seed_mean": across["observed"].get("mean"),
                   "null_mean": across["null"].get("mean")},
    }

    if args.split_half:
        if args.device == "auto" and not _cuda_available():
            log("CUDA unavailable, falling back to CPU for checkpoint diagnostics (slow)")
            args.device = "cpu"
        log("running checkpoint diagnostics ...")
        started = time.time()
        ckpt = checkpoint_diagnostics(args, by_seed_protein)
        payload["run_dir"] = ckpt["run_dir"]
        payload["split_half_ligands"] = ckpt["split_half_ligands"]
        payload["same_seed_different_fold"] = ckpt["same_seed_different_fold"]
        payload["levels"]["split_half_mean"] = ckpt["split_half_ligands"].get("mean")
        payload["levels"]["same_seed_fold_mean"] = ckpt["same_seed_different_fold"].get("mean")
        log(f"  {fmt_duration(time.time() - started)}")

    payload["verdict"] = build_verdict(payload)

    out_dir = args.out_dir or os.path.join(args.input_dir, "reproducibility")
    os.makedirs(out_dir, exist_ok=True)
    write_report(os.path.join(out_dir, "reproducibility.md"), payload)
    json_path = os.path.join(out_dir, "reproducibility.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=_json_default)
    log(f"wrote {json_path}")

    log("level summary:")
    for key, value in payload["levels"].items():
        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            log(f"  {key}: (not computed)")
        else:
            log(f"  {key}: {value:+.4f}")
    return 0


def _cuda_available():
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _json_default(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


if __name__ == "__main__":
    sys.exit(main())
