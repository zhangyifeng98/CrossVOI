"""Build the OR51E2 reference frame used by the domain-annotation analysis.

Purpose
-------
Every OR in ``data/Origin_data.csv`` is star-aligned (pairwise, global,
BLOSUM62 + affine gaps) to the OR51E2 sequence.  The resulting per-residue
chain map lets us project any per-residue quantity of any OR (e.g. cross
attention) onto a single common axis: OR51E2 residue index 1..320.

This is the "middle aligned" convention: sequences are not aligned head to
head / tail to tail, they are all aligned to the same reference protein, so a
long N-terminal extension of one OR can no longer shift every downstream
transmembrane helix.

Domain boundaries
-----------------
Boundaries are defined on OR51E2 residue coordinates and anchored on OR
family conserved motifs + a Kyte-Doolittle hydrophobic-segment scan
(window 19, threshold 0.6), NOT on the column coordinates of
``data/OR51E2_alignment.csv`` (that header row is offset by ~44 columns
relative to its own sequence rows, see reports/reference_frame/REPORT.md).

    N-term  1-14     TM1   15-49    ICL1  50-58    TM2   59-79
    ECL1   80-96     TM3   97-123   ICL2 124-136   TM4  137-167
    ECL2  168-191    TM5  192-222   ICL3 223-239   TM6  240-259
    ECL3  260-271    TM7  272-291   H8   292-305   C-term 306-320

Anchor checks (all pass):
    GNxxV (=GN, TM1 C-terminal end)        40-44   inside TM1
    MAYDRY (TM3 C-terminal end)           117-122  ends TM3
    KAFGT -> CVSH (TM6 N-terminal cap)    235-243  ICL3 -> TM6 boundary
    PMLNPFIY (=NPxxY, TM7 C-terminal end) 285-291  ends TM7

Outputs (in ``--out_dir``)
--------------------------
    domains.csv             order, domain, region type, start, end, length
    frame_map.npz           ref_seq, seqs (unique OR sequences), map (int16),
                            identity, n_mapped, n_unmapped
    alignment_identity.csv  per unique sequence: length, identity, mapped
    coverage.csv            per OR51E2 residue: n proteins / fraction
    summary.json            provenance + alignment parameters + QC numbers

Usage
-----
    python tools/build_or51e2_frame.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np

DEFAULT_DATASET = "data/Origin_data.csv"
DEFAULT_ALIGNMENT = "data/OR51E2_alignment.csv"
DEFAULT_OUT_DIR = "data/or51e2_reference_frame"
DEFAULT_IDENTITY_CACHE = ".cache/sequence_similarity_pairs.npz"

REFERENCE_LABEL = "OR51E2"

# Kyte-Doolittle hydropathy, used only for the QC report in this script.
KD = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

# (domain, region type, start, end) -- 1-based, inclusive, OR51E2 residue coords.
DOMAINS: List[Tuple[str, str, int, int]] = [
    ("N-term", "terminus", 1, 14),
    ("TM1", "tm", 15, 49),
    ("ICL1", "loop", 50, 58),
    ("TM2", "tm", 59, 79),
    ("ECL1", "loop", 80, 96),
    ("TM3", "tm", 97, 123),
    ("ICL2", "loop", 124, 136),
    ("TM4", "tm", 137, 167),
    ("ECL2", "loop", 168, 191),
    ("TM5", "tm", 192, 222),
    ("ICL3", "loop", 223, 239),
    ("TM6", "tm", 240, 259),
    ("ECL3", "loop", 260, 271),
    ("TM7", "tm", 272, 291),
    ("H8", "terminus", 292, 305),
    ("C-term", "terminus", 306, 320),
]

MOTIF_ANCHORS = [
    ("GNxxV", 40, 44, "TM1"),
    ("MAYDRY", 117, 122, "TM3"),
    ("KAFGT->CVSH", 235, 243, "ICL3/TM6"),
    ("PMLNPFIY", 285, 291, "TM7"),
]


def log(message: str) -> None:
    print(f"[frame] {message}", flush=True)


# --------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------- #
def read_reference(alignment_path: str) -> str:
    """Return the OR51E2 sequence (gaps stripped) from the alignment export."""
    with open(alignment_path, newline="") as handle:
        rows = list(csv.reader(handle))
    for row in rows[1:]:
        if row and "o51e2" in row[0].lower():
            return "".join(ch for ch in row[1:] if ch.strip() and ch.strip() != "-").upper()
    raise SystemExit(f"no OR51E2 row found in {alignment_path}")


def read_unique_sequences(dataset_path: str) -> List[str]:
    """Unique OR sequences, sorted, with OR51E2 first."""
    seen: Dict[str, None] = {}
    with open(dataset_path, newline="") as handle:
        for row in csv.DictReader(handle):
            seq = (row.get("Sequence") or "").strip().upper()
            if seq:
                seen.setdefault(seq, None)
    return sorted(seen, key=lambda s: (s != REF_SEQ_HOLDER["seq"], s))


# filled in main(); kept as a module-level holder so sorting can put OR51E2 first
REF_SEQ_HOLDER: Dict[str, str] = {"seq": ""}


# --------------------------------------------------------------------------- #
# alignment
# --------------------------------------------------------------------------- #
def build_aligner():
    from Bio.Align import PairwiseAligner, substitution_matrices

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11.0
    aligner.extend_gap_score = -1.0
    return aligner


def align_to_reference(aligner, reference: str, query: str) -> Tuple[np.ndarray, int]:
    """Map each query residue to a 1-based reference residue index (0 = unmapped)."""
    mapping = np.zeros(len(query), dtype=np.int16)
    hits = aligner.align(reference, query)
    if len(hits) == 0:
        return mapping, 0
    alignment = hits[0]
    blocks_ref, blocks_query = alignment.aligned
    n_match = 0
    for (ref_start, ref_end), (qry_start, qry_end) in zip(blocks_ref, blocks_query):
        span = min(ref_end - ref_start, qry_end - qry_start)
        mapping[qry_start:qry_start + span] = np.arange(ref_start, ref_start + span) + 1
        n_match += span
    return mapping, n_match


# --------------------------------------------------------------------------- #
# QC helpers
# --------------------------------------------------------------------------- #
def domain_of(residue: int) -> str:
    for name, _, start, end in DOMAINS:
        if start <= residue <= end:
            return name
    return "unassigned"


def hydropathy_contrast(reference: str, domains: Sequence[Tuple[str, str, int, int]]) -> Dict[str, float]:
    """Mean KD of TM residues minus mean KD of loop residues (sanity check)."""
    hyd = np.array([KD.get(ch, 0.0) for ch in reference])
    tm = np.zeros(len(reference), dtype=bool)
    loop = np.zeros(len(reference), dtype=bool)
    for _, kind, start, end in domains:
        if kind == "tm":
            tm[start - 1:end] = True
        elif kind == "loop":
            loop[start - 1:end] = True
    return {
        "mean_kd_tm": float(hyd[tm].mean()),
        "mean_kd_loop": float(hyd[loop].mean()),
        "contrast": float(hyd[tm].mean() - hyd[loop].mean()),
        "n_tm": int(tm.sum()),
        "n_loop": int(loop.sum()),
    }


def load_identity_cache(path: str) -> Tuple[Dict[Tuple[str, str], float], str]:
    """Return (identity lookup, status message).

    ``.cache/sequence_similarity_pairs.npz`` stores raw pairwise alignment
    scores (``ii``/``jj``/``scores``) over integer sequence indices, not
    identities keyed by sequence, so it cannot be cross-checked here.  We
    report that instead of silently pretending the check ran.
    """
    if not os.path.exists(path):
        return {}, "identity cache not found; skipping cross-check"
    payload = np.load(path, allow_pickle=True)
    cache: Dict[Tuple[str, str], float] = {}
    if "seq_a" in payload and "seq_b" in payload and "identity" in payload:
        for a, b, value in zip(payload["seq_a"], payload["seq_b"], payload["identity"]):
            cache[(str(a), str(b))] = float(value)
            cache[(str(b), str(a))] = float(value)
        return cache, "identity cache loaded"
    keys = ",".join(sorted(payload.keys()))
    return {}, (f"cache {os.path.basename(path)} holds [{keys}] (integer-indexed "
                f"alignment scores), not sequence-keyed identities; skipped")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset_path", default=DEFAULT_DATASET)
    parser.add_argument("--alignment_path", default=DEFAULT_ALIGNMENT)
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--identity_cache", default=DEFAULT_IDENTITY_CACHE)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    reference = read_reference(args.alignment_path)
    REF_SEQ_HOLDER["seq"] = reference
    log(f"reference {REFERENCE_LABEL}: {len(reference)} aa")

    # ---- domain table + anchor QC -----------------------------------------
    covered = sum(end - start + 1 for _, _, start, end in DOMAINS)
    if covered != len(reference):
        raise SystemExit(f"domain table covers {covered} residues, reference has {len(reference)}")
    for position, (name, _, start, end) in enumerate(DOMAINS, start=1):
        if domain_of(start) != name or domain_of(end) != name:
            raise SystemExit(f"domain {name} overlaps its neighbour")

    with open(os.path.join(args.out_dir, "domains.csv"), "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["order", "domain", "region_type", "start_res", "end_res", "n_res"])
        for position, (name, kind, start, end) in enumerate(DOMAINS, start=1):
            writer.writerow([position, name, kind, start, end, end - start + 1])

    hyd_qc = hydropathy_contrast(reference, DOMAINS)
    log(f"hydropathy contrast TM - loop = {hyd_qc['contrast']:+.3f} "
        f"(TM {hyd_qc['mean_kd_tm']:+.2f} / loop {hyd_qc['mean_kd_loop']:+.2f})")

    anchors = []
    for motif, start, end, expected in MOTIF_ANCHORS:
        hit = reference[start - 1:end]
        anchors.append({
            "motif": motif,
            "residues": f"{start}-{end}",
            "sequence_found": hit,
            "expected_location": expected,
            "domains_spanning": sorted({domain_of(r) for r in range(start, end + 1)}),
        })
        log(f"anchor {motif:12s} {start:3d}-{end:3d} [{hit}] -> {domain_of(start)}..{domain_of(end)}  (expect {expected})")

    # ---- star alignment ----------------------------------------------------
    sequences = read_unique_sequences(args.dataset_path)
    if sequences[0] != reference:
        raise SystemExit("reference sequence not found among dataset sequences")
    log(f"star-aligning {len(sequences)} unique sequences to {REFERENCE_LABEL} "
        f"(global, BLOSUM62, gap -11/-1)")

    aligner = build_aligner()
    max_len = max(len(s) for s in sequences)
    chain_map = np.zeros((len(sequences), max_len), dtype=np.int16)
    identity = np.zeros(len(sequences), dtype=np.float32)
    n_mapped = np.zeros(len(sequences), dtype=np.int32)

    for index, query in enumerate(sequences):
        mapping, matches = align_to_reference(aligner, reference, query)
        chain_map[index, :len(query)] = mapping
        n_mapped[index] = int((mapping > 0).sum())
        identity[index] = matches / max(len(reference), len(query))
        if (index + 1) % 200 == 0:
            log(f"  aligned {index + 1}/{len(sequences)}")

    n_unmapped = np.array([len(s) for s in sequences], dtype=np.int32) - n_mapped
    log(f"aligned all; median identity {np.median(identity):.3f}, "
        f"min {identity.min():.3f}, max {identity.max():.3f}")

    # ---- cross-check against the pre-computed pairwise identity cache ------
    cache, cache_status = load_identity_cache(args.identity_cache)
    log(cache_status)
    cache_diffs = []
    if cache:
        for index, query in enumerate(sequences):
            cached = cache.get((query, reference))
            if cached is not None:
                cache_diffs.append(float(identity[index]) - cached)
        if cache_diffs:
            log(f"identity cross-check: n={len(cache_diffs)} "
                f"mean diff {np.mean(cache_diffs):+.4f} "
                f"max |diff| {np.max(np.abs(cache_diffs)):.4f}")

    # ---- coverage on the reference axis ------------------------------------
    coverage = np.zeros(len(reference), dtype=np.int32)
    for index in range(len(sequences)):
        coverage[chain_map[index, :len(sequences[index])][chain_map[index, :len(sequences[index])] > 0] - 1] += 1
    fraction = coverage / len(sequences)

    with open(os.path.join(args.out_dir, "coverage.csv"), "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ref_res", "ref_aa", "domain", "n_proteins", "fraction"])
        for residue in range(1, len(reference) + 1):
            writer.writerow([residue, reference[residue - 1], domain_of(residue),
                             int(coverage[residue - 1]), f"{fraction[residue - 1]:.6f}"])

    with open(os.path.join(args.out_dir, "alignment_identity.csv"), "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seq_index", "is_reference", "length", "identity_to_ref", "n_mapped", "n_unmapped"])
        for index, query in enumerate(sequences):
            writer.writerow([index, int(query == reference), len(query),
                             f"{identity[index]:.6f}", int(n_mapped[index]), int(n_unmapped[index])])

    np.savez_compressed(
        os.path.join(args.out_dir, "frame_map.npz"),
        ref_seq=np.array(reference),
        seqs=np.array(sequences),
        map=chain_map,
        identity=identity,
        n_mapped=n_mapped,
        n_unmapped=n_unmapped,
        lengths=np.array([len(s) for s in sequences], dtype=np.int32),
    )

    summary = {
        "reference": REFERENCE_LABEL,
        "reference_length": len(reference),
        "alignment": {
            "mode": "global",
            "substitution_matrix": "BLOSUM62",
            "open_gap_score": -11.0,
            "extend_gap_score": -1.0,
            "tool": "Bio.Align.PairwiseAligner",
            "convention": "star alignment to OR51E2 (middle aligned, not head/tail aligned)",
        },
        "n_sequences": len(sequences),
        "identity": {
            "median": float(np.median(identity)),
            "min": float(identity.min()),
            "max": float(identity.max()),
            "q05": float(np.quantile(identity, 0.05)),
        },
        "identity_crosscheck_vs_cache": {
            "n": len(cache_diffs),
            "mean_diff": float(np.mean(cache_diffs)) if cache_diffs else None,
            "max_abs_diff": float(np.max(np.abs(cache_diffs))) if cache_diffs else None,
        },
        "domains": [
            {"domain": name, "region_type": kind, "start": start, "end": end}
            for name, kind, start, end in DOMAINS
        ],
        "motif_anchors": anchors,
        "hydropathy_qc": hyd_qc,
        "coverage": {
            "min_fraction": float(fraction.min()),
            "median_fraction": float(np.median(fraction)),
            "residues_below_50pct": int((fraction < 0.5).sum()),
            "residues_below_80pct": int((fraction < 0.8).sum()),
            "lowest_residues": [
                {"res": int(r), "domain": domain_of(int(r)), "fraction": round(float(fraction[r - 1]), 4)}
                for r in np.argsort(fraction)[:10] + 1
            ],
        },
        "source_alignment_note": (
            "data/OR51E2_alignment.csv was inspected and found to have its domain "
            "header row offset by ~44 columns relative to its own sequence rows "
            "(OR51E2 GNxxV at column 40-44 but TM1 labelled at 64-93; shifting the "
            "labels by -44 raises the TM-vs-loop hydropathy contrast from +0.10 to "
            "+1.17). Domain boundaries used here are therefore built on OR51E2 "
            "residue coordinates and anchored on conserved motifs instead."
        ),
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)

    log(f"wrote {args.out_dir}/domains.csv, frame_map.npz, coverage.csv, "
        f"alignment_identity.csv, summary.json")
    log(f"coverage: min {fraction.min():.3f} median {np.median(fraction):.3f} "
        f"below50% {(fraction < 0.5).sum()} residues below80% {(fraction < 0.8).sum()}")


if __name__ == "__main__":
    main()
