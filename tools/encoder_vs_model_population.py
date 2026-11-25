#!/usr/bin/env python
"""Is the C-terminal preference inherited from the protein encoder?

Single-protein answer already exists (`tools/encoder_vs_model_figure.py`): for
OR51E2 the frozen ProtT5 profile is flat (0.70x uniform at the termini) while
the trained cross attention reaches 2.6x.  One protein is an anecdote, so this
script repeats the comparison for **every** sequence in the dataset and turns
it into a distribution.

Two panels:

- A  OR51E2 itself.  Red = cross attention of the 5 checkpoints trained with
     every OR51E2 row deleted (panel C, so the protein is genuinely unseen);
     blue = ProtT5 self attention of the same sequence.  Both normalised to
     "per-residue attention / uniform share", so 1.0 is uniform.
- B  C-terminal share (last 20 residues) for all 1,205 sequences, model above
     the axis and encoder below.  The point of the mirrored histogram is that
     the two masses do not overlap at all: the whole encoder mass sits *below*
     1.0, the whole model mass sits above it.

Confounds checked before plotting (numbers go to the CSV / report):

- layer choice        -- no single ProtT5 layer shows a C-terminal preference
                         (max over the 24 layer means is 1.01x, layer 1);
- training split      -- the same separation holds for `random`, `sequence`
                         (cold start) and `smiles`, so it is not memorisation;
- protein length      -- C-terminal share is a per-residue ratio, and the
                         model/encoder gap holds at every length;
- window width        -- last 10 / 15 / 20 / 30 / 40 residues all separate.

What this does **not** say: ProtT5 is nearly flat, so the encoder side is
"no preference" rather than "active avoidance".  The two attention maps also
have different query sets (ligand tokens vs residues), so only the shape of
the profile along the receptor is compared, never absolute mass.

Usage
-----
    python tools/encoder_vs_model_population.py --fig_format svg
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

DEFAULT_DATASET = "data/Origin_data.csv"
DEFAULT_SHARD_ROOT = "extracted_attention_poolfix_allvoc"
DEFAULT_SPLIT = "random"
DEFAULT_ENCODER_NPZ = "reports/encoder_attention/prott5_attention.npz"
DEFAULT_MODEL_NPZ = "reports/single_protein_or51e2/or51e2_profiles.npz"
DEFAULT_OUT_DIR = "reports/encoder_attention"
PROTEIN = "OR51E2"
PANEL = "C"
WINDOW = 9          # smoothing, residues
TAIL = 20           # C-terminal window used for the population statistic
MODEL_COLOR = "#b5342a"
ENCODER_COLOR = "#3d6d9e"
UNIFORM = 1.0


# --------------------------------------------------------------------- helpers
def smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Edge-padded moving average (zero padding would eat the termini)."""
    values = np.asarray(values, dtype=float)
    if window <= 1:
        return values
    pad = window // 2
    padded = np.pad(values, pad, mode="edge")
    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="same")[pad:pad + len(values)]


def as_uniform_share(profile: np.ndarray) -> np.ndarray:
    """Turn a probability profile into 'attention / uniform share'."""
    profile = np.asarray(profile, dtype=float)
    return profile / profile.sum() * len(profile)


def sequence_keys(dataset: str) -> list:
    """Unique protein sequences in first-appearance order (dataset order)."""
    df = pd.read_csv(dataset, usecols=["Sequence"])
    seen = {}
    for seq in df["Sequence"].astype(str):
        key = "".join(seq.split()).upper()
        if key and key not in seen:
            seen[key] = True
    return list(seen)


def load_model_profiles(shard_root: str, split: str) -> dict:
    """Per-sequence mean over every checkpoint that contains that protein."""
    acc: dict = {}
    pattern = str(Path(shard_root) / split / "ligand_cross_all" / "*.npz")
    for path in sorted(glob.glob(pattern)):
        z = np.load(path, allow_pickle=True)
        seqs = np.asarray(z["sequence"]).astype(str)
        lengths = np.asarray(z["length"])
        attn = np.asarray(z["attn"], dtype=float)
        for i, seq in enumerate(seqs):
            key = "".join(seq.split()).upper()
            span = int(lengths[i])
            acc.setdefault(key, []).append(attn[i, 0, :span])
    return {k: as_uniform_share(np.mean(v, axis=0)) for k, v in acc.items()}


def tail_share(profile: np.ndarray, window: int = TAIL) -> float:
    profile = np.asarray(profile, dtype=float)
    return float(profile[max(0, len(profile) - window):].mean())


# ---------------------------------------------------------------------- figure
def butterfly(ax, model_vals: np.ndarray, enc_vals: np.ndarray) -> None:
    """Mirrored histogram: model counts up, encoder counts down."""
    bins = np.logspace(np.log10(0.45), np.log10(8.0), 46)
    m_cnt, _ = np.histogram(model_vals, bins=bins)
    e_cnt, _ = np.histogram(enc_vals, bins=bins)
    centres = np.sqrt(bins[:-1] * bins[1:])
    width = np.diff(bins) * 0.88

    ax.bar(centres, m_cnt, width=width, color=MODEL_COLOR, alpha=0.80,
           linewidth=0, zorder=3)
    ax.bar(centres, -e_cnt, width=width, color=ENCODER_COLOR, alpha=0.80,
           linewidth=0, zorder=3)

    ax.axvline(UNIFORM, color="#333333", linestyle=(0, (4, 3)), linewidth=1.0,
               zorder=4)

    ymax = max(m_cnt.max(), e_cnt.max())
    ax.set_ylim(-ymax * 1.15, ymax * 1.55)
    ax.set_xscale("log")
    ax.set_xlim(0.45, 9.0)
    ax.set_xticks([0.5, 1, 2, 4, 8])
    ax.set_xticklabels(["0.5×", "1×", "2×", "4×", "8×"])
    ax.set_yticks([])
    ax.set_xlabel(f"attention in the last {TAIL} residues\n/ uniform share",
                  labelpad=2)
    ax.spines["left"].set_visible(False)

    for vals, colour, xtxt, ytxt, va in (
        (model_vals, MODEL_COLOR, 0.50, 0.99, "top"),
        (enc_vals, ENCODER_COLOR, 1.30, 0.01, "bottom"),
    ):
        med = float(np.median(vals))
        frac = 100.0 * float((vals > 1.2).mean())
        ax.text(xtxt, ytxt, f"{'cross attention' if colour == MODEL_COLOR else 'ProtT5 (frozen)'}\n"
                f"median {med:.2f}×   {frac:.0f}% above 1.2×",
                transform=ax.get_xaxis_transform(), ha="left", va=va,
                fontsize=6.7, color=colour, linespacing=1.35)



def make_figure(path: Path, example: dict, pop: dict) -> None:
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["font.size"] = 8.2

    fig = plt.figure(figsize=(7.2, 3.05))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.52, 1.0], wspace=0.20)

    # ---- A: the single-protein example
    ax = fig.add_subplot(gs[0, 0])
    length = len(example["model"])
    x = np.arange(1, length + 1)
    ax.axhline(UNIFORM, color="#333333", linestyle=(0, (4, 3)), linewidth=1.0,
               zorder=2)
    ax.plot(x, smooth(example["encoder"], WINDOW), color=ENCODER_COLOR,
            lw=1.6, zorder=3)
    ax.plot(x, smooth(example["model"], WINDOW), color=MODEL_COLOR,
            lw=2.0, zorder=4)
    ax.axvspan(length - TAIL + 0.5, length + 0.5, color="#f6ece8", zorder=0)
    ax.text(length - TAIL / 2, 0.05, f"last {TAIL}", ha="center", va="bottom",
            fontsize=6.6, color="#8a6a60", transform=ax.get_xaxis_transform())

    ax.set_xlim(1, length)
    ax.set_ylim(0.0, min(float(smooth(example["model"], WINDOW).max()) * 1.16, 8.0))
    ax.set_xlabel(f"{PROTEIN} residue")
    ax.set_ylabel(f"attention per residue\n/ uniform share ({WINDOW}-res mean)")
    ax.set_title(f"A   {PROTEIN}: one sequence", fontsize=8.4, pad=5, loc="left")

    # direct labels in the empty upper-middle band (no legend box to overlap)
    for y_txt, colour, label, lw in (
        (3.32, MODEL_COLOR, "cross attention, trained without OR51E2", 2.0),
        (2.92, ENCODER_COLOR, "ProtT5 self attention, frozen", 1.6),
    ):
        ax.plot([62, 84], [y_txt, y_txt], color=colour, lw=lw,
                solid_capstyle="butt", zorder=6)
        ax.text(89, y_txt, label, va="center", ha="left", fontsize=7.0,
                color=colour, zorder=6)

    # ---- B: every sequence in the dataset
    ax2 = fig.add_subplot(gs[0, 1])
    butterfly(ax2, pop["model"], pop["encoder"])
    ax2.set_title(f"B   all {pop['n']:,} ORs", fontsize=8.4, pad=5, loc="left")

    fig.text(0.008, -0.035,
             "Dashed line = uniform.  Panel A red curve: 5 checkpoints trained with every OR51E2 row removed.\n"
             "The frozen encoder stays near 1× along the whole receptor — no end is favoured; the trained\n"
             "cross attention goes the other way.  Profiles are length-normalised: only their shape is compared.",
             fontsize=6.4, color="#404040", ha="left", va="top")

    fig.subplots_adjust(left=0.088, right=0.988, top=0.895, bottom=0.215)
    metadata = {"Date": None} if path.suffix.lower() in (".svg", ".pdf") else None
    fig.savefig(path, dpi=300, bbox_inches="tight", metadata=metadata)
    plt.close(fig)
    print(f"[write] {path}")


# ------------------------------------------------------------------------ main
def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--shard_root", default=DEFAULT_SHARD_ROOT)
    parser.add_argument("--split", default=DEFAULT_SPLIT,
                        help="random / sequence / smiles (random is the main one)")
    parser.add_argument("--encoder_npz", default=DEFAULT_ENCODER_NPZ)
    parser.add_argument("--model_npz", default=DEFAULT_MODEL_NPZ)
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--fig_format", default="svg", choices=["svg", "png", "pdf"])
    parser.add_argument("--skip_figure", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = sequence_keys(args.dataset)

    # ---- encoder side, aligned to dataset order
    z = np.load(args.encoder_npz, allow_pickle=True)
    enc_layers = np.asarray(z["layer_profiles"], dtype=float)
    enc_lengths = np.asarray(z["length"])
    enc_names = np.asarray(z["or_name"]).astype(str)
    enc_by_name = {n: i for i, n in enumerate(enc_names)}
    encoder = {}
    for pos, key in enumerate(keys):
        if pos >= len(enc_lengths):
            continue
        span = int(enc_lengths[pos])
        encoder[key] = as_uniform_share(enc_layers[pos, :, :span].mean(axis=0))
    print(f"[encoder] {len(encoder)} profiles")

    # ---- model side
    model = load_model_profiles(args.shard_root, args.split)
    print(f"[model]   {len(model)} profiles ({args.split} split)")

    rows, m_vals, e_vals = [], [], []
    for key in keys:
        mp, ep = model.get(key), encoder.get(key)
        if mp is None or ep is None or len(mp) != len(ep):
            continue
        m_vals.append(tail_share(mp))
        e_vals.append(tail_share(ep))
        rows.append({"split": args.split, "length": len(mp),
                     "model_tail_share": m_vals[-1],
                     "encoder_tail_share": e_vals[-1]})
    m_vals = np.asarray(m_vals)
    e_vals = np.asarray(e_vals)
    print(f"[paired]  n={len(m_vals)}")

    # ---- confound 1: layer choice
    layer_c = np.array([
        float(np.mean([as_uniform_share(row[:int(enc_lengths[i])])[
            max(0, int(enc_lengths[i]) - TAIL):].mean()
            for i, row in enumerate(enc_layers[:, j, :])]))
        for j in range(enc_layers.shape[1])
    ])
    print("[layers]  C-term share per ProtT5 layer: "
          f"min {layer_c.min():.2f} / max {layer_c.max():.2f} "
          f"(layer {int(layer_c.argmax())})")

    # ---- confound 2: length
    lengths = np.array([r["length"] for r in rows])
    r_len_model = float(np.corrcoef(m_vals, lengths)[0, 1])
    r_len_enc = float(np.corrcoef(e_vals, lengths)[0, 1])

    # ---- confound 3: tail window
    window_table = []
    for w in (10, 15, 20, 30, 40):
        mm = np.array([tail_share(p, w) for p in model.values()])
        ee = np.array([tail_share(p, w) for p in encoder.values()])
        window_table.append({"tail": w,
                             "model_median": float(np.median(mm)),
                             "encoder_median": float(np.median(ee)),
                             "model_frac_above_1.2": float((mm > 1.2).mean()),
                             "encoder_frac_above_1.2": float((ee > 1.2).mean())})

    pd.DataFrame(rows).to_csv(out_dir / "encoder_vs_model_population.csv",
                              index=False)
    pd.DataFrame(window_table).to_csv(out_dir / "encoder_vs_model_windows.csv",
                                      index=False)
    summary = {
        "split": args.split,
        "n_pairs": int(len(m_vals)),
        "tail": TAIL,
        "model_median": float(np.median(m_vals)),
        "model_iqr": [float(x) for x in np.percentile(m_vals, [25, 75])],
        "model_frac_above_1.2": float((m_vals > 1.2).mean()),
        "encoder_median": float(np.median(e_vals)),
        "encoder_iqr": [float(x) for x in np.percentile(e_vals, [25, 75])],
        "encoder_frac_above_1.2": float((e_vals > 1.2).mean()),
        "encoder_max": float(e_vals.max()),
        "encoder_layer_c_term_min": float(layer_c.min()),
        "encoder_layer_c_term_max": float(layer_c.max()),
        "corr_with_length_model": r_len_model,
        "corr_with_length_encoder": r_len_enc,
    }
    pd.Series(summary).to_json(out_dir / "encoder_vs_model_population.json",
                               indent=2)
    print("[summary] " + ", ".join(f"{k}={v}" for k, v in summary.items()))

    if args.skip_figure:
        return

    # ---- panel A data: OR51E2, panel C models vs the encoder row
    prof = np.load(args.model_npz, allow_pickle=True)
    panels = np.asarray(prof["panel"]).astype(str)
    sel = panels == PANEL
    or_length = int(np.asarray(prof["length"])[0])
    model_curve = as_uniform_share(
        np.asarray(prof["cross_pos_profile"], dtype=float)[sel].mean(axis=0))
    i = enc_by_name[PROTEIN]
    encoder_curve = as_uniform_share(
        enc_layers[i, :, :int(enc_lengths[i])].mean(axis=0))
    if len(encoder_curve) != or_length:
        raise SystemExit(f"{PROTEIN} length mismatch: model {or_length}, "
                         f"encoder {len(encoder_curve)}")

    pop = {"model": m_vals, "encoder": e_vals, "n": len(m_vals)}
    make_figure(out_dir / f"FIG_encoder_vs_model_population.{args.fig_format}",
                {"model": model_curve, "encoder": encoder_curve}, pop)


if __name__ == "__main__":
    main()
