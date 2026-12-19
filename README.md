# CrossVOI

**English** | [简体中文](README.zh-CN.md)

**A reproducible dry-lab framework for interpreting two-modality VOI prediction
models, with a protein–ligand cross-attention predictor as the reference model.**

The primary product is the **interpretability framework** — a reusable library
(`crossvoi/`) plus thin command-line tools (`tools/`) for asking *what a model
learned, where the information lives, and how much capacity it needs*. It covers
attention extraction, profile aggregation and reproducibility, region-level
statistics, representation/capacity measurements, information flow, behavioural
probes, occlusion attribution and uncertainty-aware evaluation.

The predictor is the **observed object**, kept as a working reference
implementation: a protein–ligand cross-attention classifier that predicts
whether an olfactory-receptor / volatile-organic-compound (OR–VOC) pair is
responsive. Protein sequences and ligand SMILES are encoded by pretrained
models, fused by parallel self- and cross-attention branches, and classified
from the pooled representation.

The two layers are independent: probes operate on a trained checkpoint (or a
directory of checkpoints) and the standard feature cache, and are written against
the shared `crossvoi` library so they can be adapted to other two-modality tasks.
The framework is usable today; generalisation gaps are tracked in
[`docs/REFACTOR_PLAN.md`](docs/REFACTOR_PLAN.md) and summarised in §7.9.
The module map, import rules and data flow are described in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## 1. What is in the box

### Prediction pipeline

| Capability | Entry point |
|---|---|
| Feature precomputation (protein + ligand, cached) | `data2feature.py` |
| Single train/test run with built-in splits | `train.py` |
| Cross-validation (built-in or external folds) | `train.py --cross_validation` |
| Multi-seed / multi-GPU batch execution | `run_batch_tasks.py` |
| Decision-threshold search on a validation fold | `search_threshold.py` |
| Load released checkpoints from HuggingFace Hub | `tools/hf_checkpoint.py`, `hf://` specs in `attention_extraction.py` |
| Publish local checkpoints to HuggingFace Hub | `tools/publish_checkpoints.py` |

### Interpretability framework

| Layer | Capability | Key entry points |
|---|---|---|
| Extraction | Self- and cross-attention, per residue / per token, single or multi-checkpoint | `extract_self_attention.py`, `extract_cross_attention.py`, `attention_extraction.py`, `tools/extract_multi_attention.py` |
| Aggregation | Shard → per-protein profiles, layer/head/VOC reductions | `tools/aggregate_attention.py` |
| Reproducibility | Ligand-sampling, split and seed variance; circular-shift null models | `tools/attention_reproducibility.py` |
| Regional statistics | Position-prior control, block means, scale curves, recurrence | `tools/regional_statistics.py` |
| Reference frames | Project any profile onto a common residue axis | `tools/reference_frame_profile.py` |
| Structure discovery | Unsupervised segment boundaries with shift/mismatch nulls | `tools/region_segmentation.py` |
| Representation | Effective rank, discriminative rank, layerwise probes, identity separability | `tools/effective_rank.py`, `tools/discriminative_rank.py`, `tools/linear_probe.py`, `tools/protein_cross_probe.py`, `tools/ligand_identity_simple.py` |
| Information flow | Layerwise mutual information, pathway-level activation patching | `tools/layerwise_information.py`, `tools/pathway_patching.py` |
| Capacity & complexity | AUROC → bits, label entropy, factorial designs, parameter grids | `tools/info_theory_probe.py`, `tools/factorial_interaction.py`, `tools/effective_rank.py` |
| Behaviour probes | Occlusion attribution, counterfactual substitution, ligand swap | `tools/occlusion_attribution.py`, `tools/attention_counterfactual.py`, `tools/ligand_swap_probe.py` |
| Cross-metric checks | Does attention agree with the model's actual dependence? | `tools/cross_metric_convergence.py`, `tools/occlusion_region_profile.py` |
| Evaluation | Cross-validation report with bootstrap CIs, paired ΔAUC, split audits | `tools/cv_report.py`, `tools/paired_auc_bootstrap.py`, `tools/split_stats.py` |
| Visualisation / export | Attention heatmaps, PDB B-factor painting | `tools/attention_analyzer.py`, `tools/apply_attention_to_pdb.py` |

A detailed per-script index is maintained in [`tools/README.md`](tools/README.md)
(Chinese: [`tools/README.zh-CN.md`](tools/README.zh-CN.md)).

---

## 2. Repository layout

```
project/
├── crossvoi/                     # importable framework library
│   ├── core/                     # data, model adapter, artifacts, schema, splits
│   ├── probes/                   # attention / representation / information / behaviour probes
│   ├── metrics/                  # rank, information, stats, bootstrap, nulls, scales
│   └── report/                   # CV report, figures, independent-test report
├── tools/                        # thin CLI wrappers (compatible command lines)
├── tests/                        # CPU-only unit and structural tests
├── models.py                     # reference cross-attention classifier
├── train.py                      # training / cross-validation
├── data2feature.py               # feature cache builder
├── utils.py                      # protein & ligand feature extractors
├── search_threshold.py           # decision-threshold search
├── run_batch_tasks.py            # multi-GPU grid launcher
├── attention_extraction.py       # shared attention-extraction core
├── extract_self_attention.py     # single-checkpoint self-attention CLI
├── extract_cross_attention.py    # single-checkpoint cross-attention CLI
├── extract_protein_features.py   # export cached protein features to CSV
├── docs/                         # design notes and conventions
└── examples/                     # runnable examples (see examples/README.md)
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the module map, import
rules and data flow.

**Data is not part of the repository.** Raw datasets, feature caches, pretrained
weights, generated splits, checkpoints, attention dumps, run directories and
training logs are all treated as external artefacts; see §8. The only exception
is the ~50 KB synthetic example under `examples/toy/`, which is committed so the
quick start runs on a fresh clone.

---

## 3. Installation

The framework is plain Python. A CUDA-capable GPU is strongly recommended for
feature extraction, training and probe scripts; the statistics and report tools
run on CPU.

```bash
git clone <repository-url>
cd project

conda create -n crossvoi python=3.9
conda activate crossvoi

pip install -r requirements.txt

# torch: requirements.txt pins a default build. For a specific CUDA version
# install it first, following https://pytorch.org/get-started/locally/
```

All commands below use `python`; substitute `python3` if that is what your
environment provides.

---

## 4. Data format

Training data is a CSV with at least these columns:

| Column | Meaning |
|---|---|
| `OR` | protein / receptor identifier (used as a display name) |
| `Sequence` | amino-acid sequence |
| `SMILES` | ligand SMILES (or SMARTS) string |
| `Responsive` | binary label (`0` / `1`) |
| `idx` | optional row index, required by external split files |

Features are deduplicated by `Sequence` and by `SMILES`, so repeated names are
harmless for training. For per-protein analyses the identifier should be unique;
if several `OR` names share a sequence, give them distinct names before running
the interpretability tools (mutation-aware renaming is a small preprocessing
step, not a requirement of the model).

External split files use two columns:

```csv
idx,dataset
0,train
1,train
2,test
3,val
```

`dataset` values are `train` / `test` for a hold-out split, or `train` / `val`
per fold for cross-validation.

---

## 5. Quick start

### 5.0 Full pipeline smoke test on synthetic data (no downloads, CPU)

The quickest way to see extraction → metrics → report end to end is the toy
demo, which trains two tiny sequence-CV models on committed synthetic data and
runs the whole analysis chain in about a minute:

```bash
python examples/toy/run_demo.py
```

It runs `train.py` (3-fold sequence CV, 2 seeds), `tools/extract_multi_attention.py`,
`tools/aggregate_attention.py`, `tools/attention_reproducibility.py` and
`tools/cv_report.py`, writing reports under `runs_toy_demo/`. No model
downloads, no GPU. Step-by-step commands for the same pipeline are in
[`examples/toy/README.md`](examples/toy/README.md).

### 5.1 Extract and cache features

```bash
python data2feature.py \
  --input_csv  data/dataset.csv \
  --output_path data/dataset_features.npz \
  --protein_model prot_t5 \
  --ligand_model chemberta2 \
  --protein_pooled false \
  --ligand_pooled false
```

Supported protein encoders: `prot_t5`, `esm2`, `prot_bert`.
Supported ligand encoders: `chemberta2`, `morgan`.

Non-pooled (residue / token level) features are required for attention analysis.
Once the cache exists, `train.py` reuses it unless
`--force_recompute_features` is passed.

### 5.2 Train a single model

```bash
python train.py \
  --dataset_path       data/dataset.csv \
  --feature_cache_path data/dataset_features.npz \
  --protein_model prot_t5 \
  --ligand_model  chemberta2 \
  --split_strategy random \
  --test_size 0.2 \
  --epochs 20 \
  --batch_size 32 \
  --seed 1 \
  --run_name demo_random \
  --gpu 0
```

### 5.3 Train with cross-validation

```bash
python train.py \
  --dataset_path       data/dataset.csv \
  --feature_cache_path data/dataset_features.npz \
  --split_strategy random \
  --cross_validation \
  --n_splits 5 \
  --epochs 20 \
  --batch_size 32 \
  --seed 1 \
  --run_name demo_cv \
  --gpu 0
```

Each CV run writes `fold_<k>.pt`, per-fold predictions, `folds.json`,
`oof_preds.csv`, `fold_metrics.csv` and `metrics.json` under
`runs/<run_name>_<timestamp>/`. `metrics.json` also stores the architecture
configuration, which the attention-extraction tools read back automatically.

### 5.4 Use external splits

```bash
# single hold-out
python train.py --split_strategy idx --idx_split_file splits/split01.csv ...

# cross-validation
python train.py --split_strategy idx --cross_validation \
  --idx_split_dir splits/ --idx_split_prefix split ...
```

### 5.5 Split strategies

| Strategy | Grouping | Use when |
|---|---|---|
| `random` | individual OR–VOC pairs, label-stratified | standard hold-out / CV estimate |
| `sequence` | protein sequence | no protein should appear on both sides |
| `smiles` | ligand SMILES | no ligand should appear on both sides |
| `idx` | external file | fully reproducible, pre-defined splits |

For stricter generalisation estimates, `tools/make_similarity_split.py` and
`tools/make_ligand_split.py` cluster near-identical proteins or ligands and
assign whole clusters to one split. See [`tools/README.md`](tools/README.md).

### 5.6 Use a released checkpoint (HuggingFace)

Trained checkpoints are distributed through a HuggingFace Hub *model*
repository rather than committed to git (see §8). Downloads are cached under
`models/hf/<owner>__<repo>/` by default; override with `--cache-root` or the
`CROSSVOI_HF_CACHE` environment variable.

```bash
# List the runs published in a repository
python tools/hf_checkpoint.py --repo-id <owner>/<repo> --list

# Fetch (and cache) one fold's checkpoint; prints the local run directory
python tools/hf_checkpoint.py --repo-id <owner>/<repo> \
  --run-name <run_name> --fold 1

# Single-checkpoint extraction accepts hf:// specs directly (fold 1 by default;
# pass --fold <k> to choose another fold)
python extract_cross_attention.py \
  --model hf://<owner>/<repo>/<run_name> --fold 1 \
  --feature_cache_path data/dataset_features.npz \
  --output extracted_attention_scores/protein_cross_attention_scores.csv

# Five-fold ensemble evaluation on an external test set
python tools/eval_independent_test.py \
  --run_dir hf://<owner>/<repo>/<run_name> \
  --features <test_features.npz> --csv <test.csv> --out_dir reports/independent_test

# Multi-fold / multi-run probes scan a whole Hub repository via --runs_root
python tools/extract_multi_attention.py \
  --runs_root hf://<owner>/<repo> --split random \
  --feature_cache <features.npz> --out_dir extracted_attention/random
```

The published layout is
`runs/<run_name>/{fold_*.pt,metrics.json,config.json,folds.json}` (plus
`oof_preds.csv` / `fold_metrics.csv` when published with
`--include-predictions`). A flat layout with `fold_*.pt` at the repository root
is also recognised. Every run directory contains all five CV fold checkpoints:
single-checkpoint tools default to `fold_1.pt` (`--fold` selects another),
while five-fold evaluation and multi-fold probes load every `fold_*.pt` and
require `folds.json` for fold ownership. Once fetched, the local run directory
can be passed to any tool exactly like a directory written by `train.py` (e.g.
`--model models/hf/.../runs/<run_name>`). Use `--local-files-only` to work
without contacting the Hub.

To publish local five-fold CV runs (requires `hf auth login` or `HF_TOKEN`):

```bash
# validate, assemble and generate the model card without uploading
python tools/publish_checkpoints.py \
  --repo-id <owner>/<repo> \
  --run-dir ../paper_revision/runs_poolfix/random_cv_seed1_20261026_205533 \
  --run-dir ../paper_revision/runs_poolfix/seqsim_t70_cv_seed1_20261028_193213 \
  --run-dir ../paper_revision/runs_poolfix/ligsim_t70_cv_seed1_20261028_193215 \
  --include-predictions --dry-run --staging-dir tmp/hf_staging_3splits

# upload
python tools/publish_checkpoints.py \
  --repo-id <owner>/<repo> \
  --run-dir ../paper_revision/runs_poolfix/random_cv_seed1_20261026_205533 \
  --run-dir ../paper_revision/runs_poolfix/seqsim_t70_cv_seed1_20261028_193213 \
  --run-dir ../paper_revision/runs_poolfix/ligsim_t70_cv_seed1_20261028_193215 \
  --include-predictions \
  --commit-message "Add seed-1 random / seqsim70 / ligsim70 five-fold checkpoints"
```

`folds.json` is uploaded by default (disable with `--no-folds-json`);
`--include-predictions` additionally uploads `oof_preds.csv`, `fold_metrics.csv`
and `fold_<k>_preds.csv` so `tools/cv_report.py` and the paired-AUC tools also
work against the Hub package. Each checkpoint is validated against the inferred
architecture before upload. The generated model card omits metric tables unless
`--include-metrics` is passed; supply your own card with `--model-card <file.md>`.

---

## 6. Training controls

Common options for `train.py`:

| Group | Options |
|---|---|
| Data / splitting | `--dataset_path`, `--feature_cache_path`, `--split_strategy`, `--test_size`, `--idx_split_file`, `--idx_split_dir`, `--idx_split_prefix`, `--cross_validation`, `--n_splits` |
| Optimisation | `--epochs`, `--patience`, `--batch_size`, `--lr`, `--pos_weight` |
| Loss | `--loss_type`, `--loss_gamma`, `--loss_alpha` |
| Architecture | `--hidden_dim`, `--protein_self_attn_layers`, `--ligand_self_attn_layers`, `--cross_attn_layers`, `--num_heads`, `--fc_hidden_dims`, `--dropout_rate`, `--max_protein_len`, `--max_ligand_len` |
| Runtime | `--seed`, `--gpu`, `--run_name`, `--output_dir`, `--tensorboard_dir` |

`--shuffle_labels` trains on permuted labels and is used as a negative control.

---

## 7. Interpretability framework

### 7.1 Design rules

The toolkit follows a small set of conventions that keep conclusions honest.
They apply to every script below.

1. **Attention magnitudes are not comparable across models.** The attention
   block is followed by a normalisation that absorbs the logit scale, so the
   softmax temperature is effectively free. Compare **rank structure** (Spearman
   correlation, top-k overlap, argmax location) across checkpoints, not entropy,
   Gini or absolute mass.
2. **Each protein is validated in exactly one fold.** Per-protein *cross-fold*
   reproducibility is therefore structurally impossible; use *cross-seed*
   estimates instead.
3. **Every regional claim needs two rows.** Report the raw profile and the
   position-prior-residualised profile. Otherwise a generic positional template
   can masquerade as residue-specific signal.
4. **Null models must be stated.** Block size, draw count and quantile rule all
   change the null width. Use the shared helpers in `regional_statistics.py`
   rather than re-implementing a null in each script.
5. **Separate "structure" from "information".** A high effective rank says the
   representation is spread out; it does not say the spread is predictive.
   Report variance-based and label-based quantities side by side.

### 7.2 Attention extraction

`attention_extraction.py` is the single implementation; the two root CLIs are
thin wrappers.

```bash
# protein self-attention from one checkpoint
python extract_self_attention.py --model runs/demo_cv_*/ --fold 1

# protein cross-attention (ligand → residue)
python extract_cross_attention.py --model runs/demo_cv_*/ --fold 1

# ligand-level attention
python extract_cross_attention.py --target ligand --model runs/demo_cv_*/
```

The shared options control the reduction:

| Option | Values | Meaning |
|---|---|---|
| `--aggregation` | `max`, `mean` | reduce the key axis |
| `--head_reduction` | `mean`, `max` | reduce attention heads |
| `--layer_reduction` | `mean`, `last` | reduce layers |

For multiple checkpoints and CV-aware extraction, use
`tools/extract_multi_attention.py`. It scores each protein only with the fold
model that did not train on it, writes one shard per `(seed, fold)`, and
supports:

- `protein_self`, `protein_cross`, `ligand_cross`, `ligand_self`;
- head/layer reductions, all-VOC aggregation and per-layer dumps;
- randomly initialised and shuffled-label control modes;
- batched extraction with resumable shards.

Key implementation facts to keep in mind when reading the outputs:

- For per-residue **OR importance**, use the `ligand_cross` direction
  (query = ligand tokens, key = protein residues) and average over the *true*
  ligand length. Averaging over a padded length would make the profile depend on
  the padding convention.
- Self-attention extraction still needs a ligand tensor to satisfy the forward
  signature; a one-entry placeholder is mathematically safe because the
  self-attention keys and values depend only on the protein side.
- Only the true (mask-derived) length of each sequence is meaningful; padded
  positions are removed before aggregation.

### 7.3 Aggregation and reproducibility

- `tools/aggregate_attention.py` turns per-fold shards into per-protein
  profiles, with configurable layer / head / VOC reductions.
- `tools/attention_reproducibility.py` separates three variance sources:
  ligand-sampling noise (split the positive ligand set in half), training-split
  noise (different folds, same seed), and seed noise. It also provides a
  circular-shift null that preserves the profile's autocorrelation.

### 7.4 Regional statistics

`tools/regional_statistics.py` is the reusable statistics core. It provides:

- `pearson`, `spearman`;
- `block_mean(..., mode="floor" | "ceil")`;
- `circular_shift`;
- `relative_position_hist`;
- `position_prior_control` — divide a profile by the model-level positional
  prior to obtain a residual profile;
- `scale_scan` and `summarize_scan` — window-size curves;
- `spearman_brown` and `consensus_diagnostics` — reliability corrections;
- `load_attention`, `load_attention_layers`, `make_figure`.

The module carries a `--selftest` mode; run it after changing any statistic.

Related tools:

- `tools/region_segmentation.py` — unsupervised segment discovery with shift and
  mismatch nulls;
- `tools/reference_frame_profile.py` — project profiles onto a common residue
  axis, with per-residue coverage reported.

### 7.5 Representation and capacity

| Question | Tool |
|---|---|
| How many dimensions does the readout actually use? | `tools/effective_rank.py` (variance participation ratio) |
| How many directions carry label information? | `tools/discriminative_rank.py` (`d_eff` vs `d_disc`, with a null) |
| At which layer is ligand identity linearly decodable? | `tools/linear_probe.py` |
| Do the cross-attention directions encode ligand identity? | `tools/protein_cross_probe.py` (structure / weights / contribution) |
| Can identity be read from attention fingerprints? | `tools/ligand_identity_simple.py` |
| How many bits does the model carry? | `tools/info_theory_probe.py` (AUROC → bits, label entropy) |
| Is capacity or representation the limiting factor? | `tools/factorial_interaction.py` (capacity-matched 2×2) |
| Where do label bits enter and leave? | `tools/layerwise_information.py` |
| Which internal pathway carries the signal? | `tools/pathway_patching.py` |

`discriminative_rank.py` and `layerwise_information.py` both require a null
baseline: a variance participation ratio is always large, and binned mutual
information is positively biased. Use the built-in null repetitions and report
the corrected value.

### 7.6 Behaviour probes and attribution

- `tools/occlusion_attribution.py` — slide a window over residues, measure the
  change in output, and write per-residue effect profiles.
- `tools/occlusion_region_profile.py` — test whether occlusion effects are
  consistent at the region level without recomputing occlusion.
- `tools/cross_metric_convergence.py` — compare attention with occlusion; the
  two are computed by independent mechanisms, so agreement is evidence that
  attention points at positions the model actually uses.
- `tools/attention_counterfactual.py` — substitute the ligand or the protein
  while holding the other side fixed, then test whether the attention profile
  changes as it should.
- `tools/ligand_swap_probe.py` — swap ligands within a protein and measure the
  change in predicted probability, separating "attention does not read the
  ligand" from "the model does not use the ligand".

### 7.7 Evaluation and reporting

- `tools/cv_report.py` — rebuilds all metrics from `oof_preds.csv` and attaches
  percentile bootstrap confidence intervals. It supports per-sample, per-group
  and per-fold resampling, and can pool seeds. Group resampling (by protein or
  ligand) is the honest choice for grouped splits.
- `tools/paired_auc_bootstrap.py` — paired, fold-stratified ΔAUC between
  configurations.
- `tools/split_stats.py` — per-fold statistics and cross-fold leakage audits.
- `tools/performance_figures.py` — summary tables and ROC/PR curves.

### 7.8 Visualisation and export

- `tools/attention_analyzer.py` — heatmaps and per-protein aggregation from a
  pickle dump.
- `tools/apply_attention_to_pdb.py` — write a per-residue score into a PDB
  B-factor column for structure viewers.
- `tools/reference_frame_profile.py` provides the alignment machinery needed to
  compare profiles across receptors of different lengths.

### 7.9 Current limitations and roadmap

The framework is usable today for the capabilities listed above: shared
statistics and probe implementations live under `crossvoi/`, the `tools/` scripts
are thin compatible CLIs, outputs follow versioned schemas, and CPU tests cover
the core, metrics, import structure and a toy end-to-end pipeline (`tests/`).
Access to the concrete root-level implementation is funnelled through two small
bridges (`crossvoi/core/model.py` for the model class and checkpoint loading,
`crossvoi/core/encoders.py` for feature extractors); no probe imports the legacy
`models.py` / `utils.py` modules directly.  GitHub Actions runs the CPU tests on
every push and pull request.

The following generalisation work remains and is tracked in
[`docs/REFACTOR_PLAN.md`](docs/REFACTOR_PLAN.md):

- an arbitrary reference axis instead of a configurable default;
- a run registry / manifest instead of directory-name globs;
- every probe using the shared null-model and bootstrap implementations;
- a unified report template and machine-checkable report lints;
- modality-A/B abstraction for tasks other than protein × ligand.

Until these land, scripts that touch a reference axis or a project-specific
directory keep those choices as explicit CLI arguments.

---

## 8. Data and artefact policy

This repository ships **code and documentation only**. The following are
intentionally excluded and must be generated or mounted locally:

| Artefact | How to obtain it |
|---|---|
| Raw dataset CSV | provide your own file matching §4 |
| Feature cache (`*.npz`) | `data2feature.py` |
| Pretrained encoders | `tools/download_models.py` (downloads into `feature_models/`) |
| Split files | `train.py` (built-in splits) or `tools/make_similarity_split.py` / `tools/make_ligand_split.py` |
| Similarity-pair cache | created automatically by the split builders under `.cache/` |
| Checkpoints and run directories | `train.py`, or a released Hub repository via `tools/hf_checkpoint.py` |
| Model card and Hub package | `tools/publish_checkpoints.py` |
| Attention shards | `tools/extract_multi_attention.py` |
| Reports and figures | re-run the corresponding tools |

Local artefacts are kept outside the package tree (in the development layout,
they live under the repository-root `local_artifacts/` directory). Downloaded
Hub checkpoints default to `models/hf/`. A `.gitignore` is provided so that
caches, checkpoints, logs and generated splits cannot be committed accidentally.

Trained checkpoints are shared through a HuggingFace Hub model repository,
never through git. `tools/hf_checkpoint.py` fetches a run directory (or
resolves an `hf://<owner>/<repo>[/<run_name>]` spec) into the local cache and
provides `resolve_run_dir` / `resolve_runs_root` / `fold_checkpoints` helpers;
`tools/publish_checkpoints.py` validates and uploads local run directories
together with `config.json`, the original `metrics.json`, `folds.json` and
(optionally, via `--include-predictions`) OOF prediction CSVs plus a model
card. The evaluation and multi-fold probe tools accept `hf://` specs directly
for `--run_dir` and `--runs_root`.

---

## 9. Reproducibility checklist

1. Download the encoders once with `tools/download_models.py`.
2. Verify the feature extractors with `tools/test_feature_calls.py`.
3. Build the feature cache with `data2feature.py`.
4. Choose a split strategy and, for group-safe estimates, generate clustered
   splits before training.
5. Keep the seed fixed across the training, extraction and evaluation steps.
6. Summarise CV runs with `tools/cv_report.py`, including grouped bootstrap when
   the split is grouped.
7. Run `tools/regional_statistics.py --selftest` after changing any statistical
   helper.

---

## 10. Licence and third-party components

This package is released under the MIT licence; see [`LICENSE`](LICENSE). The
pretrained encoders used by `utils.py` are downloaded from their upstream
repositories at first use and remain subject to their own licences; nothing is
redistributed here except the loader code that fetches them. Check each upstream
licence (ProtT5, ESM-2, ProtBERT, ChemBERTa-2, MolFormer, Morgan/RDKit) before
using the corresponding features.
