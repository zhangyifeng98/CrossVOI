# `tools/` — analysis and diagnostics index

This directory contains the model-agnostic analysis layer that sits on top of a
trained CrossVOI checkpoint (or a directory of checkpoints). Nothing here is
imported by `train.py`; the tools are run manually.

Every tool takes its input and output paths as CLI arguments. Defaults, where
present, point at the development layout and should be overridden when using the
framework on a new dataset. Generated files are never written back into the
source tree by the tools themselves.

---

## 0. Conventions

| Item | Convention |
|---|---|
| Python | use the project environment (`python` / `python3` from the environment in which the model was trained) |
| Device | attention/probe tools need a GPU; statistics and report tools run on CPU |
| Checkpoints | a run directory containing `fold_<k>.pt`, a checkpoint file, or an `hf://<owner>/<repo>[/<run_name>]` spec (resolved by `hf_checkpoint.py`) |
| Architecture config | read from the run's `metrics.json`; override with `--arch` only when it is missing |
| True sequence length | always mask-derived; never use the padded tensor length |
| Attention reductions | state the layer / head / key-axis reduction explicitly in any report |

### Analysis rules

1. **Attention magnitudes are not comparable across models.** A normalisation
   layer absorbs the logit scale, so the softmax temperature is free across
   checkpoints. Compare rank structure (Spearman, top-k overlap, argmax
   location), not entropy, Gini or absolute mass.
2. **Each protein is validated in exactly one fold.** Per-protein cross-fold
   reproducibility is structurally impossible; use cross-seed estimates.
3. **Every regional claim needs two rows.** Show both the raw profile and the
   position-prior-residualised profile.

Additional discipline for probes and null models:

- state the block size, draw count and quantile rule;
- use a null baseline for variance-based ranks and binned mutual information;
- do not treat "attention does not read X" as "the model does not use X" —
  measure the prediction layer separately.

---

## 1. Feature and split preparation

| Script | Purpose | Device |
|---|---|---|
| `download_models.py` | download the pretrained protein / ligand encoders into `feature_models/` | CPU |
| `test_feature_calls.py` | smoke-test every feature extractor in `utils.py` on one sample | CPU/GPU |
| `build_onehot_features.py` | build a one-hot protein feature cache (ligand encoder unchanged) | CPU |
| `build_aacomp_features.py` | build an amino-acid-composition protein feature cache | CPU |
| `make_similarity_split.py` | sequence-similarity-clustered `idx,dataset` split files | CPU |
| `make_ligand_split.py` | ligand-similarity-clustered `idx,dataset` split files | CPU |
| `folds_json_to_idx_csv.py` | convert a run's `folds.json` into external split CSVs | CPU |
| `split_stats.py` | per-fold statistics and cross-fold leakage audit (read-only) | CPU |

`make_similarity_split.py` and `make_ligand_split.py` cache the pairwise
similarity matrix under `.cache/`. The cache is keyed by a fingerprint of the
unique sequence or ligand set, so it is rejected rather than silently reused
when the data changes.

---

## 2. Attention extraction and aggregation

| Script | Purpose | Device |
|---|---|---|
| `extract_multi_attention.py` | per-residue attention for every unique protein across all CV checkpoints, one shard per `(seed, fold)` | GPU |
| `aggregate_attention.py` | turn shards into per-protein profiles | CPU |
| `attention_reproducibility.py` | ligand-sampling, split and seed variance; circular-shift null | CPU (+ GPU optional) |
| `attention_stability_aligned.py` | cross-seed agreement measured on a common reference axis | CPU |
| `attention_analyzer.py` | heatmaps and per-protein aggregation from a pickle dump | CPU |
| `attention_overview.py` | cross-split overview; its default paths are development-specific — override them | CPU |

`extract_multi_attention.py` supports:

- `protein_self`, `protein_cross`, `ligand_cross`, `ligand_self`;
- head / layer reductions and per-layer dumps;
- all-VOC aggregation;
- randomly initialised and shuffled-label negative controls;
- resumable, batched extraction.

Implementation notes:

- Use `ligand_cross` (query = ligand tokens, key = protein residues) for
  per-residue OR importance; average over the true ligand length.
- Self-attention extraction passes a one-entry placeholder from the other
  modality only to satisfy the forward signature; the self-attention output does
  not depend on it.
- Remove padded positions before aggregating.

---

## 3. Regional statistics and reference frames

| Script | Purpose | Device |
|---|---|---|
| `regional_statistics.py` | reusable statistics core: correlation, block means, circular shift, position-prior control, scale scans, reliability corrections | CPU |
| `reference_frame_profile.py` | project any profile onto a common residue axis, reporting per-residue coverage | CPU |
| `build_or51e2_frame.py` | example reference-axis builder (adapt to another reference) | CPU |
| `region_segmentation.py` | unsupervised segment discovery with shift / mismatch nulls | CPU |
| `sequence_vs_profile_similarity.py` | partial Spearman between sequence similarity and residual-profile similarity, with permutation nulls | CPU |
| `build_attention_tables.py` | collect generated profile CSVs into a markdown table | CPU |

Run `python tools/regional_statistics.py --selftest` after changing any
statistical helper.

The position prior is **model-level** (the mean over all proteins scored by that
model), so residual profiles from different models cannot be subtracted from one
another directly.

---

## 4. Representation, capacity and information flow

| Script | Purpose | Device |
|---|---|---|
| `effective_rank.py` | variance participation ratio of readout representations | GPU |
| `discriminative_rank.py` | `d_eff` vs label-discriminative rank, with a null baseline | GPU |
| `linear_probe.py` | layerwise linear decodability of ligand identity | GPU |
| `protein_cross_probe.py` | do the cross-attention directions encode partner identity? (structure / weights / contribution) | GPU |
| `ligand_identity_simple.py` | similarity distributions and two-alternative forced-choice readout of identity | CPU |
| `info_theory_probe.py` | convert AUROC or OOF predictions to bits, compare against label entropy, Fano bound | CPU |
| `layerwise_information.py` | layerwise `(d_eff, I(Z;Y))` trajectory, with row and grouped splittings | GPU |
| `pathway_patching.py` | pathway-level activation patching and residual-stream accounting | GPU |
| `factorial_interaction.py` | capacity-matched 2×2 design (representation × attention) | GPU |
| `plm_decoupling_probe.py` | compare attention with sequence conservation and representation identity | GPU/CPU |
| `encoder_vs_model_population.py` | test whether a positional preference is inherited from the frozen encoder | GPU |
| `prott5_attention.py` | per-residue self-attention of a frozen protein encoder | GPU |

Reporting rules for this group:

- A high effective rank means the representation is spread out; it does not mean
  the spread is predictive. Report variance-based and information-based ranks
  side by side.
- Binned mutual information is positively biased; subtract the built-in null.
- For `layerwise_information.py`, `row` and `group_*` modes answer different
  questions ("is there label information?" versus "does it generalise to unseen
  entities?"). Do not mix them in a single claim.
- Pathway recovery values are local linearisations; their absolute value is not
  meaningful. Uninvolved pathways are structurally zero under swap patching.

---

## 5. Behaviour probes and attribution

| Script | Purpose | Device |
|---|---|---|
| `occlusion_attribution.py` | residue-level occlusion effects on the output | GPU |
| `occlusion_region_profile.py` | region-level consistency of occlusion effects (read-only) | CPU |
| `cross_metric_convergence.py` | test whether attention and occlusion agree | CPU |
| `attention_counterfactual.py` | substitute the ligand or protein and test attention sensitivity | GPU |
| `ligand_swap_probe.py` | measure how much the *prediction* depends on ligand identity | GPU |
| `end_occlusion_compare.py` | compare occlusion sensitivity between two configurations | GPU |
| `split_robustness_compare.py` | compare probe and swap results across two split strategies | CPU |

Occlusion and attention are computed by independent mechanisms, so region-level
agreement is meaningful evidence. Attention alone is not.

---

## 6. Evaluation and reporting

| Script | Purpose | Device |
|---|---|---|
| `cv_report.py` | rebuild all CV metrics from out-of-fold predictions and attach bootstrap CIs | CPU |
| `paired_auc_bootstrap.py` | paired, fold-stratified ΔAUC between configurations | CPU |
| `paired_bootstrap_onehot.py` | paired bootstrap for pretrained versus one-hot protein features | CPU |
| `protein_encoder_swap.py` | paired bootstrap for protein-encoder substitution | CPU |
| `ligand_encoder_swap.py` | paired bootstrap for ligand-encoder substitution | CPU |
| `length_stratified_auc.py` | length-stratified AUC with grouped bootstrap | CPU |
| `performance_figures.py` | AUROC / AUPRC summary tables and curves | CPU |
| `f1_audit.py` | recompute F1 at a fixed threshold and audit threshold discipline | CPU |
| `check_paired_bootstrap.py` | cross-check an ablation table against paired-bootstrap evidence | CPU |
| `eval_independent_test.py` | score an external test set with the fold checkpoints of one CV run | GPU |
| `lint_reports.py` | check that deprecated numbers and paths are marked as deprecated | CPU |

`cv_report.py` supports per-sample, per-group and per-fold resampling. For
grouped splits, resample by the split's group key (protein or ligand); resampling
individual rows makes the interval far too narrow.

---

## 7. Diagnostics and visualisation

| Script | Purpose | Device |
|---|---|---|
| `apply_attention_to_pdb.py` | write a per-residue score into a PDB B-factor column | CPU |
| `t1_vs_b_shape.py` | compare profile shape, position prior and cross-model agreement between two architectures | CPU |
| `t1_vs_b_residual.py` | locate differences after prior subtraction | CPU |
| `t1_vs_b_temperature.py` | test whether a sharper profile is real structure or a lower softmax temperature | GPU |
| `t1_vs_b_query_geometry.py` | compare the geometry of cross-attention queries | GPU |
| `audit_terminal_coverage.py` | test whether a terminal preference is an alignment-coverage artefact | CPU |
| `audit_terminal_geometry.py` | test whether a terminal preference survives a change of coordinate system | CPU |
| `compare_shuffle_attention.py` | compare attention under real and shuffled labels | CPU |
| `compare_randinit_attention.py` | compare attention under trained and randomly initialised weights | CPU |
| `aggregate_shuffle_labels.py` | aggregate the shuffled-label control runs | CPU |

---

## 8. Minimal workflow

```bash
# 1. features
python data2feature.py --input_csv data/dataset.csv \
  --output_path data/dataset_features.npz \
  --protein_model prot_t5 --ligand_model chemberta2 \
  --protein_pooled false --ligand_pooled false

# 2. train a CV grid
python train.py --dataset_path data/dataset.csv \
  --feature_cache_path data/dataset_features.npz \
  --split_strategy random --cross_validation --n_splits 5 \
  --run_name cv_demo --gpu 0

# 3. evaluation with uncertainty
python tools/cv_report.py --runs_root runs --pool_seeds \
  --dataset_path data/dataset.csv --out_dir reports/cv_demo

# 4. attention extraction (multi-checkpoint)
python tools/extract_multi_attention.py --runs_root runs \
  --out_dir extracted_attention --seeds 1 2 3 4 5 --gpu 0

# 5. aggregation and statistics
python tools/aggregate_attention.py --attn_root extracted_attention
python tools/regional_statistics.py --selftest
python tools/regional_statistics.py --prefix extracted_attention
```

`_instr_common.py` is an internal helper module (not a CLI tool). It centralises
loading, sharding, hooks and metric forwarding for the information-flow tools;
it re-exports the shared metric implementations rather than defining a second
copy.

---

## 9. Checkpoint distribution (HuggingFace)

| Script | Purpose | Device |
|---|---|---|
| `hf_checkpoint.py` | resolve/fetch a run directory from a Hub model repo; library helpers (`parse_hf_spec`, `fetch_run`, `select_checkpoint`) + CLI | CPU |
| `publish_checkpoints.py` | validate local run directories, generate `config.json`/model card, upload to a Hub model repo | CPU |

Published repository layout:

```
runs/<run_name>/
  config.json     # normalized arch / model_hparams / encoders / threshold / split
  metrics.json    # original training metrics (or a minimal synthesised one)
  fold_<k>.pt     # state_dict checkpoints
```

`--model` in `attention_extraction.py` (and therefore
`extract_self_attention.py` / `extract_cross_attention.py`) accepts
`hf://<owner>/<repo>[/<run_name>]`. Downloaded files are cached under
`models/hf/<owner>__<repo>/` (override with `--cache-root` or
`CROSSVOI_HF_CACHE`); `--local-files-only` skips the network.

To publish, dry-run first (`--dry-run --staging-dir tmp/hf_staging`) to
validate the weights and inspect the model card, then rerun without
`--dry-run` and with a Hub token (`hf auth login` or `HF_TOKEN`). Metric tables
are omitted from the generated card unless `--include-metrics` is given.
