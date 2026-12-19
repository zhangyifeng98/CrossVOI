# Architecture and repository structure

**English** | [简体中文](ARCHITECTURE.zh-CN.md)

This note is the map of the repository: what each layer is responsible for, how
the pieces are allowed to depend on each other, and where to add new code. It
describes the current (post-refactor) structure; the history of the refactor is
recorded in [`REFACTOR_PLAN.md`](REFACTOR_PLAN.md) (Chinese).

---

## 1. Layers

The repository has four layers, from bottom to top:

| Layer | Location | Role |
|---|---|---|
| Reference predictor (observed model) | root scripts (`models.py`, `train.py`, `utils.py`, `data2feature.py`, …) | Trains and runs the protein–ligand cross-attention model. Kept as a working reference implementation. |
| Framework library | `crossvoi/` | Reusable, model-agnostic core: data access, model adapter, metrics, probes, reporting. |
| Thin CLIs | `tools/` | One script per capability: parse arguments, call into `crossvoi`, write outputs. |
| Examples and tests | `examples/`, `tests/` | A CPU toy pipeline (`examples/toy/`) and self-contained checks (`tests/`). |

The two lower layers do not import the higher ones. Everything under
`crossvoi/` is plain Python and is used by importing the package (put
`project/` on `sys.path`; no pip install is required).

---

## 2. Repository layout

```
project/
├── crossvoi/                     # framework library
│   ├── core/                     # data, model adapter, loading, schema, I/O
│   ├── metrics/                  # numeric building blocks shared by probes
│   ├── probes/                   # measurement routines
│   └── report/                   # evaluation reports, figures, export
├── tools/                        # thin CLIs (see tools/README.md)
├── tests/                        # CPU-only unit, schema and end-to-end tests
├── examples/toy/                 # synthetic data + full CPU pipeline demo
├── docs/                         # architecture, extraction conventions, plan
├── models.py                     # reference classifier (PyTorch)
├── train.py                      # training / cross-validation
├── data2feature.py               # feature cache builder
├── utils.py                      # protein / ligand feature extractors
├── attention_extraction.py       # shared single-checkpoint extraction core
├── extract_self_attention.py     # single-checkpoint self-attention CLI
├── extract_cross_attention.py    # single-checkpoint cross-attention CLI
├── extract_protein_features.py   # export cached protein features to CSV
├── search_threshold.py           # decision-threshold search
├── run_batch_tasks.py            # multi-GPU grid launcher
├── .github/workflows/ci.yml      # CPU CI
├── requirements.txt
└── LICENSE
```

---

## 3. Module map

### 3.1 `crossvoi/core/` — foundation

| Module | Responsibility |
|---|---|
| `adapter.py` | `ModelAdapter`: the hook layer between probes and the model (named attention streams, intermediate activations, readout capture), plus mask / pooling helpers (`true_length`, `pool`, `get_batch`). |
| `model.py` | Run discovery, architecture-config resolution, checkpoint loading (`load_model`, `build_model`), and the single bridge to `models.py`. |
| `data.py` | Feature-cache loading, labels, per-protein positive/negative ligand sets, display labels. |
| `attention_io.py` | Shared readers for extracted attention shards. |
| `schema.py` | Versioned output schemas (`SCHEMA_VERSION = "1.0"`) and provenance manifests (`run_meta.json`). |
| `artifacts.py` | JSON / manifest output helpers. |
| `encoders.py` | Lazy bridge to the root `utils.py` feature extractors. |
| `splits.py` | Convert `folds.json` into external `idx,dataset` CSV files. |
| `sequence_split.py`, `ligand_split.py` | Sequence-/ligand-similarity-clustered split builders. |
| `hf_checkpoint.py`, `publish_checkpoints.py` | HuggingFace Hub checkpoint download / validation / upload; `hf://` run directories and whole-repo `--runs_root` resolution (`fetch_run`, `fetch_repo`, `resolve_run_dir`, `resolve_runs_root`, `fold_checkpoints`). |
| `model_download.py` | Pre-fetch the pretrained encoders. |
| `feature_smoke.py` | Smoke test for every feature extractor. |
| `progress.py` | Dependency-free progress bar. |

### 3.2 `crossvoi/metrics/` — shared numerics

| Module | Responsibility |
|---|---|
| `rank.py` | Effective rank, anisotropy, pairwise cosine. |
| `info.py` | Entropy, binormal and binned mutual information, ridge out-of-fold scores. |
| `stats.py` | Correlations, profile-shape statistics, `classification_metrics`. |
| `bootstrap.py` | Percentile bootstrap and paired bootstrap differences. |
| `nulls.py` | Permutation nulls and box smoothing. |
| `scales.py` | Window-scale transforms, rank correlations, circular-shift null summaries. |

These modules hold the single definition of each quantity. Probes and reports
import them instead of re-implementing statistics locally.

### 3.3 `crossvoi/probes/` — measurements

| Group | Modules |
|---|---|
| Attention extraction / aggregation | `attention_extract`, `attention`, `reproducibility`, `attention_analyzer` |
| Regional statistics / frames | `regional`, `region_segmentation`, `reference_frame` |
| Representation / capacity | `representation`, `discriminative`, `information`, `linear_probe`, `protein_cross`, `ligand_identity`, `info_theory`, `factorial`, `encoder_attention` |
| Behaviour / attribution | `occlusion`, `occlusion_region`, `convergence`, `counterfactual`, `ligand_swap`, `pathway` |
| Evaluation helpers | `paired_auc` |

Each probe exposes plain functions that take data (a feature cache, extracted
shards, a `ModelAdapter`) and return numpy / pandas / JSON-serialisable values,
plus a `run(...)` entry point used by the thin CLI in `tools/`.

### 3.4 `crossvoi/report/` — reporting

| Module | Responsibility |
|---|---|
| `cv_report.py` | Rebuild CV metrics from out-of-fold predictions, bootstrap CIs, paired ΔAUC, split audits. |
| `independent_test.py` | Score an external test set with the fold checkpoints of one run. |
| `split_stats.py` | Per-fold statistics and cross-fold leakage audit. |
| `figures.py`, `tables.py`, `export.py` | Curves, summary tables, PDB / CSV export helpers. |

---

## 4. Import rules

1. **Legacy access is bridged in two places only.**
   - `crossvoi/core/model.py` is the only module importing `models.py`.
   - `crossvoi/core/encoders.py` is the only module importing `utils.py`
     (imported lazily, because `utils.py` loads transformers / rdkit).
   Every other module in `crossvoi/` uses `crossvoi.core.*`; this is enforced by
   `tests/test_core.py::test_no_legacy_imports_in_library`.
2. **Tools are thin.** A script under `tools/` parses arguments, calls the
   corresponding `crossvoi.probes.*` / `crossvoi.core.*` / `crossvoi.report.*`
   entry point and defines `main(argv=None) -> int`. No analysis logic lives in
   `tools/`.
3. **`crossvoi/` never imports from `tools/` or root scripts** (other than the
   two bridges above).
4. **Probes return data; CLIs write artefacts.** Library functions return plain
   values; file layout, manifests and console output are handled by the probe's
   `run(...)` helper and the tool wrapper. Output paths are explicit CLI
   arguments.

---

## 5. Data flow

```
CSV + encoders
    │  data2feature.py
    ▼
feature cache (*.npz) ───────────────┐
    │                                │
    │  train.py                      │
    ▼                                ▼
runs/<run_name>/                 tools/extract_multi_attention.py
  fold_<k>.pt  metrics.json         │  per-(seed, fold) attention shards
  folds.json   oof_preds.csv        ▼
                                 shards/*.npz
                                    │
              ┌─────────────────────┼─────────────────────┐
              ▼                     ▼                     ▼
     tools/aggregate_attention  regional_statistics   probes (occlusion,
     reports/…                  reproducibility       representation, …)
              │
              ▼
     tools/cv_report.py / performance_figures.py / apply_attention_to_pdb.py
```

`runs/<run_name>/metrics.json` stores the architecture configuration, so probes
can reconstruct the model from a checkpoint without extra arguments. A run
directory holds all five CV fold checkpoints (`fold_1.pt` ... `fold_5.pt`),
`folds.json` (train/val indices), and optionally `oof_preds.csv` /
`fold_metrics.csv`; the same layout is published to the HuggingFace Hub and can
be passed to tools directly as `hf://<owner>/<repo>[/<run_name>]` (`--model`,
`--run_dir`) or `hf://<owner>/<repo>` (`--runs_root`).

---

## 6. Output contracts

Five core outputs have a versioned schema in `crossvoi/core/schema.py`
(`SCHEMA_VERSION = "1.0"`):

| Schema | Written by |
|---|---|
| `attention_profile` | `aggregate_attention` |
| `layerwise_trajectory` | `layerwise_information` |
| `rank_summary` | `effective_rank` |
| `pathway_recovery` | `pathway_patching` |
| `occlusion_profile` | `occlusion_attribution` |

A core probe writes `SUMMARY.json` (validated against its schema), `run_meta.json`
(provenance: command, inputs, config, environment, conventions) and its tables.
Other probes are not covered by a fixed field contract but still write
`run_meta.json` where they use the shared manifest helper.

---

## 7. Tests and CI

| Check | Command |
|---|---|
| Byte-compile | `python -m compileall -q crossvoi tools tests examples` |
| Core metrics, adapter, structure | `python tests/test_core.py` |
| Schema validation | `python tests/test_schema.py` |
| Regional statistics selftest | `python tools/regional_statistics.py --selftest` |
| Toy end-to-end pipeline (CPU, ~30 s) | `python tests/test_toy_pipeline.py` |

`.github/workflows/ci.yml` runs all of the above on every push to `main` /
`refactor` and on pull requests. The tests need neither a GPU nor downloaded
weights; the toy dataset under `examples/toy/` is committed for this purpose.

---

## 8. Adding new code

- **New metric / statistic**: add it to the matching module under
  `crossvoi/metrics/`, then add a small check in `tests/test_core.py`.
- **New probe**: implement the reusable logic in `crossvoi/probes/<name>.py`
  (use `crossvoi.core.adapter.ModelAdapter` and `crossvoi.metrics.*`), add a
  thin CLI `tools/<name>.py` with `main(...)`, and record provenance with
  `crossvoi.core.schema.build_manifest`. If the output is a core product, add
  its schema to `CORE_SCHEMAS` and a test to `tests/test_schema.py`.
- **New model architecture**: extend `crossvoi/core/model.py` and
  `crossvoi/core/adapter.py` so probes keep consuming the adapter interface.
- **New documentation**: keep English and Chinese versions next to each other
  (`X.md` / `X.zh-CN.md`) with a language link at the top.
