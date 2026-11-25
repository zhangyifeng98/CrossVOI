# Toy example

A self-contained, CPU-only smoke test of the whole pipeline: build a feature
cache → train → extract cross-attention. No model downloads, no GPU, runs in
under a minute.

The data is **synthetic**, not biological. See `make_toy_data.py` for exactly how
it is generated; the point is to exercise the code path, not to demonstrate
accuracy.

## Run it

```bash
# from the project/ directory
python examples/toy/make_toy_data.py

python train.py \
  --dataset_path       examples/toy/toy_dataset.csv \
  --feature_cache_path examples/toy/toy_features.npz \
  --split_strategy random \
  --test_size 0.25 \
  --epochs 4 \
  --batch_size 32 \
  --hidden_dim 64 \
  --fc_hidden_dims 64 \
  --run_name toy_demo \
  --output_dir runs_toy \
  --tensorboard_dir tb_toy

python extract_cross_attention.py \
  --model runs_toy/toy_demo_*/best_model.pt \
  --dataset_path       examples/toy/toy_dataset.csv \
  --feature_cache_path examples/toy/toy_features.npz \
  --target protein \
  --attention_type cross \
  --aggregation mean \
  --device cpu \
  --output runs_toy/toy_attn.csv
```

With the default seed and a handful of epochs the validation AUROC lands around
0.7: enough to show that the model learns the synthetic composition rule, and
far from suspicious.

## Files

| File | Description |
|---|---|
| `make_toy_data.py` | generates everything below; deterministic given `--seed` |
| `toy_dataset.csv` | `OR`, `Sequence`, `SMILES`, `Responsive`, `idx` (600 rows) |
| `toy_features.npz` | feature cache in the exact `data2feature.py` schema |
| `toy_features.npz.json` | metadata sidecar (same format the pipeline writes) |

The generated `.csv` / `.npz` files are **committed on purpose** (about 50 KB in
total) so that a fresh clone can train immediately without any setup. Regenerate
them only if you want a different seed or task:

```bash
python examples/toy/make_toy_data.py --seed 7 --out-dir examples/toy
```

## What the synthetic task contains

* 24 protein sequences, each built from one of three six-residue motifs
  repeated with random linkers;
* 16 ligand strings, half carrying an `N` and half an `O` group;
* a pair is more often responsive when the protein's motif index and the
  ligand's group index have the same parity.

Protein features are a one-hot over the 20 standard amino acids concatenated
with a fixed 12-dimensional per-residue code; ligand features are a fixed
32-dimensional code per SMILES character. Because the classifier has no
positional encoding, composition-level rules are exactly what it can learn —
which is why this is a fair smoke test.
