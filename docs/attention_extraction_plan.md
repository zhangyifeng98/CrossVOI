# Attention extraction: definitions and conventions

**English** | [简体中文](attention_extraction_plan.zh-CN.md)

This note records the mathematical conventions used by
`attention_extraction.py` and `tools/extract_multi_attention.py`. It is a
reference for the framework, not a record of any particular experiment.

---

## 1. Model structure

The classifier contains two parallel branches:

| Module | query | key / value | weight shape | softmax axis |
|---|---|---|---|---|
| `protein_cross` | protein residues | ligand tokens | `(B, L_prot, L_lig)` | ligand-token axis |
| `ligand_cross` | ligand tokens | protein residues | `(B, L_lig, L_prot)` | residue axis |

Both branches run in parallel between the self-attention stage and the final
concatenation. There is no positional encoding, so the model is permutation
invariant over residues; position-level statements must come from the input
ordering, not from an internal positional code.

`nn.MultiheadAttention` returns head-averaged weights by default. Per-head
weights require `average_attn_weights=False`; the model exposes this through its
forward signature where supported.

---

## 2. Which direction to use

For **per-residue protein importance**, use `ligand_cross` (query = ligand
tokens, key = protein residues). Let `A[j, i]` be the attention from ligand token
`j` to residue `i`, with `Σ_i A[j, i] = 1`.

| Reduction over ligand tokens | Result | Property |
|---|---|---|
| `sum_j A[j, i]` | `s_i` | total mass depends on the number of ligand tokens |
| `mean_j A[j, i]` | `s̄_i` | **constant total mass, valid probability profile** |

Use the mean over the **true** ligand length `T_v`, not the padded length. The
result is a per-residue profile whose entries sum to 1.

For self-attention, the profile is obtained by reducing the key axis of the
protein self-attention matrix. `max` is the usual default; `mean` over a fixed
padded key length is degenerate (each row sums to 1, so the mean is a constant
`1 / key_len`).

---

## 3. Masking and padding

The attention mask sets padded **key** positions to a large negative value, so
their softmax weight is effectively zero. Query-side padding, however, produces a
uniform row rather than a zero row. Therefore:

- always slice to the true query length before averaging;
- always drop padded key positions before aggregating;
- derive true lengths from the mask, never from a padded tensor shape.

---

## 4. Reduction order

When extracting several layers, reduce in this order so that the `layer=all`
semantics stay well defined:

```
for each sample:
    for each layer l:
        A_l = attention(query, key)          # (L_q, L_k)
        A_l = reduce_heads(A_l)              # (L_q, L_k)
        m_l = aggregate_key(A_l[:T_q])       # (L_q,)
    profile = reduce_layers(m_l)             # last / mean / first
```

For cross-attention with multiple positive ligands, aggregate the per-ligand
profiles **after** the per-ligand reduction, and use the mean rather than the sum
so that a protein with many positives does not dominate.

---

## 5. Single-checkpoint vs multi-checkpoint extraction

`extract_self_attention.py` and `extract_cross_attention.py` are thin wrappers
around `attention_extraction.py`. They are intended for quick inspection:

- one checkpoint (or one fold of a run directory);
- one reduction scheme per invocation;
- a tidy per-position CSV.

`tools/extract_multi_attention.py` is the analysis-grade path:

- iterates over every fold checkpoint;
- scores a protein only with the fold model that did not train on it;
- writes one shard per `(seed, fold)` so aggregation is reproducible;
- records the reduction scheme and architecture config alongside the shard;
- supports randomly initialised and shuffled-label controls.

Use the multi-checkpoint path for any conclusion that depends on stability across
training runs.

---

## 6. Output contract

A shard or CSV contains:

| Field | Meaning |
|---|---|
| identifier | protein name or ligand label (duplicates disambiguated) |
| length | true mask-derived length |
| sequence / SMILES | the input string |
| position scores | one value per valid position |
| metadata | checkpoint, fold, seed, target, aggregation, head/layer reduction |

Consumers must check the metadata before combining files; reductions are not
interchangeable and magnitudes are not comparable across checkpoints.
