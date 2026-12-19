# 注意力抽取：定义与约定

[English](attention_extraction_plan.md) | **简体中文**

本文记录 `attention_extraction.py` 与 `tools/extract_multi_attention.py` 所采用的
数学约定。它是框架的参考文档，而不是某次实验的记录。

---

## 1. 模型结构

分类器包含两个并行分支：

| 模块 | query | key / value | 权重形状 | softmax 轴 |
|---|---|---|---|---|
| `protein_cross` | 蛋白残基 | 配体 token | `(B, L_prot, L_lig)` | 配体 token 轴 |
| `ligand_cross` | 配体 token | 蛋白残基 | `(B, L_lig, L_prot)` | 残基轴 |

两个分支并行运行于自注意力阶段与最终拼接之间。模型没有位置编码，因此对残基排列
不变；位置层面的结论必须来自输入顺序，而不是内部位置编码。

`nn.MultiheadAttention` 默认返回按头平均的权重。逐头权重需要
`average_attn_weights=False`；模型在其 forward 签名中于支持处暴露了该选项。

---

## 2. 使用哪个方向

对于**逐残基的蛋白重要性**，使用 `ligand_cross`（query = 配体 token，key = 蛋白
残基）。令 `A[j, i]` 为配体 token `j` 对残基 `i` 的注意力，满足
`Σ_i A[j, i] = 1`。

| 对配体 token 的归约 | 结果 | 性质 |
|---|---|---|
| `sum_j A[j, i]` | `s_i` | 总质量依赖配体 token 数量 |
| `mean_j A[j, i]` | `s̄_i` | **总质量恒定，是合法的概率谱** |

应对**真实**配体长度 `T_v` 取平均，而不是补齐后的长度。所得逐残基谱的 entries 之和
为 1。

对于自注意力，谱通过归约蛋白自注意力矩阵的 key 轴得到。`max` 是常用默认值；在
固定补齐 key 长度上取 `mean` 是退化的（每行和为 1，因此均值为常数
`1 / key_len`）。

---

## 3. 掩码与补齐

注意力掩码把补齐的 **key** 位置设为很大的负数，因此其 softmax 权重实际为 0。
但 query 侧的补齐会产生均匀行而非零行。因此：

- 求平均前始终先切到真实 query 长度；
- 聚合前始终丢弃补齐的 key 位置；
- 真实长度始终由掩码导出，绝不使用补齐后张量的形状。

---

## 4. 归约顺序

抽取多层时，按以下顺序归约，以使 `layer=all` 的语义保持明确：

```
for each sample:
    for each layer l:
        A_l = attention(query, key)          # (L_q, L_k)
        A_l = reduce_heads(A_l)              # (L_q, L_k)
        m_l = aggregate_key(A_l[:T_q])       # (L_q,)
    profile = reduce_layers(m_l)             # last / mean / first
```

对于多正例配体的交叉注意力，应在逐配体归约**之后**再聚合逐配体谱，并使用均值而非
求和，避免阳性较多的蛋白主导整体结果。

---

## 5. 单 checkpoint 与多 checkpoint 抽取

`extract_self_attention.py` 与 `extract_cross_attention.py` 是
`attention_extraction.py` 的薄封装，适合快速检查：

- 单个 checkpoint（或 run 目录中的某一折）；
- 每次调用一种归约方案；
- 整洁的逐位置 CSV。

`tools/extract_multi_attention.py` 是分析级路径：

- 遍历所有折 checkpoint；
- 每个蛋白只由未在其上训练过的折模型评分；
- 每个 `(seed, fold)` 写一个 shard，使聚合可复现；
- 在 shard 旁记录归约方案与架构配置；
- 支持随机初始化与打乱标签的对照。

任何依赖跨训练运行稳定性的结论，都应使用多 checkpoint 路径。

---

## 6. 输出契约

shard 或 CSV 包含：

| 字段 | 含义 |
|---|---|
| identifier | 蛋白名或配体标签（重复项已消歧） |
| length | 由掩码导出的真实长度 |
| sequence / SMILES | 输入字符串 |
| position scores | 每个有效位置一个值 |
| metadata | checkpoint、fold、seed、target、aggregation、头/层归约 |

合并文件前，使用方必须检查 metadata；不同归约不可互换，不同 checkpoint 之间的
幅度也不可比较。
