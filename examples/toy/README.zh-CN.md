# Toy 示例

[English](README.md) | **简体中文**

一个自包含、纯 CPU 的全流程冒烟测试：训练 → 抽取注意力 → 聚合谱 → 可复现性指标
→ CV 报告。无需下载模型，无需 GPU，约一分钟跑完。

数据是**合成的**，不具有生物学意义。生成方式见 `make_toy_data.py`；目的是走通代码
路径，而不是展示准确率。

## 全流程（推荐）

一条命令在 CPU 上跑完整个干实验流程：

```bash
# 在 project/ 目录下执行
python examples/toy/run_demo.py
```

它执行五个步骤，所有输出写入 `runs_toy_demo/`（可用 `--out-dir` 覆盖）：

| 步骤 | 命令 | 主要输出 |
|---|---|---|
| 1. 训练 sequence-CV 模型（2 seeds × 3 folds） | `train.py` | `runs/sequence_cv_seed*/` |
| 2. 抽取配体→蛋白交叉注意力 | `tools/extract_multi_attention.py` | `attn/ligand_cross_positive/*.npz` |
| 3. 聚合逐蛋白谱 | `tools/aggregate_attention.py` | `aggregated_attention/report.md`、`protein_summary.csv` |
| 4. 可复现性诊断 | `tools/attention_reproducibility.py` | `reproducibility/reproducibility.md` |
| 5. 预测指标与报告 | `tools/cv_report.py` | `cv_report/cv_report.md`、`per_split_summary.csv` |

合成任务很小且含噪声，因此绝对数值没有意义；重点是每一阶段都能端到端运行，并写出
与真实流程相同的产物。

## 分步执行（单 checkpoint）

各个命令也可手动运行：

```bash
# 在 project/ 目录下执行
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

使用默认 seed 并训练少量 epoch 时，验证 AUROC 大约为 0.7：足以说明模型学到了合成
的组合规则，又不至于高得可疑。

## 文件

| 文件 | 说明 |
|---|---|
| `run_demo.py` | 在 CPU 上运行完整的抽取 → 指标 → 报告流程 |
| `make_toy_data.py` | 生成下列所有文件；给定 `--seed` 时结果确定 |
| `toy_dataset.csv` | `OR`、`Sequence`、`SMILES`、`Responsive`、`idx`（600 行） |
| `toy_features.npz` | 与 `data2feature.py` 完全一致 schema 的特征缓存 |
| `toy_features.npz.json` | 元数据 sidecar（与流程写出的格式相同） |

生成的 `.csv` / `.npz` 文件**故意入库**（总计约 50 KB），使全新 clone 可以立即
训练、无需任何准备。仅在需要不同 seed 或任务时才重新生成：

```bash
python examples/toy/make_toy_data.py --seed 7 --out-dir examples/toy
```

## 合成任务的内容

* 24 条蛋白序列，每条由三种六残基基序之一与随机连接片段重复构成；
* 16 个配体字符串，一半带 `N` 基团，一半带 `O` 基团；
* 当蛋白的基序编号与配体的基团编号奇偶性相同时，该配对更可能为响应。

蛋白特征是 20 种标准氨基酸的 one-hot 拼接固定的 12 维逐残基编码；配体特征是每个
SMILES 字符固定的 32 维编码。由于分类器没有位置编码，它恰好能学到的就是组成层面
的规则——这也是它作为冒烟测试是合理的原因。
