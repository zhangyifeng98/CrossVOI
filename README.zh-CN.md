# CrossVOI

[English](README.md) | **简体中文**

**一个可复现的干实验框架，用于解读双模态 VOI 预测模型；蛋白–配体交叉注意力
预测器作为参考模型。**

主要产物是**可解释性框架**——可复用库（`crossvoi/`）加薄命令行工具（`tools/`），
用于回答：*模型学到了什么、信息存在于哪里、需要多少容量*。覆盖注意力抽取、谱聚合
与可复现性、区域统计、表示/容量测量、信息流、行为探针、遮挡归因与带不确定性的
评估。

预测器是**被观察的对象**，作为可工作的参考实现保留：一个蛋白–配体交叉注意力分类
器，预测嗅觉受体 / 挥发性有机物（OR–VOC）配对是否响应。蛋白序列与配体 SMILES
由预训练模型编码，经并行自注意力与交叉注意力分支融合后，由池化表示完成分类。

两层彼此独立：探针只依赖训练好的 checkpoint（或 checkpoint 目录）与标准特征缓存，
并基于共享的 `crossvoi` 库编写，以便迁移到其它双模态任务。框架目前可直接使用；
通用化缺口记录在 [`docs/REFACTOR_PLAN.md`](docs/REFACTOR_PLAN.md) 中，并在 §7.9
概述。结构说明另见[架构文档](docs/ARCHITECTURE.zh-CN.md)。

---

## 1. 内容概览

### 预测流程

| 能力 | 入口 |
|---|---|
| 特征预计算（蛋白 + 配体，缓存） | `data2feature.py` |
| 内置划分的单次训练/测试 | `train.py` |
| 交叉验证（内置或外部折） | `train.py --cross_validation` |
| 多 seed / 多 GPU 批量执行 | `run_batch_tasks.py` |
| 验证折上的决策阈值搜索 | `search_threshold.py` |
| 从 HuggingFace Hub 加载已发布 checkpoint | `tools/hf_checkpoint.py`、`attention_extraction.py` 中的 `hf://` 规格 |
| 发布本地 checkpoint 到 HuggingFace Hub | `tools/publish_checkpoints.py` |

### 可解释性框架

| 层 | 能力 | 主要入口 |
|---|---|---|
| 抽取 | 自注意力 / 交叉注意力，逐残基 / 逐 token，单或多个 checkpoint | `extract_self_attention.py`、`extract_cross_attention.py`、`attention_extraction.py`、`tools/extract_multi_attention.py` |
| 聚合 | shard → 每蛋白谱，层/头/VOC 归约 | `tools/aggregate_attention.py` |
| 可复现性 | 配体采样、划分与种子方差；循环移位零模型 | `tools/attention_reproducibility.py` |
| 区域统计 | 位置先验控制、块均值、尺度曲线、复现率 | `tools/regional_statistics.py` |
| 参考轴 | 把任意谱投影到统一残基轴 | `tools/reference_frame_profile.py` |
| 结构发现 | 无监督分段边界与移位/错配零模型 | `tools/region_segmentation.py` |
| 表示 | 有效秩、判别秩、逐层探针、身份可分性 | `tools/effective_rank.py`、`tools/discriminative_rank.py`、`tools/linear_probe.py`、`tools/protein_cross_probe.py`、`tools/ligand_identity_simple.py` |
| 信息流 | 逐层互信息、通路级激活替换 | `tools/layerwise_information.py`、`tools/pathway_patching.py` |
| 容量与复杂度 | AUROC → bits、标签熵、析因设计、参数网格 | `tools/info_theory_probe.py`、`tools/factorial_interaction.py`、`tools/effective_rank.py` |
| 行为探针 | 遮挡归因、反事实替换、配体置换 | `tools/occlusion_attribution.py`、`tools/attention_counterfactual.py`、`tools/ligand_swap_probe.py` |
| 跨指标检查 | 注意力与模型真实依赖是否一致？ | `tools/cross_metric_convergence.py`、`tools/occlusion_region_profile.py` |
| 评估 | 带 bootstrap 置信区间的 CV 报告、配对 ΔAUC、划分审计 | `tools/cv_report.py`、`tools/paired_auc_bootstrap.py`、`tools/split_stats.py` |
| 可视化 / 导出 | 注意力热图、PDB B-factor 着色 | `tools/attention_analyzer.py`、`tools/apply_attention_to_pdb.py` |

逐个脚本的详细索引见 [`tools/README.md`](tools/README.zh-CN.md)（中文）或
[`tools/README.md`](tools/README.md)（英文）。

---

## 2. 仓库结构

```
project/
├── crossvoi/                     # 可导入框架库
│   ├── core/                     # 数据、模型适配器、产物、schema、划分
│   ├── probes/                   # 注意力 / 表示 / 信息 / 行为探针
│   ├── metrics/                  # 秩、信息论、统计、bootstrap、零模型、尺度
│   └── report/                   # CV 报告、图、独立测试报告
├── tools/                        # 薄 CLI（兼容命令行）
├── tests/                        # 纯 CPU 单元与结构测试
├── models.py                     # 参考交叉注意力分类器
├── train.py                      # 训练 / 交叉验证
├── data2feature.py               # 特征缓存构建
├── utils.py                      # 蛋白与配体特征提取器
├── search_threshold.py           # 决策阈值搜索
├── run_batch_tasks.py            # 多 GPU 网格启动器
├── attention_extraction.py       # 共享注意力抽取核心
├── extract_self_attention.py     # 单 checkpoint 自注意力 CLI
├── extract_cross_attention.py    # 单 checkpoint 交叉注意力 CLI
├── extract_protein_features.py   # 导出缓存的蛋白特征为 CSV
├── docs/                         # 设计说明与约定
└── examples/                     # 可运行示例（见 examples/README.md）
```

模块划分、导入规则与数据流见 [`docs/ARCHITECTURE.zh-CN.md`](docs/ARCHITECTURE.zh-CN.md)。

**数据不在仓库中。** 原始数据集、特征缓存、预训练权重、生成的划分、checkpoint、
注意力 dump、run 目录与训练日志均视为外部产物，见 §8。唯一例外是
`examples/toy/` 下约 50 KB 的合成示例，它故意入库，使全新 clone 可以直接运行
快速开始。

---

## 3. 安装

框架是普通 Python 代码。特征提取、训练与探针脚本强烈建议使用 CUDA GPU；统计与
报告工具可在 CPU 上运行。

```bash
git clone <repository-url>
cd project

conda create -n crossvoi python=3.9
conda activate crossvoi

pip install -r requirements.txt

# torch：requirements.txt 指定默认版本。如需特定 CUDA 版本，
# 请先按 https://pytorch.org/get-started/locally/ 安装 torch。
```

下文命令均使用 `python`；若你的环境使用 `python3`，请自行替换。

---

## 4. 数据格式

训练数据为 CSV，至少包含以下列：

| 列 | 含义 |
|---|---|
| `OR` | 蛋白 / 受体标识（用作显示名） |
| `Sequence` | 氨基酸序列 |
| `SMILES` | 配体 SMILES（或 SMARTS）字符串 |
| `Responsive` | 二分类标签（`0` / `1`） |
| `idx` | 可选行号；使用外部划分文件时必需 |

特征按 `Sequence` 与 `SMILES` 去重，因此重复名称对训练无害。逐蛋白分析时标识应
唯一；若多个 `OR` 名称共享同一序列，请在运行可解释性工具前给它们不同的名称
（按突变命名是小型预处理步骤，不是模型本身的要求）。

外部划分文件使用两列：

```csv
idx,dataset
0,train
1,train
2,test
3,val
```

`dataset` 取值：留出法为 `train` / `test`；交叉验证为每折的 `train` / `val`。

---

## 5. 快速开始

### 5.0 合成数据全流程冒烟（无需下载，CPU）

体验 抽取 → 指标 → 报告 的最快方式是 toy demo：它在入库的合成数据上训练两个
微型 sequence-CV 模型，并在一分钟内跑完整个分析链：

```bash
python examples/toy/run_demo.py
```

它会依次运行 `train.py`（3 折 sequence CV，2 个 seed）、
`tools/extract_multi_attention.py`、`tools/aggregate_attention.py`、
`tools/attention_reproducibility.py` 与 `tools/cv_report.py`，报告写入
`runs_toy_demo/`。无需模型下载，无需 GPU。同一流程的分步命令见
[`examples/toy/README.md`](examples/toy/README.zh-CN.md)。

### 5.1 提取并缓存特征

```bash
python data2feature.py \
  --input_csv  data/dataset.csv \
  --output_path data/dataset_features.npz \
  --protein_model prot_t5 \
  --ligand_model chemberta2 \
  --protein_pooled false \
  --ligand_pooled false
```

支持的蛋白编码器：`prot_t5`、`esm2`、`prot_bert`。
支持的配体编码器：`chemberta2`、`morgan`。

注意力分析需要非池化（逐残基 / 逐 token）特征。缓存生成后，`train.py` 会复用该
缓存，除非传入 `--force_recompute_features`。

### 5.2 训练单个模型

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

### 5.3 交叉验证训练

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

每个 CV run 会在 `runs/<run_name>_<timestamp>/` 下写出 `fold_<k>.pt`、各折预测、
`folds.json`、`oof_preds.csv`、`fold_metrics.csv` 与 `metrics.json`。
`metrics.json` 同时保存架构配置，注意力抽取工具会自动读回。

### 5.4 使用外部划分

```bash
# 单次留出
python train.py --split_strategy idx --idx_split_file splits/split01.csv ...

# 交叉验证
python train.py --split_strategy idx --cross_validation \
  --idx_split_dir splits/ --idx_split_prefix split ...
```

### 5.5 划分策略

| 策略 | 分组键 | 适用场景 |
|---|---|---|
| `random` | 单个 OR–VOC 配对，按标签分层 | 标准留出 / CV 估计 |
| `sequence` | 蛋白序列 | 蛋白不应同时出现在两侧 |
| `smiles` | 配体 SMILES | 配体不应同时出现在两侧 |
| `idx` | 外部文件 | 完全可复现的预定义划分 |

如需更严格的泛化估计，`tools/make_similarity_split.py` 与
`tools/make_ligand_split.py` 会把近似的蛋白或配体聚成簇，再把整簇分配到同一侧。
详见 [`tools/README.zh-CN.md`](tools/README.zh-CN.md)（英文：
[`tools/README.md`](tools/README.md)）。

### 5.6 使用已发布 checkpoint（HuggingFace）

训练好的 checkpoint 通过 HuggingFace Hub 的*模型*仓库分发，而不是提交到 git
（见 §8）。下载默认缓存到 `models/hf/<owner>__<repo>/`；可用 `--cache-root`
或环境变量 `CROSSVOI_HF_CACHE` 覆盖。

```bash
# 列出一个仓库中已发布的 run
python tools/hf_checkpoint.py --repo-id <owner>/<repo> --list

# 获取（并缓存）某一折的 checkpoint，并打印本地 run 目录
python tools/hf_checkpoint.py --repo-id <owner>/<repo> \
  --run-name <run_name> --fold 1

# 单 checkpoint 抽取工具可直接接受 hf:// 规格（默认第 1 折，可用 --fold <k> 指定）
python extract_cross_attention.py \
  --model hf://<owner>/<repo>/<run_name> --fold 1 \
  --feature_cache_path data/dataset_features.npz \
  --output extracted_attention_scores/protein_cross_attention_scores.csv

# 在外部测试集上做五折集成评估
python tools/eval_independent_test.py \
  --run_dir hf://<owner>/<repo>/<run_name> \
  --features <test_features.npz> --csv <test.csv> --out_dir reports/independent_test

# 多折 / 多 run 探针可通过 --runs_root 直接扫描整个 Hub 仓库
python tools/extract_multi_attention.py \
  --runs_root hf://<owner>/<repo> --split random \
  --feature_cache <features.npz> --out_dir extracted_attention/random
```

发布布局为
`runs/<run_name>/{fold_*.pt,metrics.json,config.json,folds.json}`（使用
`--include-predictions` 发布时还包含 `oof_preds.csv` / `fold_metrics.csv`），也
支持 `fold_*.pt` 直接位于仓库根目录的扁平布局。每个 run 目录包含五折 CV
checkpoint：单 checkpoint 工具默认用 `fold_1.pt`（`--fold` 可选其他折），五折
评估与多折探针会加载全部 `fold_*.pt`，并依赖 `folds.json` 确定折归属。获取后的
本地 run 目录可以像 `train.py` 写出的目录一样传给任意工具（例如
`--model models/hf/.../runs/<run_name>`）。使用 `--local-files-only` 可在离线
状态下工作。

发布本地五折 CV run（需要 `hf auth login` 或 `HF_TOKEN`）：

```bash
# 校验、打包并生成 model card，但不上传
python tools/publish_checkpoints.py \
  --repo-id <owner>/<repo> \
  --run-dir ../paper_revision/runs_poolfix/random_cv_seed1_20261026_205533 \
  --run-dir ../paper_revision/runs_poolfix/seqsim_t70_cv_seed1_20261028_193213 \
  --run-dir ../paper_revision/runs_poolfix/ligsim_t70_cv_seed1_20261028_193215 \
  --include-predictions --dry-run --staging-dir tmp/hf_staging_3splits

# 上传
python tools/publish_checkpoints.py \
  --repo-id <owner>/<repo> \
  --run-dir ../paper_revision/runs_poolfix/random_cv_seed1_20261026_205533 \
  --run-dir ../paper_revision/runs_poolfix/seqsim_t70_cv_seed1_20261028_193213 \
  --run-dir ../paper_revision/runs_poolfix/ligsim_t70_cv_seed1_20261028_193215 \
  --include-predictions \
  --commit-message "Add seed-1 random / seqsim70 / ligsim70 five-fold checkpoints"
```

`folds.json` 默认上传（可用 `--no-folds-json` 关闭）；`--include-predictions`
会额外上传 `oof_preds.csv`、`fold_metrics.csv` 与 `fold_<k>_preds.csv`，使
`tools/cv_report.py` 和配对 AUC 工具也能直接读取 Hub 包。每个 checkpoint 在
上传前都会按推断出的架构进行校验。生成的 model card 默认不含指标表，除非传入
`--include-metrics`；也可用 `--model-card <file.md>` 提供自定义卡片。

---

## 6. 训练开关

`train.py` 的常用选项：

| 分组 | 选项 |
|---|---|
| 数据 / 划分 | `--dataset_path`、`--feature_cache_path`、`--split_strategy`、`--test_size`、`--idx_split_file`、`--idx_split_dir`、`--idx_split_prefix`、`--cross_validation`、`--n_splits` |
| 优化 | `--epochs`、`--patience`、`--batch_size`、`--lr`、`--pos_weight` |
| 损失 | `--loss_type`、`--loss_gamma`、`--loss_alpha` |
| 架构 | `--hidden_dim`、`--protein_self_attn_layers`、`--ligand_self_attn_layers`、`--cross_attn_layers`、`--num_heads`、`--fc_hidden_dims`、`--dropout_rate`、`--max_protein_len`、`--max_ligand_len` |
| 运行 | `--seed`、`--gpu`、`--run_name`、`--output_dir`、`--tensorboard_dir` |

`--shuffle_labels` 使用打乱的标签训练，用作负向对照。

---

## 7. 可解释性框架

### 7.1 设计规则

本工具集遵循一组约定，以保证结论可靠；它们适用于下文所有脚本。

1. **不同模型的注意力幅度不可比较。** 注意力块之后有归一化层吸收了 logit 尺度，
   因此 softmax 温度实际上是自由的。跨 checkpoint 比较应使用**秩结构**
   （Spearman 相关、top-k 重叠、argmax 位置），而不是熵、Gini 或绝对质量。
2. **每个蛋白只在一个折中验证。** 逐蛋白的*跨折*可复现性在结构上不可行；
   请改用*跨 seed*估计。
3. **每个区域结论都需要两行。** 同时报告原始谱与位置先验残差化后的谱，否则通用
   的位置模板会伪装成残基特异信号。
4. **零模型必须说明。** 块大小、抽样次数与分位数规则都会改变零分布宽度。请使用
   `regional_statistics.py` 中的共享辅助函数，而不是在各脚本中重复实现。
5. **区分“结构”与“信息”。** 有效秩高只说明表示分散，并不说明这种分散具有预测性。
   请把基于方差的量与被标签的量并列报告。

### 7.2 注意力抽取

`attention_extraction.py` 是唯一实现；两个根目录 CLI 是薄封装。

```bash
# 单个 checkpoint 的蛋白自注意力
python extract_self_attention.py --model runs/demo_cv_*/ --fold 1

# 蛋白交叉注意力（配体 → 残基）
python extract_cross_attention.py --model runs/demo_cv_*/ --fold 1

# 配体层面注意力
python extract_cross_attention.py --target ligand --model runs/demo_cv_*/
```

共享选项控制归约方式：

| 选项 | 取值 | 含义 |
|---|---|---|
| `--aggregation` | `max`、`mean` | 归约 key 轴 |
| `--head_reduction` | `mean`、`max` | 归约注意力头 |
| `--layer_reduction` | `mean`、`last` | 归约层 |

多 checkpoint 与 CV 感知抽取请使用 `tools/extract_multi_attention.py`。它只使用
未在该蛋白上训练过的折模型打分，按 `(seed, fold)` 写出 shard，并支持：

- `protein_self`、`protein_cross`、`ligand_cross`、`ligand_self`；
- 头/层归约、全 VOC 聚合与逐层 dump；
- 随机初始化与打乱标签的对照模式；
- 批量抽取与可续跑 shard。

阅读输出时需要记住的实现事实：

- 逐残基 **OR 重要性**应使用 `ligand_cross` 方向（query = 配体 token，
  key = 蛋白残基），并对*真实*配体长度取平均。对 padding 长度平均会使谱依赖
  padding 约定。
- 自注意力抽取仍需传入一个配体张量以满足 forward 签名；单元素占位在数学上安全，
  因为自注意力的 key/value 只依赖蛋白侧。
- 只有序列的真实（由掩码导出的）长度有意义；聚合前须移除 padded 位置。

### 7.3 聚合与可复现性

- `tools/aggregate_attention.py` 把逐折 shard 转为逐蛋白谱，支持层 / 头 / VOC
  归约。
- `tools/attention_reproducibility.py` 区分三种方差来源：配体采样噪声（把阳性
  配体集合对半切）、训练划分噪声（同 seed 不同折）与 seed 噪声；还提供保持谱自
  相关结构的循环移位零模型。

### 7.4 区域统计

`tools/regional_statistics.py` 是可复用统计核心，提供：

- `pearson`、`spearman`；
- `block_mean(..., mode="floor" | "ceil")`；
- `circular_shift`；
- `relative_position_hist`；
- `position_prior_control` —— 用模型级位置先验除谱，得到残差谱；
- `scale_scan` 与 `summarize_scan` —— 窗口大小曲线；
- `spearman_brown` 与 `consensus_diagnostics` —— 信度校正；
- `load_attention`、`load_attention_layers`、`make_figure`。

该模块带 `--selftest` 模式；修改任何统计函数后请运行它。

相关工具：

- `tools/region_segmentation.py` —— 带移位与错配零模型的无监督分段发现；
- `tools/reference_frame_profile.py` —— 把谱投影到统一残基轴，并报告逐残基覆盖率。

### 7.5 表示与容量

| 问题 | 工具 |
|---|---|
| readout 实际使用了多少维？ | `tools/effective_rank.py`（方差参与比） |
| 有多少方向携带标签信息？ | `tools/discriminative_rank.py`（`d_eff` vs `d_disc`，带零模型） |
| 配体身份在哪一层线性可分？ | `tools/linear_probe.py` |
| 交叉注意力方向是否编码配体身份？ | `tools/protein_cross_probe.py`（结构 / 权重 / 贡献） |
| 能否从注意力指纹读出身份？ | `tools/ligand_identity_simple.py` |
| 模型携带多少 bit？ | `tools/info_theory_probe.py`（AUROC → bits、标签熵） |
| 瓶颈在容量还是表示？ | `tools/factorial_interaction.py`（容量匹配 2×2） |
| 标签信息在哪进、在哪出？ | `tools/layerwise_information.py` |
| 哪条内部通路携带信号？ | `tools/pathway_patching.py` |

`discriminative_rank.py` 与 `layerwise_information.py` 都需要零模型基线：方差
参与比天然偏大，分箱互信息也有正偏。请使用内置零模型重复并报告校正后的值。

### 7.6 行为探针与归因

- `tools/occlusion_attribution.py` —— 在残基上滑动窗口，测量输出变化，写出逐残基
  效应谱。
- `tools/occlusion_region_profile.py` —— 无需重算遮挡，在区域层面检验遮挡效应的
  一致性。
- `tools/cross_metric_convergence.py` —— 比较注意力与遮挡；两者由独立机制计算，
  因此一致时可以作为注意力指向模型实际使用位置的证据。
- `tools/attention_counterfactual.py` —— 固定一侧、替换配体或蛋白，检验注意力谱
  是否按预期变化。
- `tools/ligand_swap_probe.py` —— 在蛋白内部置换配体并测量预测概率变化，从而
  区分“注意力没读配体”与“模型没用配体”。

### 7.7 评估与报告

- `tools/cv_report.py` —— 从 `oof_preds.csv` 重建全部指标并附百分位 bootstrap
  置信区间。支持逐样本、逐组与逐折重采样，并可合并多个 seed。对分组划分，按
  组（蛋白或配体）重采样才是诚实做法。
- `tools/paired_auc_bootstrap.py` —— 配置间配对、按折分层的 ΔAUC。
- `tools/split_stats.py` —— 各折统计与跨折泄漏审计。
- `tools/performance_figures.py` —— 汇总表与 ROC/PR 曲线。

### 7.8 可视化与导出

- `tools/attention_analyzer.py` —— 从 pickle dump 生成热图与逐蛋白聚合。
- `tools/apply_attention_to_pdb.py` —— 把逐残基分数写入 PDB B-factor 列，便于
  结构查看器查看。
- `tools/reference_frame_profile.py` 提供比较不同长度受体谱所需的比对机制。

### 7.9 当前限制与路线图

框架目前已可用于上述能力：共享统计与探针实现位于 `crossvoi/`，`tools/` 脚本是
薄兼容 CLI，输出遵循版本化 schema，CPU 测试覆盖核心、指标、导入结构与 toy 端到端
流程（`tests/`）。对具体根目录实现的访问只通过两个小桥接点：`crossvoi/core/model.py`
（模型类与 checkpoint 加载）与 `crossvoi/core/encoders.py`（特征提取器）；没有探针
直接导入旧版 `models.py` / `utils.py`。GitHub Actions 在每次 push 与 pull request
时运行 CPU 测试。

以下通用化工作仍在进行，记录于 [`docs/REFACTOR_PLAN.md`](docs/REFACTOR_PLAN.md)：

- 可配置参考轴之外的任意参考轴；
- 用 run 注册表 / manifest 替代目录名 glob；
- 所有探针统一使用共享的零模型与 bootstrap 实现；
- 统一的报告模板与可机器检查的报告 lint；
- 面向蛋白 × 配体之外任务的 modality-A/B 抽象。

在这些完成之前，涉及参考轴或项目特定目录的脚本仍把这些选择保留为显式 CLI 参数。

---

## 8. 数据与产物策略

本仓库只包含**代码与文档**。以下内容故意排除在外，需在本地生成或挂载：

| 产物 | 获取方式 |
|---|---|
| 原始数据集 CSV | 提供符合 §4 的自己的文件 |
| 特征缓存（`*.npz`） | `data2feature.py` |
| 预训练编码器 | `tools/download_models.py`（下载到 `feature_models/`） |
| 划分文件 | `train.py`（内置划分）或 `tools/make_similarity_split.py` / `tools/make_ligand_split.py` |
| 相似度对缓存 | 划分构建工具自动生成于 `.cache/` |
| checkpoint 与 run 目录 | `train.py`，或通过 `tools/hf_checkpoint.py` 获取已发布的 Hub 仓库 |
| model card 与 Hub 包 | `tools/publish_checkpoints.py` |
| 注意力 shard | `tools/extract_multi_attention.py` |
| 报告与图 | 重新运行对应工具 |

本地产物放在包树之外（开发布局中位于仓库根 `local_artifacts/` 目录）。从 Hub
下载的 checkpoint 默认放在 `models/hf/`。仓库提供 `.gitignore`，避免缓存、
checkpoint、日志与生成的划分被意外提交。

训练好的 checkpoint 通过 HuggingFace Hub 模型仓库共享，不通过 git。
`tools/hf_checkpoint.py` 把 run 目录（或 `hf://<owner>/<repo>[/<run_name>]` 规格）
获取到本地缓存，并提供 `resolve_run_dir` / `resolve_runs_root` /
`fold_checkpoints` 辅助函数；`tools/publish_checkpoints.py` 校验并上传本地 run
目录，同时附带 `config.json`、原始 `metrics.json`、`folds.json` 与（可选，
`--include-predictions`）OOF 预测 CSV 及 model card。评估与多折探针工具可直接在
`--run_dir` 与 `--runs_root` 中使用 `hf://` 规格。

---

## 9. 复现清单

1. 用 `tools/download_models.py` 一次性下载编码器。
2. 用 `tools/test_feature_calls.py` 验证特征提取器。
3. 用 `data2feature.py` 构建特征缓存。
4. 选择划分策略；如需分组安全的估计，在训练前生成聚类划分。
5. 训练、抽取与评估步骤保持 seed 一致。
6. 用 `tools/cv_report.py` 汇总 CV run；分组划分时使用按组 bootstrap。
7. 修改任何统计辅助函数后运行 `tools/regional_statistics.py --selftest`。

---

## 10. 许可与第三方组件

本项目采用 MIT 许可，见 [`LICENSE`](LICENSE)。`utils.py` 使用的预训练编码器在
首次使用时从各自上游仓库下载，仍受其各自许可约束；这里除了下载加载代码之外不分发
任何权重。使用相应特征前请查阅上游许可（ProtT5、ESM-2、ProtBERT、ChemBERTa-2、
MolFormer、Morgan/RDKit）。
