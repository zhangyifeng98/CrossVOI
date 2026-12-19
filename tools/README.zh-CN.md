# `tools/` —— 分析与诊断脚本索引

[English](README.md) | **简体中文**

本目录是模型无关的分析层，位于训练好的 CrossVOI checkpoint（或 checkpoint 目录）
之上。`train.py` 不导入这里的任何代码；各工具均手动运行。

每个工具都以命令行参数接收输入与输出路径。存在默认值时，默认值指向开发布局，在
新数据集上使用框架时应当覆盖它们。工具本身不会把生成文件写回源码树。

---

## 0. 约定

| 项目 | 约定 |
|---|---|
| Python | 使用项目环境（训练模型所用环境中的 `python` / `python3`） |
| 设备 | 注意力/探针工具需要 GPU；统计与报告工具可在 CPU 上运行 |
| Checkpoint | 包含 `fold_<k>.pt` 的 run 目录、单个 checkpoint 文件，或 `hf://<owner>/<repo>[/<run_name>]` 规格（由 `hf_checkpoint.py` 解析） |
| 架构配置 | 从 run 的 `metrics.json` 读取；仅在缺失时用 `--arch` 覆盖 |
| 真实序列长度 | 始终由掩码导出，绝不使用补齐后的张量长度 |
| 注意力归约 | 任何报告中都明确写出层 / 头 / key 轴的归约方式 |

### 分析规则

1. **不同模型之间的注意力幅度不可比较。** 归一化层吸收了 logit 尺度，因此不同
   checkpoint 的 softmax 温度实际上是自由的。应比较秩结构（Spearman、top-k 重叠、
   argmax 位置），而不是熵、Gini 或绝对质量。
2. **每个蛋白只在一个折中验证。** 逐蛋白的跨折可复现性在结构上不可行；请使用跨
   seed 估计。
3. **每个区域结论都需要两行。** 同时给出原始谱与位置先验残差化后的谱。

针对探针与零模型的额外要求：

- 说明块大小、抽样次数与分位数规则；
- 基于方差的秩与分箱互信息必须给出零模型基线；
- 不要把“注意力没有读到 X”当作“模型没有使用 X”——需单独测量预测层。

---

## 1. 特征与划分准备

| 脚本 | 用途 | 设备 |
|---|---|---|
| `download_models.py` | 下载预训练的蛋白 / 配体编码器到 `feature_models/` | CPU |
| `test_feature_calls.py` | 在单个样本上冒烟测试 `utils.py` 中每个特征提取器 | CPU/GPU |
| `make_similarity_split.py` | 按序列相似度聚类的 `idx,dataset` 划分文件 | CPU |
| `make_ligand_split.py` | 按配体相似度聚类的 `idx,dataset` 划分文件 | CPU |
| `folds_json_to_idx_csv.py` | 把 run 的 `folds.json` 转换为外部划分 CSV | CPU |
| `split_stats.py` | 各折统计与跨折泄漏审计（只读） | CPU |

`make_similarity_split.py` 与 `make_ligand_split.py` 会把两两相似度矩阵缓存在
`.cache/` 下。缓存以唯一序列或配体集合的指纹为键，因此数据变化时旧缓存会被拒绝
而不会被静默复用。

---

## 2. 注意力抽取与聚合

| 脚本 | 用途 | 设备 |
|---|---|---|
| `extract_multi_attention.py` | 跨所有 CV checkpoint 抽取每个唯一蛋白的逐残基注意力，每个 `(seed, fold)` 一个 shard | GPU |
| `aggregate_attention.py` | 把 shard 转为逐蛋白谱 | CPU |
| `attention_reproducibility.py` | 配体采样、划分与种子方差；循环移位零模型 | CPU（可选 GPU） |
| `attention_analyzer.py` | 从 pickle dump 生成热图与逐蛋白聚合 | CPU |

`extract_multi_attention.py` 支持：

- `protein_self`、`protein_cross`、`ligand_cross`、`ligand_self`；
- 头 / 层归约与逐层 dump；
- 全 VOC 聚合；
- 随机初始化与打乱标签的负向对照；
- 可续跑的批量抽取。

实现说明：

- 逐残基 OR 重要性使用 `ligand_cross`（query = 配体 token，key = 蛋白残基），并
  对真实配体长度取平均。
- 自注意力抽取传入的“另一模态”单元素占位仅为满足 forward 签名；自注意力输出
  不依赖它。
- 聚合前移除 padded 位置。

---

## 3. 区域统计与参考轴

| 脚本 | 用途 | 设备 |
|---|---|---|
| `regional_statistics.py` | 可复用统计核心：相关系数、块均值、循环移位、位置先验控制、尺度扫描、信度校正 | CPU |
| `reference_frame_profile.py` | 把任意谱投影到统一残基轴，并报告逐残基覆盖率 | CPU |
| `region_segmentation.py` | 带移位 / 错配零模型的无监督分段发现 | CPU |

修改任何统计辅助函数后，请运行
`python tools/regional_statistics.py --selftest`。

位置先验是**模型级**的（该模型评分过的所有蛋白的均值），因此来自不同模型的
残差谱不能直接相减。

---

## 4. 表示、容量与信息流

| 脚本 | 用途 | 设备 |
|---|---|---|
| `effective_rank.py` | readout 表示的方差参与比 | GPU |
| `discriminative_rank.py` | `d_eff` 与标签判别秩的对比，带零模型基线 | GPU |
| `linear_probe.py` | 配体身份的逐层线性可解码性 | GPU |
| `protein_cross_probe.py` | 交叉注意力方向是否编码伙伴身份？（结构 / 权重 / 贡献） | GPU |
| `ligand_identity_simple.py` | 身份相似度分布与二选一强制选择 readout | CPU |
| `info_theory_probe.py` | 把 AUROC 或 OOF 预测转为 bits，与标签熵、Fano 界比较 | CPU |
| `layerwise_information.py` | 逐层 `(d_eff, I(Z;Y))` 轨迹，含行级与分组划分 | GPU |
| `pathway_patching.py` | 通路级激活替换与残差流核算 | GPU |
| `factorial_interaction.py` | 容量匹配的 2×2 设计（表示 × 注意力） | GPU |
| `prott5_attention.py` | 冻结蛋白编码器的逐残基自注意力 | GPU |

本组报告规则：

- 有效秩高说明表示分散，不说明这种分散具有预测性。方差型与信息型秩需并列报告。
- 分箱互信息有正偏；应减去内置零模型。
- 对 `layerwise_information.py`，`row` 与 `group_*` 模式回答不同问题（“是否存在
  标签信息？”与“是否能泛化到未见实体？”）。不要在同一结论中混用。
- 通路恢复值是局部线性化量，其绝对值没有意义。在替换归因下未参与的通路结构性
  地为 0。

---

## 5. 行为探针与归因

| 脚本 | 用途 | 设备 |
|---|---|---|
| `occlusion_attribution.py` | 残基级遮挡对输出的影响 | GPU |
| `occlusion_region_profile.py` | 遮挡效应的区域级一致性（只读） | CPU |
| `cross_metric_convergence.py` | 检验注意力与遮挡是否一致 | CPU |
| `attention_counterfactual.py` | 替换配体或蛋白并检验注意力敏感性 | GPU |
| `ligand_swap_probe.py` | 测量*预测*对配体身份的依赖程度 | GPU |

遮挡与注意力由独立机制计算，因此区域级一致才是有意义的证据，单独注意力不是。

---

## 6. 评估与报告

| 脚本 | 用途 | 设备 |
|---|---|---|
| `cv_report.py` | 从 out-of-fold 预测重建全部 CV 指标并附 bootstrap 置信区间 | CPU |
| `paired_auc_bootstrap.py` | 配置间配对、按折分层的 ΔAUC | CPU |
| `performance_figures.py` | AUROC / AUPRC 汇总表与曲线 | CPU |
| `eval_independent_test.py` | 用某个 CV run 的各折 checkpoint 在外部测试集上评分 | GPU |

`cv_report.py` 支持逐样本、逐组与逐折重采样。对分组划分，应按划分的组键（蛋白
或配体）重采样；对单行重采样会使区间过窄。

---

## 7. 诊断与可视化

| 脚本 | 用途 | 设备 |
|---|---|---|
| `apply_attention_to_pdb.py` | 把逐残基分数写入 PDB B-factor 列 | CPU |

---

## 8. 最小工作流

```bash
# 1. 特征
python data2feature.py --input_csv data/dataset.csv \
  --output_path data/dataset_features.npz \
  --protein_model prot_t5 --ligand_model chemberta2 \
  --protein_pooled false --ligand_pooled false

# 2. 训练 CV 网格
python train.py --dataset_path data/dataset.csv \
  --feature_cache_path data/dataset_features.npz \
  --split_strategy random --cross_validation --n_splits 5 \
  --run_name cv_demo --gpu 0

# 3. 带不确定性的评估
python tools/cv_report.py --runs_root runs --pool_seeds \
  --dataset_path data/dataset.csv --out_dir reports/cv_demo

# 4. 注意力抽取（多 checkpoint）
python tools/extract_multi_attention.py --runs_root runs \
  --out_dir extracted_attention --seeds 1 2 3 4 5 --gpu 0

# 5. 聚合与统计
python tools/aggregate_attention.py --attn_root extracted_attention
python tools/regional_statistics.py --selftest
python tools/regional_statistics.py --prefix extracted_attention
```

`_instr_common.py` 已退役：共享的加载、批处理、hook 与指标实现现位于 `crossvoi`
包（`crossvoi/core`、`crossvoi/metrics`）。已迁移的探针在此保留原命令行，作为
`crossvoi.probes.*` 的薄封装（`pathway_patching`、`discriminative_rank`、
`info_theory_probe`、`occlusion_attribution`、`layerwise_information` 等）；属于
核心 schema 契约的探针还会输出版本化的 `SUMMARY.json` / `run_meta.json`。

---

## 9. Checkpoint 分发（HuggingFace）

| 脚本 | 用途 | 设备 |
|---|---|---|
| `hf_checkpoint.py` | 从 Hub 模型仓库解析 / 获取 run 目录或整个仓库；库函数（`parse_hf_spec`、`fetch_run`、`fetch_repo`、`resolve_run_dir`、`resolve_runs_root`、`fold_checkpoints`、`select_checkpoint`）+ CLI | CPU |
| `publish_checkpoints.py` | 校验本地 run 目录，生成 `config.json`/model card，上传至 Hub 模型仓库 | CPU |

已发布仓库的布局：

```
runs/<run_name>/
  config.json     # 归一化后的 arch / model_hparams / encoders / threshold / split
  metrics.json    # 原始训练指标（或最小合成的版本）
  fold_<k>.pt     # state_dict checkpoint（fold_1.pt ... fold_5.pt）
  folds.json      # CV train/val 行索引（默认上传；可用 --no-folds-json 关闭）
  oof_preds.csv   # 可选，--include-predictions 时上传
  fold_metrics.csv
  fold_<k>_preds.csv
```

每个 run 目录包含全部五折 CV checkpoint。单 checkpoint 工具默认使用
`fold_1.pt`，可用 `--fold <k>` 指定；五折评估
（`eval_independent_test.py --run_dir hf://...`）与多折探针
（`extract_multi_attention.py`、`ligand_swap_probe.py`、
`occlusion_attribution.py` 的 `--runs_root hf://<owner>/<repo> --split <split>`）
会加载全部 `fold_*.pt`，并依赖 `folds.json`。`cv_report.py` 同样接受
`--runs_root hf://<owner>/<repo>` 与 `--run_dir hf://...`。
`attention_extraction.py` 中的 `--model`（以及
`extract_self_attention.py` / `extract_cross_attention.py`）接受
`hf://<owner>/<repo>[/<run_name>]`。下载文件默认缓存于
`models/hf/<owner>__<repo>/`（可用 `--cache-root` 或 `CROSSVOI_HF_CACHE` 覆盖）；
`--local-files-only` 跳过网络访问。

发布时先 dry-run（`--dry-run --staging-dir tmp/hf_staging`）校验权重并检查
model card，再去掉 `--dry-run` 并携带 Hub token（`hf auth login` 或 `HF_TOKEN`）
重跑。发布完整五折 CV 划分时建议加 `--include-predictions`，这样 CV 报告与配对
AUC 工具也能直接读取 Hub 包。除非传入 `--include-metrics`，生成的卡片不含指标表。
