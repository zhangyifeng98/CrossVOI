# 架构与仓库结构

[English](ARCHITECTURE.md) | **简体中文**

本文是仓库的地图：每一层的职责、模块之间允许怎样依赖、新增代码应该放在哪里。
内容描述重构后的当前结构；重构过程记录见 [`REFACTOR_PLAN.md`](REFACTOR_PLAN.md)。

---

## 1. 分层

仓库自下而上分为四层：

| 层 | 位置 | 职责 |
|---|---|---|
| 参考预测器（被观察的模型） | 根目录脚本（`models.py`、`train.py`、`utils.py`、`data2feature.py` 等） | 训练与运行蛋白–配体交叉注意力模型，作为可工作的参考实现保留。 |
| 框架库 | `crossvoi/` | 可复用的模型无关核心：数据访问、模型适配器、指标、探针、报告。 |
| 薄 CLI | `tools/` | 每个能力一个脚本：解析参数 → 调用 `crossvoi` → 写出产物。 |
| 示例与测试 | `examples/`、`tests/` | CPU 玩具全流程（`examples/toy/`）与自包含检查（`tests/`）。 |

下层不导入上层。`crossvoi/` 全部是普通 Python 代码，不通过 pip 安装，只需把
`project/` 加入 `sys.path` 即可 `import crossvoi`。

---

## 2. 目录结构

```
project/
├── crossvoi/                     # 框架库
│   ├── core/                     # 数据、模型适配器、加载、schema、I/O
│   ├── metrics/                  # 探针共享的数值基础
│   ├── probes/                   # 测量流程
│   └── report/                   # 评估报告、图、导出
├── tools/                        # 薄 CLI（见 tools/README.md）
├── tests/                        # 纯 CPU 的单元、schema 与端到端测试
├── examples/toy/                 # 合成数据 + CPU 全流程 demo
├── docs/                         # 架构、抽取约定、重构记录
├── models.py                     # 参考分类器（PyTorch）
├── train.py                      # 训练 / 交叉验证
├── data2feature.py               # 特征缓存构建
├── utils.py                      # 蛋白 / 配体特征提取
├── attention_extraction.py       # 单 checkpoint 注意力抽取核心
├── extract_self_attention.py     # 单 checkpoint 自注意力 CLI
├── extract_cross_attention.py    # 单 checkpoint 交叉注意力 CLI
├── extract_protein_features.py   # 导出缓存的蛋白特征为 CSV
├── search_threshold.py           # 决策阈值搜索
├── run_batch_tasks.py            # 多 GPU 网格启动
├── .github/workflows/ci.yml      # CPU CI
├── requirements.txt
└── LICENSE
```

---

## 3. 模块地图

### 3.1 `crossvoi/core/` —— 基础层

| 模块 | 职责 |
|---|---|
| `adapter.py` | `ModelAdapter`：探针与模型之间的 hook 层（命名注意力流、中间激活、readout 捕获），以及掩码 / 池化辅助（`true_length`、`pool`、`get_batch`）。 |
| `model.py` | run 发现、架构配置解析、checkpoint 加载（`load_model`、`build_model`），以及通往 `models.py` 的唯一桥接点。 |
| `data.py` | 特征缓存加载、标签、按蛋白划分的正/负配体集合、显示标签。 |
| `attention_io.py` | 已抽取注意力 shard 的共享读取函数。 |
| `schema.py` | 版本化输出 schema（`SCHEMA_VERSION = "1.0"`）与溯源 manifest（`run_meta.json`）。 |
| `artifacts.py` | JSON / manifest 输出辅助。 |
| `encoders.py` | 对根目录 `utils.py` 特征提取器的延迟导入桥接。 |
| `splits.py` | 把 `folds.json` 转换为外部 `idx,dataset` CSV。 |
| `sequence_split.py`、`ligand_split.py` | 按序列 / 配体相似度聚类的划分构建。 |
| `hf_checkpoint.py`、`publish_checkpoints.py` | HuggingFace Hub checkpoint 下载 / 校验 / 上传；`hf://` run 目录与整仓库 `--runs_root` 解析（`fetch_run`、`fetch_repo`、`resolve_run_dir`、`resolve_runs_root`、`fold_checkpoints`）。 |
| `model_download.py` | 预下载预训练编码器。 |
| `feature_smoke.py` | 所有特征提取器的冒烟测试。 |
| `progress.py` | 无依赖进度条。 |

### 3.2 `crossvoi/metrics/` —— 共享数值

| 模块 | 职责 |
|---|---|
| `rank.py` | 有效秩、各向异性、两两余弦。 |
| `info.py` | 熵、binormal 与分箱互信息、岭回归 out-of-fold 分数。 |
| `stats.py` | 相关系数、谱形状统计、`classification_metrics`。 |
| `bootstrap.py` | 百分位 bootstrap 与配对 bootstrap 差值。 |
| `nulls.py` | 置换零模型与箱式平滑。 |
| `scales.py` | 窗口尺度变换、秩相关、循环移位零模型汇总。 |

每个统计量在这里只有一份定义；探针与报告都从这里导入，不在本地重复实现。

### 3.3 `crossvoi/probes/` —— 测量

| 组 | 模块 |
|---|---|
| 注意力抽取 / 聚合 | `attention_extract`、`attention`、`reproducibility`、`attention_analyzer` |
| 区域统计 / 参考轴 | `regional`、`region_segmentation`、`reference_frame` |
| 表示 / 容量 | `representation`、`discriminative`、`information`、`linear_probe`、`protein_cross`、`ligand_identity`、`info_theory`、`factorial`、`encoder_attention` |
| 行为 / 归因 | `occlusion`、`occlusion_region`、`convergence`、`counterfactual`、`ligand_swap`、`pathway` |
| 评估辅助 | `paired_auc` |

每个探针都提供普通函数（输入数据为特征缓存、已抽取 shard 或 `ModelAdapter`，
返回 numpy / pandas / 可 JSON 序列化的值），以及供 `tools/` 薄 CLI 调用的
`run(...)` 入口。

### 3.4 `crossvoi/report/` —— 报告

| 模块 | 职责 |
|---|---|
| `cv_report.py` | 从 out-of-fold 预测重建 CV 指标、bootstrap 置信区间、配对 ΔAUC、划分审计。 |
| `independent_test.py` | 用某个 run 的各折 checkpoint 在外部测试集上评分。 |
| `split_stats.py` | 各折统计与跨折泄漏审计。 |
| `figures.py`、`tables.py`、`export.py` | 曲线、汇总表、PDB / CSV 导出辅助。 |

---

## 4. 导入规则

1. **旧模块的访问只保留两个桥接点。**
   - 只有 `crossvoi/core/model.py` 导入 `models.py`；
   - 只有 `crossvoi/core/encoders.py` 导入 `utils.py`（延迟导入，因为 `utils.py`
     会加载 transformers / rdkit）。
   `crossvoi/` 中其它模块一律使用 `crossvoi.core.*`；该规则由
   `tests/test_core.py::test_no_legacy_imports_in_library` 强制检查。
2. **tools 只做薄封装。** `tools/` 下的脚本只负责解析参数、调用对应的
   `crossvoi.probes.*` / `crossvoi.core.*` / `crossvoi.report.*` 入口，并定义
   `main(argv=None) -> int`。分析逻辑不放在 `tools/`。
3. **`crossvoi/` 不导入 `tools/` 或根目录脚本**（上述两个桥接点除外）。
4. **探针返回数据，CLI 写产物。** 库函数返回普通值；文件布局、manifest 与控制台
   输出由探针的 `run(...)` 和工具封装处理。输出路径一律为显式 CLI 参数。

---

## 5. 数据流

```
CSV + 编码器
    │  data2feature.py
    ▼
特征缓存 (*.npz) ────────────────────┐
    │                                │
    │  train.py                      │
    ▼                                ▼
runs/<run_name>/                 tools/extract_multi_attention.py
  fold_<k>.pt  metrics.json         │  每个 (seed, fold) 一份注意力 shard
  folds.json   oof_preds.csv        ▼
                                 shards/*.npz
                                    │
              ┌─────────────────────┼─────────────────────┐
              ▼                     ▼                     ▼
     tools/aggregate_attention  regional_statistics   probes（occlusion、
     reports/…                  reproducibility       representation 等）
              │
              ▼
     tools/cv_report.py / performance_figures.py / apply_attention_to_pdb.py
```

`runs/<run_name>/metrics.json` 保存架构配置，探针因此可以只凭 checkpoint
恢复模型而无需额外参数。每个 run 目录包含全部五折 CV checkpoint
（`fold_1.pt` ... `fold_5.pt`）、`folds.json`（train/val 索引），以及可选的
`oof_preds.csv` / `fold_metrics.csv`；同样的布局会发布到 HuggingFace Hub，工具
可直接通过 `--model` / `--run_dir` 使用 `hf://<owner>/<repo>[/<run_name>]`，或
通过 `--runs_root` 使用 `hf://<owner>/<repo>`。

---

## 6. 输出契约

五个核心输出在 `crossvoi/core/schema.py` 中拥有版本化 schema
（`SCHEMA_VERSION = "1.0"`）：

| Schema | 写入者 |
|---|---|
| `attention_profile` | `aggregate_attention` |
| `layerwise_trajectory` | `layerwise_information` |
| `rank_summary` | `effective_rank` |
| `pathway_recovery` | `pathway_patching` |
| `occlusion_profile` | `occlusion_attribution` |

核心探针写出 `SUMMARY.json`（按 schema 校验）、`run_meta.json`（溯源：命令、
输入、配置、环境、口径约定）及其数据表。其它探针不受固定字段契约约束，但在使用
共享 manifest 辅助时同样写出 `run_meta.json`。

---

## 7. 测试与 CI

| 检查 | 命令 |
|---|---|
| 字节编译 | `python -m compileall -q crossvoi tools tests examples` |
| 核心指标、适配器、结构 | `python tests/test_core.py` |
| schema 校验 | `python tests/test_schema.py` |
| 区域统计自检 | `python tools/regional_statistics.py --selftest` |
| toy 端到端全流程（CPU，约 30 秒） | `python tests/test_toy_pipeline.py` |

`.github/workflows/ci.yml` 在每次推送到 `main` / `refactor` 及 pull request 时
运行上述全部检查。测试既不需要 GPU，也不需要下载权重；`examples/toy/` 下的合成
数据已入库专供使用。

---

## 8. 新增代码的放置

- **新指标 / 统计量**：加入 `crossvoi/metrics/` 对应模块，并在
  `tests/test_core.py` 补一个小测试。
- **新探针**：在 `crossvoi/probes/<name>.py` 实现可复用逻辑（使用
  `crossvoi.core.adapter.ModelAdapter` 与 `crossvoi.metrics.*`），在 `tools/`
  新增带 `main(...)` 的薄 CLI，并用 `crossvoi.core.schema.build_manifest`
  记录溯源。若属于核心输出，把 schema 加入 `CORE_SCHEMAS` 并在
  `tests/test_schema.py` 补测试。
- **新模型架构**：扩展 `crossvoi/core/model.py` 与
  `crossvoi/core/adapter.py`，让探针继续只面对适配器接口。
- **新文档**：中英文版本并排放置（`X.md` / `X.zh-CN.md`），顶部加语言切换链接。
