# Refactor plan — CrossVOI as an interpretability dry-lab framework

> 状态：P0–P4 已完成（2026-12-19）；本文件保留为设计与决策记录。
> 本文档前半部分是给维护者看的精炼总结，后半部分是施工时的细节参考。
> 论文专用的 `paper_revision/` 路径只存在于开发工作区，不属于本开源仓库。

---

## 0. TL;DR（给维护者）

**定位**：一个可复现的干实验平台——提供一个 VOI 预测模型作为参考实现（被观测对象），
在其上提供分层、可扩展的探测工具（注意力、表征几何、信息流、归因、容量与信息论指标），
用来研究模型内部的信息流动、特征分布与伪影。**预测模型是次要的，探测框架是主要的。**

**问题**：`project/tools/` 63 个脚本平铺，其中大量是论文特定结论的一次性核查脚本；
脚本之间几乎不复用代码（仅 4 个 import `_instr_common.py`）；缺少库层和稳定接口，
二次开发只能复制脚本改。

**方案**：论文专用脚本迁出到 `paper_revision/code/tools/`（不删除）；
`project/` 抽出公共库（`core/` + `probes/` + `metrics/` + `report/`），
现有 CLI 退化为薄壳；统一输出 schema 与最小测试集；README 重写定位。

```mermaid
flowchart LR
    subgraph Before["现状 project/"]
        B0["根目录主链路<br/>models.py / train.py / attention_extraction.py"]
        B1["tools/ 63 个脚本<br/>平铺 · 各自加载 checkpoint<br/>各自实现 bootstrap / null / 输出"]
        B2["论文专用脚本混在其中<br/>t1_vs_b_* / audit_* / OR51E2 参照系"]
        B0 --> B1
        B1 --> B2
    end

    subgraph After["目标 project/"]
        A0["crossvoi/ 包<br/>core/ · probes/ · metrics/ · report/"]
        A1["薄 CLI 入口<br/>（保留 tools/ 兼容旧命令）"]
        A2["examples/ · docs/ · tests/"]
        A1 --> A0
        A2 --> A0
        A0 --> A1
    end

    B2 -- "迁出（不删除）" --> P["paper_revision/code/tools/<br/>27 个论文专用脚本"]
    Before -- "P0–P4 重构" --> After
```

**分阶段**（详见 §5）：

| 阶段 | 内容 | 是否改代码 |
|---|---|---|
| P0 | 迁移 27 个论文专用脚本到 `paper_revision/code/tools/`，同步文档 | 只移动文件 |
| P1 | 抽公共库（adapter / checkpoint 解析 / hook / 统计与零模型 / 输出格式），改 3–4 个代表探针验证 | 是 |
| P2 | 统一输出 schema、manifest 记录、最小测试集 | 是 |
| P3 | 其余探针逐个迁移到库；`_instr_common.py` 退役 | 是 |
| P4 | README 重写定位；toy 示例补「提取 → 指标 → 报告」全流程 | 文档 + 示例 |

**已定**（详见 §7）：论文脚本迁往 `paper_revision/code/tools/`；不做安装包（`project/crossvoi` 目录 +
路径引导）；保留工具 CLI 参数兼容并统一命名；保留 `predict.py`；
标准指标集采用「固定核心子集 + 允许扩展」折中（§7.2）。

---

## 1. 定位（目标叙事）

- 核心：在 VOI 模型上做**干实验**——逐层提取信号、计算指标、做对照，
  评估信息流动与特征分布状态；
- 底座：一个可运行的 VOI 预测模型（CrossVOI），作为被观测对象和基线；
- 面向二次开发：别人可以换模型/换数据接入框架，或写新探针，而不是复制脚本；
- 可复现：固定命令 + 固定输出格式 + toy 冒烟路径。

目前代码能力已基本覆盖上述内容，但组织方式（平铺脚本 + 无库边界 + 论文痕迹）
没有体现这个定位，这是重构要解决的核心问题。

---

## 2. 现状诊断

数字（2026-12-16 统计，`project/tools/*.py` 共 63 个）：

| 类别 | 数量级 | 说明 |
|---|---|---|
| 共享/内部 | 5 | `_instr_common.py`（仅被 4 个脚本 import）、`hf_checkpoint.py`、`publish_checkpoints.py`、`download_models.py`、`test_feature_calls.py` |
| 数据/切分 | 3 | 相似性切分、folds 格式转换 |
| 注意力提取与可靠性 | 8 | 提取、聚合、复现性、区域统计、参照系、区段发现 |
| 表征/信息流 | 10 | 有效秩、判别秩、线性探针、逐层 MI、通路 patching、信息论换算等 |
| 行为探针 | 4 | 遮挡、反事实、置换、跨指标收敛 |
| 评估/报告/导出 | 6 | CV 报告、配对 bootstrap、独立测试集、图/表、PDB 导出 |
| 论文专用（迁出） | 27 | 针对特定论文结论/对照/数据的一次性核查脚本 |

主要结构问题：

1. **几乎不复用代码**：checkpoint 加载、attention hook、掩码处理、null 模型、
   bootstrap、CSV/Markdown 输出在几十个脚本里各写一份；
   零模型实现散在 6 个脚本 + 3 个新工具各自内置。
2. **概念重叠的入口**：单检查点提取（`extract_self/cross_attention.py`）与
   多检查点提取（`extract_multi_attention.py`）；三四个遮挡/置换/编码器替换脚本
   边界不清，新人不知道哪个是正路。
3. **论文专用路径/结论写死在通用工具里**：默认路径指向 `extracted_attention_poolfix`、
   `runs_poolfix`，出现 `OR51E2`、`t1_vs_b`、具体 seed/日期目录名
   （`build_or51e2_frame` 19 处、`split_stats` 10 处、`reference_frame_profile` 10 处、
   `encoder_vs_model_population` 9 处）。
4. **可复用性止步于 CLI**：没有稳定的 import 接口，也没有统一输出 schema
   （字段名、口径、manifest 记录不统一）。

---

## 3. 工具清单与去向

### 3.1 迁出到 `paper_revision/code/tools/`（27 个，不删除）

**针对特定科学结论的核查（13 个）**

| 脚本 | 针对的问题 |
|---|---|
| `t1_vs_b_shape.py` / `t1_vs_b_residual.py` / `t1_vs_b_temperature.py` / `t1_vs_b_query_geometry.py` | T1 vs B 架构比较 |
| `audit_terminal_coverage.py` / `audit_terminal_geometry.py` | C 端注意力偏好是否伪影 |
| `encoder_vs_model_population.py` | C 端偏好是否继承自蛋白编码器 |
| `compare_shuffle_attention.py` / `compare_randinit_attention.py` / `aggregate_shuffle_labels.py` | 标签打乱/随机初始化对照 |
| `check_paired_bootstrap.py` | 核对论文 13 组消融与配对 bootstrap |
| `end_occlusion_compare.py` | B vs A5 遮挡敏感性对比 |
| `length_stratified_auc.py` | B vs A5 长度分桶 AUC |

**针对特定数据/编码器/参照系（10 个）**

| 脚本 | 说明 |
|---|---|
| `build_or51e2_frame.py` | OR51E2 参照系（迁走后 docs 里留「自建参照系」说明） |
| `attention_stability_aligned.py` | 在 OR51E2 轴上的跨 seed 一致性 |
| `sequence_vs_profile_similarity.py` | 论文 B5 补充分析 |
| `plm_decoupling_probe.py` | 探索性探针（注意力 vs 保守性 vs 表征） |
| `protein_encoder_swap.py` / `ligand_encoder_swap.py` / `paired_bootstrap_onehot.py` | 编码器替换消融的配对检验 |
| `build_onehot_features.py` / `build_aacomp_features.py` | 消融特征缓存构造（通用能力后续可作为 `data2feature.py` 选项） |
| `split_robustness_compare.py` | 两种划分下探针/置换结果并列对比 |

**论文报告/出图流水线（4 个）**

| 脚本 | 说明 |
|---|---|
| `build_attention_tables.py` | 读论文图脚本产出的 CSV 生成 `tables.md` |
| `lint_reports.py` | 检查论文 `reports/**/*.md` 的口径/过期数字 |
| `f1_audit.py` | 审计论文报告中所有 F1 数字 |
| `attention_overview.py` | 跨划分总览；默认路径全是开发布局，且与 `cv_report` 重叠 |

> 迁移时在 `paper_revision/code/tools/` 放一个简短 README，记录每个脚本对应的
> 论文结论/图号，避免以后找不到。

### 3.2 留在 `project/` 作为框架核心（35 个）

| 子类 | 脚本 |
|---|---|
| 共享/内部 | `hf_checkpoint.py`、`publish_checkpoints.py`、`download_models.py`、`test_feature_calls.py`（`_instr_common.py` 已于 P3 退役，见 git 历史） |
| 数据/切分 | `folds_json_to_idx_csv.py`、`make_similarity_split.py`、`make_ligand_split.py` |
| 注意力提取与可靠性 | `extract_multi_attention.py`、`aggregate_attention.py`、`attention_reproducibility.py`、`attention_analyzer.py`、`attention_counterfactual.py`、`regional_statistics.py`、`reference_frame_profile.py`、`region_segmentation.py` |
| 表征/信息流 | `effective_rank.py`、`discriminative_rank.py`、`linear_probe.py`、`protein_cross_probe.py`、`ligand_identity_simple.py`、`layerwise_information.py`、`pathway_patching.py`、`factorial_interaction.py`、`info_theory_probe.py`、`prott5_attention.py` |
| 行为探针 | `occlusion_attribution.py`、`occlusion_region_profile.py`、`cross_metric_convergence.py`、`ligand_swap_probe.py` |
| 评估/报告/导出 | `cv_report.py`、`paired_auc_bootstrap.py`、`eval_independent_test.py`、`performance_figures.py`、`split_stats.py`、`apply_attention_to_pdb.py` |

### 3.3 进一步的合并/收敛点（在 P1–P3 中处理）

- `attention_analyzer.py` + `aggregate_attention.py` → 聚合与可视化走同一条路径，
  旧入口保留兼容壳。
- 各类“默认路径指向开发布局”的参数一律去掉默认值或改为必填。
- `_instr_common.py` 的 hook/加载逻辑与散布在各脚本里的 checkpoint 加载、
  掩码与池化、bootstrap、null 模型，统一抽到公共库。
- `reference_frame_profile.py` 保留为「任意参考轴」的通用入口（默认不绑定 OR51E2）。

### 3.4 根目录脚本（本轮不迁移，仅列入后续整理）

保留：`train.py`、`models.py`、`data2feature.py`、`utils.py`、`attention_extraction.py`、
`extract_self_attention.py`、`extract_cross_attention.py`、`extract_protein_features.py`、
`search_threshold.py`、`run_batch_tasks.py`、`_paths.py`、`run_cv_seeds.sh`、`batch_train.sh`。
保留：`predict.py`（推理功能保留，作为预测模型的统一推理入口，重构中逐步整理兼容）。

---

## 4. 目标架构

```
project/
├── crossvoi/                    # 可 import 的框架包（纯目录 + 路径引导，不做 pip 安装包）
│   ├── core/
│   │   ├── data.py              # 特征缓存、数据集、split 读取
│   │   ├── model.py             # ProteinLigandInteractionModel + checkpoint/config 解析
│   │   ├── adapter.py           # ModelAdapter：命名层/张量、hook 挂载点、掩码、池化表示
│   │   └── artifacts.py         # manifest + JSON/CSV 输出 schema、缓存
│   ├── probes/
│   │   ├── attention.py         # 提取 / 聚合 / 复现性（吸收 attention_extraction.py）
│   │   ├── representation.py    # 有效秩、判别秩、线性探针、身份可分性
│   │   ├── information.py       # bits 换算、逐层 MI、通路 patching、析因设计
│   │   ├── attribution.py       # 遮挡、反事实、配体/蛋白置换
│   │   └── controls.py          # 打乱标签 / 随机初始化等零对照构建
│   ├── metrics/
│   │   ├── rank.py  info.py  stats.py  bootstrap.py  nulls.py   # 唯一实现
│   └── report/
│       └── tables.py  figures.py  export.py  lint.py
├── tools/                       # 薄 CLI 入口（兼容现有命令；内部调用 crossvoi）
├── examples/                    # toy 全流程示例
├── docs/                        # 约定、设计说明、本计划
└── tests/                       # 最小测试集（从 regional_statistics --selftest 扩展）
```

两个核心抽象：

1. **ModelAdapter**：任何模型通过适配器暴露“命名层/张量、forward 捕获点、
   输入掩码、池化后表示”。所有探针只面向 adapter，不再依赖 `state_dict` 键名
   或具体 `models.py`（同时解决 README §7.9 的「探针绑死模型实现」缺口）。
2. **Probe 协议**：每个探针是 `(adapter, data, config) → Measurement` 的可调用对象，
   自带 CLI 入口与固定输出字段（JSON 主产物 + 可选 CSV/图）。新探针只需实现协议，
   不必重写加载、缓存、零模型、bootstrap。

建议对外的标准指标集（是否固定待定，说明见 §7.5）：
`attention_profile`、`layerwise_trajectory`、`rank_summary`、`pathway_recovery`、
`occlusion_profile`。

---

## 5. 分阶段路线图与验收标准

| 阶段 | 内容 | 验收标准 |
|---|---|---|
| **P0 分类落地** ✅ 2026-12-19 | 按 §3.1 迁出 27 个论文脚本到 `paper_revision/code/tools/`；更新 `project/README.md`、`project/tools/README.md` 中的索引与节选；不删文件 | `project/` 内不再有论文专用脚本（剩 35 个）；`paper_revision/code/tools/` 有 27 个 + README；编译通过 |
| **P1 公共库抽取** ✅ 2026-12-19 | 建立 `crossvoi/core`、`crossvoi/metrics`：checkpoint/config 解析（复用 `hf_checkpoint` 风格）、`ModelAdapter`、attention hook、掩码/池化、bootstrap、零模型、输出工具 | 3–4 个代表工具（`effective_rank`、`layerwise_information`、`aggregate_attention`、`attention_reproducibility`）改为「库函数 + 薄 CLI」，结果与旧脚本数值一致；已用 toy golden 基线逐文件核对（`effective_rank` 的 `mean_pairwise_cosine` 采样列为随机量，其余逐字节一致） |
| **P2 输出规范与测试** ✅ 2026-12-19 | 新增 `crossvoi/core/schema.py`：5 个核心输出的版本化 schema（`summary`/`config` 必填键、记录字段、必需表列、口径 `conventions`）+ `build_manifest`/`write_manifest` 统一写 `run_meta.json` + `validate_summary`/`validate_tables`；P1 已迁移探针（`attention_profile`、`rank_summary`、`layerwise_trajectory`）与一般探针（reproducibility）已接入，`pathway_recovery`/`occlusion_profile` 的 schema 已定义、待 P3 迁移时接入；新增 `tests/test_schema.py` | 三个已迁移核心探针输出通过 schema 校验；toy golden 数值逐项一致（`rank` 的 `mean_pairwise_cosine` 随机采样列除外）；`tests/test_core.py` 与 `tests/test_schema.py` 全部通过 |
| **P3 其余探针迁移** ✅ 2026-12-19 | §3.2 其余工具逐个迁移到库；`_instr_common.py` 退役；合并入口保留兼容壳 | 原有常用 CLI 命令仍可用 |
| **P4 定位重写** ✅ 2026-12-19 | README 主叙事改为「VOI 参考模型 + 可解释性干实验框架」；`examples/toy` 增加「提取 → 指标 → 报告」完整演示 | 新读者按 README 能在 CPU 上跑通 toy 全流程（`python examples/toy/run_demo.py`） |

依赖关系：P0 独立可先做；P1 是核心；P3 依赖 P1 + P2；P4 最后做。

### P3 进度（2026-12-19）

已迁移（薄 CLI 保留原参数/默认值与旧 helper 名 re-export，toy golden 数值逐项核对）：

- `crossvoi/core/adapter.py`：共享 `get_batch`（feature cache → 模型输入张量）。
- `crossvoi/probes/pathway.py` + `tools/pathway_patching.py`：接入 `pathway_recovery` schema（`SUMMARY.json` + `run_meta.json`）。
- `crossvoi/probes/discriminative.py` + `tools/discriminative_rank.py`；`crossvoi/probes/info_theory.py` + `tools/info_theory_probe.py`（非核心探针，保留旧 summary 文件 + 新增 `run_meta.json`）。
- `crossvoi/probes/occlusion.py` + `tools/occlusion_attribution.py`：接入 `occlusion_profile` schema；保留 `effect_size_summary.json` 兼容输出。
- `crossvoi/probes/occlusion_region.py` + `tools/occlusion_region_profile.py`（只读区域级一致性；`region_summary.json` / npz / png 与 golden 一致）。
- `crossvoi/metrics/scales.py`：从 `regional_statistics` 上提共享的窗口/零假设函数（`block_mean`、`pearson`、`rankdata`、`spearman`、`circular_shift`、`summarize_scan`、`DEFAULT_WINDOWS`）；`tools/regional_statistics.py` 改为从该模块 re-export（`--selftest` 仍通过）。
- `crossvoi/probes/convergence.py` + `tools/cross_metric_convergence.py`：注意力 ↔ 遮挡跨指标收敛（`summary.json` / `tables.md` / `REPORT.md` / `convergence_curve.png` 与 golden 一致，`--report_only` 与 `--dump_pairs` 分支均核对；新增 `run_meta.json`）。
- `crossvoi/probes/ligand_swap.py` + `tools/ligand_swap_probe.py`：配体置换探针（`crossvoi/core/progress.py` 上提 `ProgressBar`，`usable_ligands` 并入 `crossvoi/core/data.py`；`shards/*.npz`、`metrics.json` 与 golden 一致，`REPORT.md` 除时间戳外一致，`--analyze_only` 复核；新增 `run_meta.json`）。
- `crossvoi/probes/paired_auc.py` + `tools/paired_auc_bootstrap.py`：配对 AUC bootstrap（CSV 与 golden 逐字节一致，stdout 除输出路径外一致；在同目录新增 `<out>_run_meta.json`）。
- `crossvoi/core/splits.py` + `tools/folds_json_to_idx_csv.py`：`folds.json` → `idx,dataset` CSV 转换（输出目录与 stdout 与 golden 一致，`--overwrite` 保护不变；新增 `run_meta.json`）。
- `crossvoi/probes/region_segmentation.py` + `tools/region_segmentation.py`：无监督分段探针迁入库；`load_attention`/`load_attention_layers` 上提到 `crossvoi/core/attention_io.py` 并由 `tools/regional_statistics.py` 重导出（`--selftest` 保持通过）。`summary.json`/`tables.md`/`segmentations.csv`/`REPORT.md` 与 toy golden 逐字节一致（路径归一化后），`--report_only` 行为不变；新增 `run_meta.json`（`schema=region_segmentation`）。
- `crossvoi/probes/factorial.py` + `tools/factorial_interaction.py`：蛋白表示 × 注意力 2×2 因子分解探针迁入库；`cells.csv`/`interaction.json` 与 toy golden 逐字节一致，stdout 一致；新增可选 `--runs_root`（默认仍为项目根）与 `run_meta.json`（`schema=factorial_interaction`）。
- `tools/_instr_common.py` 已退役（无剩余 import；旧文件可从 git 历史恢复）。

已全部迁移：§3.2 的 35 个工具均为薄 CLI，核心实现位于 `crossvoi/`；
`crossvoi/probes/attention_extract.py` 复用 `crossvoi.core.model` 的 `discover_runs`/`build_shards`。

### P4 进度（2026-12-19）

- `README.md` 主叙事改为「可解释性干实验框架（`crossvoi` 库 + 薄 CLI），VOI 预测器作为参考模型」，
  快速开始给出 toy 全流程命令。
- 新增 `examples/toy/run_demo.py`：CPU 上依次执行训练（2 seeds × 3-fold sequence CV）→
  `extract_multi_attention` → `aggregate_attention` → `attention_reproducibility` → `cv_report`，
  约 40 秒，输出报告写入 `runs_toy_demo/`；`examples/toy/README.md` 与 `examples/README.md` 同步更新。
- 修复单 seed 边界：`aggregate_attention` 空 `seed_agreement.csv` 缺列导致 schema 校验失败、
  `attention_reproducibility` 单 seed 报告对 `None` 格式化崩溃；新增对应测试与 demo `--help` 测试。
- 新增结构测试：`crossvoi` 与 `tools` 在仅 `PYTHONPATH=project`/`project:project/tools` 下
  全部可导入；库入口路径参数改为显式必填（CLI 默认值保持兼容）。
- legacy import 收敛：库内对根目录模块的访问只保留两个桥接点——
  `crossvoi/core/model.py`（`ProteinLigandInteractionModel`、`build_model`、checkpoint
  加载等）与 `crossvoi/core/encoders.py`（延迟导入特征提取器）；探针与报告模块均改用
  `crossvoi.core.*`，`classification_metrics` 移入 `crossvoi/metrics/stats.py`
  （数值与 `train.compute_metrics` 一致）；新增结构测试禁止其它文件导入 legacy 模块。
- 端到端与 CI：新增 `tests/test_toy_pipeline.py`（缩减参数跑通 toy 全链路）与
  `.github/workflows/ci.yml`（compileall + core/schema 测试 + `regional_statistics
  --selftest` + toy 端到端）。

### 5.1 稳妥施工原则（每个阶段都适用）

1. **先建基线，再动手**：开工前把当前未提交状态提交为一个 baseline commit（或建分支后再提交），
   确保每一步都能用 `git diff` / `git checkout` 回退。整个重构在 `refactor` 分支上进行，
   `main` 保持可发布状态；每完成一个子步骤做一次小 commit（一个 commit 只做一件事）。
2. **纯移动与改逻辑分开**：P0 只移动文件与更新文档，不改脚本内容；P1 先只有「新增库文件 + 旧脚本不动」，
   再逐个把旧脚本换成薄壳。任何一步都不要同时做「移动 + 重构 + 文档」。
3. **先存回放基线（golden outputs）**：重构前用 toy 数据对若干代表命令（提取、聚合、effective_rank、
   layerwise_information、cv_report）各跑一遍，把输出文件保存到工作区外的基目录；
   改完后逐项对比数值/字段是否一致。
4. **一次只动一个探针**：代表探针验证完全通过后才推广到下一个；每个探针迁移时先加新接口、
   保留旧入口，旧入口改为调用新实现的薄壳，参数名兼容。
5. **每步可检查**：每次修改后跑 `python -m compileall` 与受影响的快速测试（toy 冒烟/--selftest）；
   检查 `git status` 确保没有意外产物（`.npz/.pt/__pycache__/logs`）。
6. **跨目录移动先备份**：`paper_revision/` 不在 `project/` 的 git 仓库内，迁出的 27 个脚本
   在移动前先打包备份（如 `tar` 到工作区外），移动后用备份对比确认无丢失，再提交删除。
7. **不可回退的外部事物提前列出**：`_paths.py`、`attention_extraction.py`、两个论文 import
   点属于高风险耦合点，改前先 grep 确认全部引用，改后逐个确认仍可 import。
8. **出问题立即停/回退**：任何一个步骤验收不通过（数值不一致、旧 CLI 报错、文档与代码不一致），
   先回退该子步骤再查原因，不在坏状态上继续叠加改动。

### 迁移注意事项（P0 施工用）

- `paper_revision/code/` 对 `project/tools` 只有 **2 处真实代码依赖**：
  - `attention_main_figure.py`：sys.path 后 `from regional_statistics import ...`
  - `or51e2_single_protein.py`：`from attention_extraction import ...`
  其余 35 处只是注释/文档字符串里提到路径。迁移后只需确认这两处 import 仍能解析
  （两个被 import 的模块都留在 `project/`）。
- 迁移后同步更新 `paper_revision/code/tools/README.md`（新建，记录论文结论/图号对应关系）。
- `project/docs/attention_extraction_plan.md` 是**约定参考**（不是可执行计划），
  被 `extract_multi_attention.py` 的文档字符串引用，**保留**；
  若后续觉得名字容易误解，可在 P4 改名为 `attention_extraction_conventions.md`
  并同步引用处。

---

## 6. 非目标（本轮重构不做的事）

- 不做一次性推倒重写；先在 P1 验证 3–4 个代表探针，再逐个迁移。
- 不改变已发表/论文用脚本的行为（迁移只移动位置，不改逻辑）。
- 不处理 HuggingFace 权重上传（前序任务已完成工具，实际发布另行决定）。
- 不重写模型训练流程（`train.py` 等根目录主链路保留，仅作为被探测的参考实现）。

---

## 7. 决策记录

### 7.1 已定（2026-12-19）

1. **迁移目标目录**：`paper_revision/code/tools/`（迁移时新建该目录及 README）。
2. **公共库形态**：不做安装包；使用 `project/crossvoi/` 目录 + 路径引导
   （脚本入口自动把 `project/` 加入 `sys.path`，或沿用 `_paths.py` 的做法）。
3. **CLI 兼容**：保留工具的现有 CLI 参数保持兼容，并统一命名/别名（同义参数名收敛为一个）；
   参数含义与默认值口径保持一致，避免多个脚本各说各话。
4. **推理功能**：保留 `predict.py` 并逐步整理为预测模型的统一推理入口
   （与 `attention_extraction.py` 共用 checkpoint 解析逻辑）。

### 7.2 已定：标准指标集（§4）——「固定核心子集 + 允许扩展」

采用折中方案：只承诺 5 个核心输出（`attention_profile`、`layerwise_trajectory`、`rank_summary`、
`pathway_recovery`、`occlusion_profile`）的字段与口径，并做版本化 schema 与测试；
其他探针/实验输出走通用 manifest 容器，不构成跨版本兼容承诺。

背景（供以后回顾决策原因）：

- **固定**：框架公开承诺例如 5 个标准输出（`attention_profile`、`layerwise_trajectory`、
  `rank_summary`、`pathway_recovery`、`occlusion_profile`），每个输出文件名、字段名、
  单位/口径（层/头归约、真长度掩码、零模型说明）写进文档并由测试保证；
  下游脚本/二次开发者可以直接依赖这些字段。代价：接口一旦承诺就要保持兼容，
  新增探针不能随意改核心字段（只能追加并升 schema 版本）。
- **不固定**：只有统一的「容器约定」（每个产物带 manifest/config，记录 checkpoint、
  seed、口径等元数据），具体探测指标由各工具自行定义输出字段，框架不保证跨版本字段名稳定。
  代价：下游若依赖某个字段，需要自己查看对应工具的文档，升级时可能字段变动。

**已采用折中**（见本节开头）：核心 5 个输出固定 schema，其余走通用 manifest 容器。
