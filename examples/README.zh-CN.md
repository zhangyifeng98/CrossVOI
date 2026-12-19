# 示例

[English](README.md) | **简体中文**

| 目录 | 展示内容 | 环境要求 |
|---|---|---|
| [`toy/`](toy/README.zh-CN.md) | 合成数据上的完整纯 CPU 冒烟：训练 sequence-CV 模型、抽取注意力、聚合谱、计算可复现性指标并重建 CV 报告 | 仅 CPU，无需下载 |

toy demo 是在全新 clone 上查看整个流程（抽取 → 指标 → 报告）的最快方式：

```bash
python examples/toy/run_demo.py
```

随着可解释性框架的发展，之后会补充基于真实特征缓存的更多示例。
