# Examples

**English** | [简体中文](README.zh-CN.md)

| Directory | What it shows | Requirements |
|---|---|---|
| [`toy/`](toy/README.md) | Complete CPU-only smoke test on synthetic data: train sequence-CV models, extract attention, aggregate profiles, compute reproducibility metrics and rebuild the CV report | CPU only, no downloads |

The toy demo is the fastest way to see the whole workflow (extraction →
metrics → report) on a fresh clone:

```bash
python examples/toy/run_demo.py
```

More examples on real feature caches will be added as the interpretability
framework grows.
