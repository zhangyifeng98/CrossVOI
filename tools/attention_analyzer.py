#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inspect a saved attention pickle: heatmaps and per-OR attention profiles.

兼容 CLI：核心实现位于 :mod:`crossvoi.probes.attention_analyzer`，本文件保留
原有命令行参数、默认值以及模块级导出名。
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from crossvoi.probes.attention_analyzer import (  # noqa: E402,F401
    AttentionAnalyzer,
    build_parser,
    main as _main,
    run as _run,
)


def main(argv=None) -> int:
    return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
