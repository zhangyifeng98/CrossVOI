#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Publish trained CrossVOI checkpoints to a HuggingFace Hub repository (兼容 CLI).

核心实现位于 :mod:`crossvoi.core.publish_checkpoints`，本文件保留原有命令行
参数、默认值以及模块级导出名。
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from crossvoi.core.publish_checkpoints import (  # noqa: E402,F401
    ARCH_DEFAULTS,
    ARCH_KEYS,
    PROJECT_DIR,
    TRAINING_KEYS,
    _CONFIG_WEIGHT_RE,
    _FOLD_RE,
    _classifier_dims,
    _count_layers,
    _fmt_bool,
    _log,
    build_config_json,
    build_minimal_metrics,
    build_model_card,
    build_parser,
    discover_checkpoints,
    infer_model_hparams,
    main as _main,
    read_state_dict,
    stage_run,
    validate_checkpoint,
)


def main(argv=None) -> int:
    return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
