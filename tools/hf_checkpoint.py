#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fetch trained CrossVOI checkpoints from the HuggingFace Hub (兼容 CLI).

核心实现位于 :mod:`crossvoi.core.hf_checkpoint`，本文件保留原有命令行参数、
默认值以及模块级导出名，供 ``tools/`` 与旧导入路径继续使用。
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from crossvoi.core.hf_checkpoint import (  # noqa: E402,F401
    HF_PREFIX,
    _FOLD_RE,
    _discover_layout,
    _resolve_path_in_repo,
    build_parser,
    default_cache_root,
    fetch_repo,
    fetch_run,
    fold_checkpoints,
    is_hf_spec,
    list_runs,
    main as _main,
    parse_hf_spec,
    project_dir,
    repo_slug,
    resolve_checkpoint,
    resolve_run_dir,
    resolve_runs_root,
    select_checkpoint,
)


def main(argv=None) -> int:
    return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
