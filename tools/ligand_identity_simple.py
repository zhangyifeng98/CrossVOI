#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""「注意力认得蛋白、不认得配体」的最直白版本（兼容 CLI）。

核心实现位于 :mod:`crossvoi.probes.ligand_identity`，本文件保留原有命令行
参数、默认值以及模块级导出名（含 ``pc``）。
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import protein_cross_probe as pc  # noqa: E402,F401  兼容旧导入
from crossvoi.probes.ligand_identity import (  # noqa: E402,F401
    C_BG,
    C_LIG,
    C_PROT,
    KEYS,
    LABEL,
    REPRS,
    build_parser,
    collect,
    log,
    main as _main,
    make_figure,
    run as _run,
    summary,
    write_tables,
)


def main(argv=None) -> int:
    return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
