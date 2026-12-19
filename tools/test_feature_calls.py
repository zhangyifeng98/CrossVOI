#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Smoke test for every feature-extraction function in ``utils.py``.

兼容 CLI：核心实现位于 :mod:`crossvoi.core.feature_smoke`。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from crossvoi.core.feature_smoke import (  # noqa: E402,F401
    DEFAULT_DATASET,
    PROJECT_ROOT,
    configure_env,
    run as _run,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=None,
                        help="CSV 数据集（默认 data/Origin_data.csv）")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    _run(csv_path=args.dataset, command=" ".join(sys.argv))
    return 0


if __name__ == "__main__":
    main()
