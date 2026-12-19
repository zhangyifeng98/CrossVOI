#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download the pretrained language models used for feature extraction.

兼容 CLI：核心实现位于 :mod:`crossvoi.core.model_download`。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from crossvoi.core.model_download import (  # noqa: E402,F401
    LOCAL_MODEL_ROOT,
    MODELS,
    PROJECT_ROOT,
    configure_env,
    download_all,
    run as _run,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local_model_root", default=None,
                        help="目标目录（默认 <project_root>/feature_models）")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    configure_env()
    _run(local_model_root=args.local_model_root, command=" ".join(sys.argv))
    return 0


if __name__ == "__main__":
    main()
