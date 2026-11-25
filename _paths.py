"""Path constants + import bootstrap for the CrossVOI repository.

为什么要这个文件
----------------
2025-11 的目录重组把仓库分成了 ``project/``（通用代码 + 可解释分析框架）和
``paper_revision/``（论文返修专用的脚本与产物）两半，同时把脚本里硬编码的
相对路径原样保留了下来（要求是"只移动、不改内容"）。

于是出现了两个问题：

1. 相对路径 ``reports/`` / ``runs_poolfix/`` / ``data/`` 只有在"产物根目录"
   下才解析得到，而产物现在全部在 ``paper_revision/`` 下。
2. ``paper_revision/code/`` 里的脚本 ``import attention_extraction``、
   ``import regional_statistics`` 等核心模块，而这些模块现在位于
   ``project/`` 和 ``project/tools/`` 下，``sys.path`` 不通。

本文件只做两件事，**不修改任何既有脚本**：

* 暴露一组绝对路径常量（``ROOT`` / ``DATA`` / ``FEATURE_MODELS`` / ``REPORTS``
  / ``RUNS`` / ``PAPER`` / ``PROJECT``），供新写的代码使用；
* ``bootstrap()`` 把 ``project/`` 与 ``project/tools/`` 塞进 ``sys.path``，
  让老脚本的 ``import`` 能解析。

老脚本本身不改，靠 ``run.sh`` 启动器（仓库根）设置好 CWD 与 ``PYTHONPATH``。
跑通 ``python run.sh project/tools/regional_statistics.py --selftest``
说明环境是通的。

本地产物
--------
``project/`` 不再包含任何软链或生成文件。数据、特征缓存、划分文件、
checkpoint、注意力中间张量与运行记录全部位于包外：

* ``../data/``、``../feature_models/``：共享的原始数据与预训练权重；
* ``../local_artifacts/project/``：从 ``project/`` 移出的缓存与划分文件；
* ``../paper_revision/``：开发期存档（不属于开源包）。

开源发布时只需保留本目录，用户通过 CLI 参数显式传入数据与产物路径。
"""

from __future__ import annotations

import sys
from pathlib import Path

# --------------------------------------------------------------------------- #
# 路径常量
# --------------------------------------------------------------------------- #

PROJECT: Path = Path(__file__).resolve().parent
"""``project/``：通用代码 + 可解释分析框架。"""

ROOT: Path = PROJECT.parent
"""仓库根。"""

PAPER: Path = ROOT / "paper_revision"
"""``paper_revision/``：论文返修专用的脚本与产物。"""

#: 共享层：原始数据与特征缓存（``*.npz``）。两侧共用，不属任何一侧。
DATA: Path = ROOT / "data"

#: 共享层：ProtT5 / ChemBERTa 等预训练权重。两侧共用。
FEATURE_MODELS: Path = ROOT / "feature_models"

#: 分析报告与图表产物（实际位于 ``paper_revision/reports``）。
REPORTS: Path = PAPER / "reports"

#: 训练 run 目录族。
RUNS: Path = PAPER / "runs"
RUNS_POOLFIX: Path = PAPER / "runs_poolfix"
RUNS_RANDINIT: Path = PAPER / "runs_randinit"
RUNS_SHFLAB: Path = PAPER / "runs_shflab"

#: 训练检查点。
MODELS: Path = PAPER / "models"

#: 注意力中间张量输出族。
EXTRACTED: Path = PAPER / "extracted_attention"
EXTRACTED_POOLFIX: Path = PAPER / "extracted_attention_poolfix"


# --------------------------------------------------------------------------- #
# import bootstrap
# --------------------------------------------------------------------------- #

_BOOTSTRAP_DIRS = (PROJECT, PROJECT / "tools")


def bootstrap(verbose: bool = False) -> list[str]:
    """把 ``project/`` 与 ``project/tools/`` 加到 ``sys.path`` 最前面。

    返回实际新增的路径（幂等：重复调用不会重复插入）。
    """
    added: list[str] = []
    for directory in _BOOTSTRAP_DIRS:
        entry = str(directory)
        if not directory.is_dir():
            continue
        if entry in sys.path:
            continue
        sys.path.insert(0, entry)
        added.append(entry)
    if verbose and added:
        print(f"[_paths] sys.path += {added}", file=sys.stderr)
    return added


def ensure_dir(path: Path) -> Path:
    """``mkdir -p`` 的薄封装，返回同一个 ``Path`` 便于链式书写。"""
    path.mkdir(parents=True, exist_ok=True)
    return path


__all__ = [
    "PROJECT",
    "ROOT",
    "PAPER",
    "DATA",
    "FEATURE_MODELS",
    "REPORTS",
    "RUNS",
    "RUNS_POOLFIX",
    "RUNS_RANDINIT",
    "RUNS_SHFLAB",
    "MODELS",
    "EXTRACTED",
    "EXTRACTED_POOLFIX",
    "bootstrap",
    "ensure_dir",
]


if __name__ == "__main__":
    for name in __all__:
        if name in {"bootstrap", "ensure_dir"}:
            continue
        value = globals()[name]
        mark = "" if value.exists() else "   (missing)"
        print(f"{name:<16} {value}{mark}")
