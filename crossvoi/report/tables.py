# -*- coding: utf-8 -*-
"""Markdown table formatting helpers."""

from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np


def fmt_float(value, digits: int = 4) -> str:
    """Format a number for a markdown table; non-finite values become ``n/a``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return "n/a"
    return f"{number:.{digits}f}"


def markdown_table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    """Render a simple markdown table."""
    lines: List[str] = ["| " + " | ".join(str(h) for h in headers) + " |",
                        "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)
