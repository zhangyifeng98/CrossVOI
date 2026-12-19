# -*- coding: utf-8 -*-
"""Minimal dependency-free progress bar shared by compute-heavy probes."""

from __future__ import annotations

import time

import numpy as np


def fmt_duration(seconds: float) -> str:
    """Human readable mm:ss / h:mm:ss."""
    if seconds is None or not np.isfinite(seconds) or seconds < 0:
        return "--:--"
    seconds = int(round(seconds))
    if seconds >= 3600:
        return f"{seconds // 3600}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"
    return f"{seconds // 60}:{seconds % 60:02d}"


class ProgressBar:
    """Minimal dependency-free progress bar that redraws in place.

    tqdm is not installed on this machine and installing packages is avoided, so
    the bar is written by hand. It redraws every ``interval`` updates and always
    prints a final newline so redirected logs stay readable.
    """

    def __init__(self, prefix: str, total: int, interval: int = 10, width: int = 22):
        self.prefix = prefix
        self.total = max(int(total), 0)
        self.interval = max(int(interval), 1)
        self.width = width
        self.done = 0
        self.started = time.time()
        self._last_drawn = -1

    def update(self, step: int = 1, extra: str = ""):
        self.done += step
        if self.done % self.interval != 0 and self.done < self.total:
            return
        self.draw(extra)

    def draw(self, extra: str = ""):
        frac = 0.0 if self.total == 0 else min(self.done / self.total, 1.0)
        filled = int(self.width * frac)
        bar = "#" * filled + "-" * (self.width - filled)
        elapsed = time.time() - self.started
        eta = (elapsed / frac - elapsed) if frac > 0 else None
        text = (
            f"\r[{self.prefix}] {self.done}/{self.total} {extra}"
            f" {frac * 100:5.1f}% |{bar}| ETA {fmt_duration(eta)}"
        )
        print(text, end="", flush=True)
        self._last_drawn = self.done

    def close(self, extra: str = ""):
        if self._last_drawn != self.done:
            self.draw(extra)
        elapsed = time.time() - self.started
        print(f"  done in {fmt_duration(elapsed)}", flush=True)
