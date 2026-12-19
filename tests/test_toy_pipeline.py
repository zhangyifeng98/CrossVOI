# -*- coding: utf-8 -*-
"""End-to-end CPU test: train -> extract -> aggregate -> report on toy data.

Runs ``examples/toy/run_demo.py`` with reduced settings (2 epochs, 2 folds,
2 seeds) into a temporary directory and checks that every stage produced its
expected artifacts.  Takes roughly 20-40 seconds on CPU.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_toy_pipeline_end_to_end():
    script = PROJECT_ROOT / "examples" / "toy" / "run_demo.py"
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "toy_demo"
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["MPLBACKEND"] = "Agg"
        env["PYTHONPATH"] = str(PROJECT_ROOT)
        res = subprocess.run(
            [
                sys.executable, str(script),
                "--out-dir", str(out_dir),
                "--epochs", "2", "--n-splits", "2", "--seeds", "1", "2",
            ],
            cwd=str(PROJECT_ROOT), env=env,
            capture_output=True, text=True,
        )
        assert res.returncode == 0, res.stderr[-4000:]

        expected = [
            "aggregated_attention/report.md",
            "aggregated_attention/protein_summary.csv",
            "aggregated_attention/seed_agreement.csv",
            "reproducibility/reproducibility.md",
            "cv_report/cv_report.md",
            "cv_report/per_split_summary.csv",
        ]
        for rel in expected:
            path = out_dir / rel
            assert path.is_file(), f"missing {rel}"
            assert path.stat().st_size > 0, f"empty {rel}"

        summary = (out_dir / "cv_report" / "per_split_summary.csv").read_text(
            encoding="utf-8")
        assert "roc_auc" in summary and "sequence" in summary


if __name__ == "__main__":
    test_toy_pipeline_end_to_end()
    print("[ok] test_toy_pipeline_end_to_end")
    print("ALL TESTS PASSED")
