#!/usr/bin/env python3
"""Launch multiple training jobs for train.py from a parameter grid.

This runner is intentionally simple and project-local. It is designed to be used
alongside train.py and follows the same default configuration conventions.

Typical usage:
    python3 run_batch_tasks.py \
        --gpus 0,2,3 \
        --base-config '{"protein_model":"prot_t5","ligand_model":"chemberta2","split_strategy":"random"}' \
        --grid '{"threshold":[0.3,0.4,0.5,0.6,0.7]}'

This launches one task per threshold value. If a custom run_name is not given,
run names are auto-generated from the swept parameter so each task stays simple
and no accidental cartesian product is created.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from copy import deepcopy
from itertools import product
from pathlib import Path
from typing import Any, Dict, Iterable, List


DEFAULT_BASE_CONFIG = {
    "dataset_path": "data/Origin_data.csv",
    "feature_cache_path": "data/Origin_data_features.npz",
    "force_recompute_features": False,
    "run_name": "batch_run",
    "output_dir": "runs",
    "tensorboard_dir": "tensorboard_logs",
    "protein_model": "prot_t5",
    "ligand_model": "chemberta2",
    "protein_pooled": "false",
    "ligand_pooled": "false",
    "split_strategy": "random",
    "cross_validation": False,
    "n_splits": 5,
    "test_size": 0.2,
    "epochs": 20,
    "batch_size": 64,
    "lr": 1e-4,
    "threshold": 0.5,
    "hidden_dim": 256,
    "protein_self_attn_layers": 2,
    "ligand_self_attn_layers": 2,
    "cross_attn_layers": 2,
    "num_heads": 4,
    "fc_hidden_dims": "512,256",
    "dropout_rate": 0.1,
    "max_protein_len": 400,
    "max_ligand_len": 200,
    "seed": 42,
}


def _as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _parse_json_or_raw(raw: str):
    if raw is None:
        return {}
    text = raw.strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        raise ValueError(f"Invalid JSON config: {raw}")


def _parse_list_arg(value: str) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    return [item.strip() for item in str(value).split(",") if item.strip()]


def _merge_dicts(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    merged = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def _format_value_for_name(value: Any) -> str:
    if isinstance(value, float):
        return format(value, "g")
    if isinstance(value, (int, str)):
        return str(value)
    return str(value).replace(" ", "_")


def _expand_grid(grid: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not grid:
        return [{}]

    if "run_name" in grid and len(grid) > 1:
        raise ValueError(
            "Use either a custom run_name list or a parameter sweep, not both. "
            "For threshold sweeps, pass only --grid '{\"threshold\":[0.3,0.4,0.5]}' ."
        )

    keys = list(grid.keys())
    values = []
    for key in keys:
        entry = grid[key]
        if isinstance(entry, list):
            values.append(list(entry))
        else:
            values.append([entry])

    tasks = []
    for combo in product(*values):
        task = {}
        for key, val in zip(keys, combo):
            task[key] = val
        tasks.append(task)
    return tasks


def _task_to_cli_args(task: Dict[str, Any]) -> List[str]:
    args: List[str] = []
    flag_only_keys = {"force_recompute_features", "cross_validation"}
    for key, value in task.items():
        if value is None:
            continue
        if key in flag_only_keys:
            if bool(value):
                args.append(f"--{key}")
            continue
        if isinstance(value, bool):
            value = "true" if value else "false"
        elif isinstance(value, list):
            value = ",".join(str(v) for v in value)
        elif isinstance(value, tuple):
            value = ",".join(str(v) for v in value)
        args.extend([f"--{key}", str(value)])
    return args


def _export_task_manifest(task_dir: Path, task_config: Dict[str, Any], gpu_id: int):
    manifest_path = task_dir / "task_config.json"
    manifest_path.write_text(json.dumps({"gpu": gpu_id, **task_config}, indent=2), encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description="Launch several train.py jobs with different parameter combinations.")
    parser.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU id list, e.g. '0,1'.")
    parser.add_argument("--base-config", type=str, default="{}", help="JSON dict of base parameters shared by all tasks.")
    parser.add_argument("--grid", type=str, default="{}", help="JSON dict whose values are lists; each combination becomes a separate task.")
    parser.add_argument("--tasks-file", type=str, default=None, help="Optional CSV/JSONL-style file for explicit task definitions.")
    parser.add_argument("--output-root", type=str, default="runs/batch")
    parser.add_argument("--tensorboard-root", type=str, default="tensorboard_logs/batch")
    parser.add_argument("--dry-run", action="store_true", help="Print the generated commands without launching them.")
    parser.add_argument("--max-parallel", type=int, default=None, help="Maximum number of training jobs to launch at the same time. Defaults to the number of available GPUs.")
    return parser.parse_args()


def _load_tasks_from_csv(path: str) -> List[Dict[str, Any]]:
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            cleaned = {}
            for k, v in row.items():
                if v is None or v == "":
                    continue
                try:
                    cleaned[k] = json.loads(v)
                except json.JSONDecodeError:
                    cleaned[k] = v
            rows.append(cleaned)
        return rows


def _build_task_list(args) -> List[Dict[str, Any]]:
    if args.tasks_file:
        suffix = str(args.tasks_file).lower()
        if suffix.endswith(".csv"):
            explicit = _load_tasks_from_csv(args.tasks_file)
        else:
            raise ValueError("tasks-file currently supports .csv files only.")
        return explicit

    base = _parse_json_or_raw(args.base_config)
    grid = _parse_json_or_raw(args.grid)
    expanded = _expand_grid(grid)
    tasks = []
    for item in expanded:
        merged = _merge_dicts(DEFAULT_BASE_CONFIG, base)
        merged = _merge_dicts(merged, item)
        if grid and len(grid) == 1 and "run_name" not in item and "run_name" not in base:
            key = next(iter(grid.keys()))
            value = item.get(key)
            merged["run_name"] = f"{key}_{_format_value_for_name(value)}"
        tasks.append(merged)
    return tasks


def run_batch(args):
    gpu_ids = [int(item.strip()) for item in _parse_list_arg(args.gpus) if item.strip()]
    if not gpu_ids:
        gpu_ids = [0]

    tasks = _build_task_list(args)
    if not tasks:
        raise ValueError("No batch tasks were produced from the provided arguments.")

    max_parallel = args.max_parallel if args.max_parallel is not None else min(len(tasks), len(gpu_ids))
    max_parallel = max(1, max_parallel)

    print(f"Launching {len(tasks)} training task(s) on GPUs: {gpu_ids} (parallel cap: {max_parallel})")

    running = []
    failed = False
    for idx, task in enumerate(tasks):
        gpu_id = gpu_ids[idx % len(gpu_ids)]
        run_name = str(task.get("run_name") or f"task_{idx + 1:02d}")
        task_output_dir = Path(args.output_root) / run_name
        task_tb_dir = Path(args.tensorboard_root) / run_name
        task_output_dir.mkdir(parents=True, exist_ok=True)
        task_tb_dir.mkdir(parents=True, exist_ok=True)

        task_config = deepcopy(task)
        task_config["gpu"] = gpu_id
        task_config["output_dir"] = str(task_output_dir)
        task_config["tensorboard_dir"] = str(task_tb_dir)

        cli = [sys.executable, "train.py"] + _task_to_cli_args(task_config)
        print(f"[{idx + 1}/{len(tasks)}] Starting task on GPU {gpu_id}: {run_name}")
        _export_task_manifest(task_output_dir, task_config, gpu_id)

        if args.dry_run:
            print(f"DRY RUN: {' '.join(cli)}")
            continue

        log_path = task_output_dir / "train.log"
        with log_path.open("w", encoding="utf-8") as log_handle:
            env = os.environ.copy()
            proc = subprocess.Popen(cli, cwd=str(Path(__file__).resolve().parent), env=env, stdout=log_handle, stderr=subprocess.STDOUT)
            running.append((proc, run_name, task_output_dir, log_path))

        if len(running) >= max_parallel:
            proc, _, _, _ = running.pop(0)
            returncode = proc.wait()
            if returncode != 0:
                failed = True
                raise RuntimeError(f"Task failed with exit code {returncode}: {run_name}")

    while running:
        proc, run_name, _, _ = running.pop(0)
        returncode = proc.wait()
        if returncode != 0:
            failed = True
            raise RuntimeError(f"Task failed with exit code {returncode}: {run_name}")

    if failed:
        raise RuntimeError("One or more tasks failed during batch execution.")


def main():
    args = parse_args()
    run_batch(args)


if __name__ == "__main__":
    main()
