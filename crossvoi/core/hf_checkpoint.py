#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fetch trained CrossVOI checkpoints from the HuggingFace Hub.

WHY THIS EXISTS
---------------
Trained checkpoints (``fold_<k>.pt``) are not committed to the code repository.
The public release hosts them in a HuggingFace Hub *model* repository, so users
need a reproducible way to turn a Hub repo id into a local run directory that
the rest of the framework can consume.

WHAT IT DOES
------------
* Resolves ``hf://<owner>/<repo>[/<run_name>]`` (or a repo id plus ``--run-name``)
  into a local run directory holding ``fold_<k>.pt``, ``metrics.json`` and
  ``config.json``.
* Stores downloads under ``<project_root>/models/hf/<owner>__<repo>/`` by
  default (override with ``--cache-root`` or ``CROSSVOI_HF_CACHE``), preserving
  the repository-relative paths.
* Supports the two layouts used by ``publish_checkpoints.py``:

  - ``runs/<run_name>/fold_<k>.pt``  (published layout, default)
  - ``fold_<k>.pt`` at the repository root  (flat layout)

LIBRARY USE
-----------
The module is importable from the extraction tools and from your own scripts::

    from hf_checkpoint import is_hf_spec, fetch_run, select_checkpoint

    run_dir = fetch_run("owner/CrossVOI", run_name="random_cv_seed1")
    checkpoint, run_dir = select_checkpoint(run_dir, fold=1)

``attention_extraction.resolve_checkpoint`` accepts ``hf://...`` directly, so
``extract_cross_attention.py --model hf://owner/CrossVOI/<run_name>`` works
without a manual download step.

CLI
---
    python tools/hf_checkpoint.py --repo-id owner/CrossVOI --list
    python tools/hf_checkpoint.py --repo-id owner/CrossVOI --run-name <name> --fold 1
    python tools/hf_checkpoint.py --spec hf://owner/CrossVOI/<name> --print-checkpoint

Downloaded files are cached locally; pass ``--local-files-only`` to work offline
once a run directory has been fetched.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Tuple

HF_PREFIX = "hf://"
_FOLD_RE = re.compile(r"^fold_(\d+)\.pt$")


def project_dir() -> Path:
    """Directory containing the framework sources (``project/``)."""
    return Path(__file__).resolve().parents[2]


def default_cache_root() -> Path:
    """Where fetched checkpoints are stored when ``--cache-root`` is omitted."""
    env = os.environ.get("CROSSVOI_HF_CACHE")
    if env:
        return Path(env).expanduser()
    return project_dir() / "models" / "hf"


def repo_slug(repo_id: str) -> str:
    """Turn ``owner/repo`` into a single directory name."""
    return repo_id.strip("/").replace("/", "__")


# ---------------------------------------------------------------------------
# Spec parsing
# ---------------------------------------------------------------------------
def is_hf_spec(value: Optional[str]) -> bool:
    """True for ``hf://...`` arguments."""
    return bool(value) and str(value).startswith(HF_PREFIX)


def parse_hf_spec(spec: str) -> Tuple[str, Optional[str]]:
    """Split ``hf://<owner>/<repo>[/<run_name>]`` into ``(repo_id, run_name)``.

    The run name can also be given with ``#`` (``hf://owner/repo#run_name``),
    which is unambiguous even if the run name would look like a path segment.
    """
    if not is_hf_spec(spec):
        raise ValueError(f"Not a HuggingFace spec (expected '{HF_PREFIX}' prefix): {spec!r}")
    body = spec[len(HF_PREFIX):].strip("/")
    if not body:
        raise ValueError("Empty HuggingFace spec; expected hf://<owner>/<repo>[/<run_name>].")

    if "#" in body:
        repo_part, run_name = body.split("#", 1)
    else:
        parts = body.split("/")
        if len(parts) < 2:
            raise ValueError(
                f"Invalid HuggingFace spec {spec!r}: expected hf://<owner>/<repo>[/<run_name>]."
            )
        repo_part = "/".join(parts[:2])
        run_name = "/".join(parts[2:]) if len(parts) > 2 else None

    repo_part = repo_part.strip("/")
    if repo_part.count("/") != 1 or not repo_part.split("/")[0] or not repo_part.split("/")[1]:
        raise ValueError(f"Invalid repository id in {spec!r}: expected <owner>/<repo>.")

    run_name = (run_name or "").strip("/") or None
    return repo_part, run_name


# ---------------------------------------------------------------------------
# Hub discovery
# ---------------------------------------------------------------------------
def _discover_layout(files: List[str]) -> Tuple[List[str], bool]:
    """Return ``(run_names, has_flat_root_layout)`` from a repo file listing."""
    runs = set()
    flat_root = False
    for name in files:
        path = PurePosixPath(name)
        is_fold = bool(_FOLD_RE.match(path.name))
        is_best = path.name == "best_model.pt"
        if not (is_fold or is_best):
            continue
        parts = path.parts
        if len(parts) == 1:
            flat_root = True
        elif len(parts) >= 3 and parts[0] == "runs":
            runs.add(parts[1])
    return sorted(runs), flat_root


def list_runs(
    repo_id: str,
    revision: Optional[str] = None,
    token: Optional[str] = None,
) -> Tuple[List[str], bool]:
    """List the run directories published in a Hub repository.

    Returns ``(run_names, has_flat_root_layout)``. Raises if the repository
    cannot be listed (e.g. offline or private without a token).
    """
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(repo_id=repo_id, repo_type="model", revision=revision, token=token)
    return _discover_layout(files)


def _resolve_path_in_repo(
    repo_id: str,
    run_name: Optional[str],
    revision: Optional[str],
    token: Optional[str],
    local_files_only: bool,
    cache_root: Optional[Path],
) -> str:
    """Decide the repository sub-path that holds the requested run directory."""
    local_repo_dir = (cache_root or default_cache_root()) / repo_slug(repo_id)

    def _cached_candidates() -> List[str]:
        found: List[str] = []
        runs_root = local_repo_dir / "runs"
        if runs_root.is_dir():
            for child in sorted(runs_root.iterdir()):
                if child.is_dir() and (
                    list(child.glob("fold_*.pt")) or (child / "best_model.pt").exists()
                ):
                    found.append(f"runs/{child.name}")
        if list(local_repo_dir.glob("fold_*.pt")) or (local_repo_dir / "best_model.pt").exists():
            found.append("")
        return found

    def _resolve_cached() -> str:
        cached = _cached_candidates()
        if run_name:
            for candidate in (f"runs/{run_name}", run_name):
                if candidate in cached:
                    return candidate
            raise FileNotFoundError(
                f"Run {run_name!r} is not cached under {local_repo_dir}. "
                f"Cached: {cached or 'none'}."
            )
        if len(cached) == 1:
            return cached[0]
        if not cached:
            raise FileNotFoundError(f"No cached checkpoint found under {local_repo_dir}.")
        names = [c.split("/")[-1] if c else "<flat root>" for c in cached]
        raise ValueError(f"Multiple cached runs under {local_repo_dir}; choose one: {names}")

    if local_files_only:
        return _resolve_cached()

    try:
        runs, has_flat_root = list_runs(repo_id, revision=revision, token=token)
    except Exception as exc:
        # Offline / Hub unreachable: fall back to a previously downloaded copy.
        try:
            return _resolve_cached()
        except Exception:
            raise exc

    if run_name:
        if run_name in runs:
            return f"runs/{run_name}"
        if has_flat_root and run_name in {"root", ".", "/"}:
            return ""
        available = list(runs) + (["<flat root>"] if has_flat_root else [])
        raise ValueError(
            f"Run {run_name!r} not found in {repo_id}. Available: {available or 'none'}."
        )

    if len(runs) == 1 and not has_flat_root:
        return f"runs/{runs[0]}"
    if has_flat_root and not runs:
        return ""
    if not runs and not has_flat_root:
        raise FileNotFoundError(
            f"No fold_*.pt or best_model.pt found in {repo_id} "
            "(looked under runs/<run_name>/ and the repository root)."
        )
    available = list(runs) + (["<flat root>"] if has_flat_root else [])
    raise ValueError(
        f"Repository {repo_id} contains several runs: {available}. "
        "Pass --run-name (or use hf://<owner>/<repo>/<run_name>)."
    )


# ---------------------------------------------------------------------------
# Checkpoint selection
# ---------------------------------------------------------------------------
def select_checkpoint(run_dir: Path, fold: Optional[int] = None) -> Tuple[Path, Path]:
    """Pick a checkpoint inside a run directory, mirroring the local convention.

    Returns ``(checkpoint_path, run_dir)``.
    """
    run_dir = Path(run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    if run_dir.is_file():
        return run_dir, run_dir.parent

    if fold is not None:
        fold_path = run_dir / f"fold_{fold}.pt"
        if not fold_path.exists():
            available = sorted(p.name for p in run_dir.glob("fold_*.pt"))
            raise FileNotFoundError(
                f"Requested fold checkpoint not found: {fold_path}. Available: {available}."
            )
        return fold_path, run_dir

    fold_files = sorted(
        run_dir.glob("fold_*.pt"),
        key=lambda p: int(_FOLD_RE.match(p.name).group(1)) if _FOLD_RE.match(p.name) else 10**9,
    )
    if fold_files:
        return fold_files[0], run_dir

    best_model = run_dir / "best_model.pt"
    if best_model.exists():
        return best_model, run_dir

    raise FileNotFoundError(f"No fold_*.pt or best_model.pt found in {run_dir}")


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def fetch_run(
    repo_id: str,
    run_name: Optional[str] = None,
    revision: Optional[str] = None,
    cache_root: Optional[str] = None,
    token: Optional[str] = None,
    local_files_only: bool = False,
    force_download: bool = False,
) -> Path:
    """Download (or reuse) a run directory from a Hub repository.

    Returns the local path of the run directory, ready to be passed to
    ``attention_extraction.resolve_checkpoint`` / ``load_run_config`` or to
    ``extract_cross_attention.py --model <run_dir>``.
    """
    from huggingface_hub import snapshot_download

    root = Path(cache_root).expanduser() if cache_root else default_cache_root()
    local_repo_dir = root / repo_slug(repo_id)

    path_in_repo = _resolve_path_in_repo(
        repo_id,
        run_name,
        revision=revision,
        token=token,
        local_files_only=local_files_only,
        cache_root=root,
    )

    allow_patterns = None if path_in_repo == "" else [f"{path_in_repo}/**"]
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        revision=revision,
        local_dir=str(local_repo_dir),
        allow_patterns=allow_patterns,
        token=token,
        local_files_only=local_files_only,
        force_download=force_download,
    )

    run_dir = local_repo_dir / path_in_repo if path_in_repo else local_repo_dir
    if not run_dir.exists():
        raise FileNotFoundError(f"Download finished but run directory is missing: {run_dir}")
    # Verify that a usable checkpoint is present before returning.
    select_checkpoint(run_dir)
    return run_dir


def resolve_checkpoint(
    model_arg: str,
    run_dir: Optional[str] = None,
    fold: Optional[int] = None,
    cache_root: Optional[str] = None,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    local_files_only: bool = False,
) -> Tuple[Path, Path]:
    """Resolve ``hf://...`` (or a repo id) to ``(checkpoint_path, run_dir)``.

    ``model_arg`` must be a ``hf://`` spec; pass a repo id via ``run_dir`` when
    you only have the id on hand (``hf://`` is prepended automatically if the
    first segment looks like an owner and the value has exactly one ``/``).
    """
    if is_hf_spec(model_arg):
        repo_id, uri_run_name = parse_hf_spec(model_arg)
    else:
        repo_id = model_arg
        uri_run_name = None

    if run_dir and not is_hf_spec(model_arg):
        # Allow `--model owner/repo --run_dir <run_name>` for convenience.
        uri_run_name = run_dir

    fetched = fetch_run(
        repo_id,
        run_name=uri_run_name,
        revision=revision,
        cache_root=cache_root,
        token=token,
        local_files_only=local_files_only,
    )
    return select_checkpoint(fetched, fold)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch a trained CrossVOI run directory from the HuggingFace Hub "
            "(or inspect which runs a repository provides)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="Hub model repository id, e.g. <owner>/<repo>.",
    )
    group.add_argument(
        "--spec",
        type=str,
        default=None,
        help="HuggingFace spec: hf://<owner>/<repo>[/<run_name>].",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Run directory name inside the repository (needed when the repo holds several runs).",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Select fold_<k>.pt. Defaults to the lowest fold, else best_model.pt.",
    )
    parser.add_argument(
        "--cache-root",
        type=str,
        default=None,
        help="Local directory for downloaded checkpoints (default: <project_root>/models/hf or $CROSSVOI_HF_CACHE).",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Repository revision (branch, tag or commit). Defaults to the repo's main branch.",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Hub token for private repositories. Defaults to $HF_TOKEN / cached login.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Only list the runs available in the repository and exit.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Never contact the Hub; use a previously downloaded run directory.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download files even if they are already cached.",
    )
    parser.add_argument(
        "--print-checkpoint",
        action="store_true",
        help="Print only the checkpoint path on the last line (useful in shell scripts).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print a JSON object with the resolved paths instead of plain text.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.spec:
        repo_id, spec_run_name = parse_hf_spec(args.spec)
        if args.run_name and spec_run_name and args.run_name != spec_run_name:
            parser.error("--run-name conflicts with the run name embedded in --spec.")
        run_name = args.run_name or spec_run_name
    else:
        repo_id, run_name = args.repo_id, args.run_name

    if args.list:
        runs, has_flat_root = list_runs(repo_id, revision=args.revision, token=args.token)
        if has_flat_root:
            print("<flat root>  (checkpoints at the repository root)")
        for name in runs:
            print(name)
        if not runs and not has_flat_root:
            print(f"No runs found in {repo_id}.", file=sys.stderr)
            return 1
        return 0

    fetched = fetch_run(
        repo_id,
        run_name=run_name,
        revision=args.revision,
        cache_root=args.cache_root,
        token=args.token,
        local_files_only=args.local_files_only,
        force_download=args.force_download,
    )
    checkpoint, run_dir = select_checkpoint(fetched, args.fold)

    if args.json:
        print(
            json.dumps(
                {
                    "repo_id": repo_id,
                    "run_name": run_name,
                    "run_dir": str(run_dir),
                    "checkpoint": str(checkpoint),
                },
                ensure_ascii=False,
            )
        )
    else:
        print(f"Run directory: {run_dir}")
        print(f"Checkpoint:    {checkpoint}")
        if args.print_checkpoint:
            print(str(checkpoint))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
