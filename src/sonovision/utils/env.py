"""Capture environment information for reproducibility records."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

_TRACKED_PACKAGES = (
    "sonovision",
    "torch",
    "lightning",
    "torchmetrics",
    "hydra-core",
    "omegaconf",
    "numpy",
    "scipy",
    "SimpleITK",
    "nibabel",
    "scikit-image",
    "monai",
    "pyvista",
    "vtk",
    "nnunetv2",
    "sam2",
)


def _package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in _TRACKED_PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


DIFF_FILE = "git_diff.patch"
"""Uncommitted changes of the run's checkout, saved next to ``environment.json`` (audit F-10)."""

_UNTRACKED_SOURCE_DIRS = ("src/", "configs/", "scripts/")
_UNTRACKED_MAX_BYTES = 1_000_000


def _git(repo_root: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo_root, text=True, stderr=subprocess.DEVNULL)


def _git_info(repo_root: Path | None) -> dict[str, Any]:
    """Commit and working-tree state.

    ``dirty`` is true for any change, untracked files included (the historical flag);
    ``tracked_changes`` only for edits to tracked files, which is what can change a result.
    """
    if repo_root is None:
        return {}
    try:
        commit = _git(repo_root, "rev-parse", "HEAD").strip()
        status = [line for line in _git(repo_root, "status", "--porcelain").splitlines() if line.strip()]
        untracked = sorted(line[3:] for line in status if line.startswith("??"))
        tracked = [line for line in status if not line.startswith("??")]
        return {
            "commit": commit,
            "dirty": bool(status),
            "tracked_changes": bool(tracked),
            "status": status,
            "untracked": untracked,
        }
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return {}


def working_tree_diff(repo_root: Path, untracked: list[str]) -> str:
    """``git diff HEAD`` plus untracked source files (under src/, configs/, scripts/) as new-file diffs."""
    parts = [_git(repo_root, "diff", "HEAD", "--binary")]
    for name in untracked:
        path = repo_root / name
        if not name.startswith(_UNTRACKED_SOURCE_DIRS) or not path.is_file():
            continue
        if path.stat().st_size > _UNTRACKED_MAX_BYTES:
            continue
        # --no-index exits 1 when the files differ, which they always do here.
        result = subprocess.run(
            ["git", "diff", "--no-index", "--binary", "--", "/dev/null", name],
            cwd=repo_root,
            text=True,
            capture_output=True,
            check=False,
        )
        parts.append(result.stdout)
    return "".join(parts)


def collect_environment_info(repo_root: Path | None = None) -> dict[str, Any]:
    """Return a JSON-serialisable snapshot of the runtime environment."""
    info: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": _package_versions(),
        "git": _git_info(repo_root),
    }
    try:
        import torch

        info["torch"] = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
            "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        }
    except ImportError:  # pragma: no cover
        info["torch"] = None
    return info


def save_environment_info(output_dir: Path, repo_root: Path | None = None) -> Path:
    """Write ``environment.json`` into ``output_dir`` and return its path.

    A checkout with uncommitted changes also writes :data:`DIFF_FILE` (tracked edits plus untracked
    source files), so the exact code of a dirty run can be restored.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "environment.json"
    info = collect_environment_info(repo_root)
    git = info.get("git") or {}
    if repo_root is not None and git.get("dirty"):
        try:
            diff = working_tree_diff(repo_root, list(git.get("untracked", [])))
        except (subprocess.CalledProcessError, FileNotFoundError, OSError):
            diff = ""
        if diff:
            (output_dir / DIFF_FILE).write_text(diff)
            git["diff_file"] = DIFF_FILE
            git["diff_sha256"] = hashlib.sha256(diff.encode()).hexdigest()
    path.write_text(json.dumps(info, indent=2))
    return path
