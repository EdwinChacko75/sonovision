"""Capture environment information for reproducibility records."""

from __future__ import annotations

import hashlib
import json
import os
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


def _git_bytes(repo_root: Path, *args: str) -> bytes:
    """Raw git output: diffs keep their exact bytes (CRLF, non-UTF-8 content) so the patch applies."""
    return subprocess.check_output(["git", *args], cwd=repo_root, stderr=subprocess.DEVNULL)


def _status_entries(repo_root: Path) -> list[tuple[str, str]]:
    """``(XY, path)`` per changed path, from ``git status --porcelain -z --untracked-files=all``.

    ``-z`` keeps paths unquoted (spaces, non-ASCII) and ``--untracked-files=all`` lists every file in
    an untracked directory instead of the directory alone.
    """
    tokens = _git_bytes(repo_root, "status", "--porcelain=v1", "-z", "--untracked-files=all").split(b"\0")
    entries: list[tuple[str, str]] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        index += 1
        if len(token) < 4:
            continue
        code, path = token[:2].decode("ascii", "replace"), os.fsdecode(token[3:])
        if code[0] in "RC":  # renames and copies carry their source path as the next token
            index += 1
        entries.append((code, path))
    return entries


def _git_info(repo_root: Path | None) -> dict[str, Any]:
    """Commit and working-tree state.

    ``dirty`` is true for any change, untracked files included (the historical flag);
    ``tracked_changes`` only for edits to tracked files, which is what can change a result.
    """
    if repo_root is None:
        return {}
    try:
        commit = _git(repo_root, "rev-parse", "HEAD").strip()
        entries = _status_entries(repo_root)
        untracked = sorted(path for code, path in entries if code == "??")
        return {
            "commit": commit,
            "dirty": bool(entries),
            "tracked_changes": any(code != "??" for code, _ in entries),
            "status": [f"{code} {path}" for code, path in entries],
            "untracked": untracked,
        }
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return {}


def working_tree_diff(repo_root: Path, untracked: list[str]) -> tuple[bytes, list[str]]:
    """``git diff HEAD`` plus untracked source files (under src/, configs/, scripts/) as new-file diffs.

    Returns the patch bytes and the untracked source files left out (larger than 1 MB or unreadable),
    so a run records exactly what its patch cannot restore. Untracked files elsewhere (logs, notes,
    outputs) are listed in ``environment.json`` but never patched.
    """
    parts = [_git_bytes(repo_root, "diff", "HEAD", "--binary")]
    skipped: list[str] = []
    for name in untracked:
        if not name.startswith(_UNTRACKED_SOURCE_DIRS):
            continue
        path = repo_root / name
        try:
            too_large = not path.is_file() or path.stat().st_size > _UNTRACKED_MAX_BYTES
        except OSError:
            too_large = True
        if too_large:
            skipped.append(name)
            continue
        # --no-index exits 1 when the files differ, which they always do here.
        result = subprocess.run(
            ["git", "diff", "--no-index", "--binary", "--", "/dev/null", name],
            cwd=repo_root,
            capture_output=True,
            check=False,
        )
        if result.returncode not in (0, 1):
            skipped.append(name)
            continue
        parts.append(result.stdout)
    return b"".join(parts), skipped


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
            diff, skipped = working_tree_diff(repo_root, list(git.get("untracked", [])))
        except (subprocess.CalledProcessError, FileNotFoundError, OSError):
            diff, skipped = b"", []
            git["diff_error"] = "git diff failed; the uncommitted code was not saved"
        if diff:
            (output_dir / DIFF_FILE).write_bytes(diff)
            git["diff_file"] = DIFF_FILE
            git["diff_sha256"] = hashlib.sha256(diff).hexdigest()
        if skipped:
            git["diff_skipped"] = skipped
    path.write_text(json.dumps(info, indent=2))
    return path
