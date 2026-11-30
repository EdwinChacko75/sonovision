"""Push run outputs and the reconstruction cache to the team bucket, or pull them back.

    sonovision-sync push outputs/trusted-ultragauss-test       # records: metrics, configs, logs, tables, figures
    sonovision-sync push outputs/trusted-ultragauss-test --tier checkpoints
    sonovision-sync pull trusted-ultragauss-test --tier artefacts        # -> outputs/trusted-ultragauss-test
    sonovision-sync push-cache | pull-cache                              # data/cache/reconstructions
    sonovision-sync list [prefix]                                        # one level of run names in the bucket

A thin wrapper over ``aws s3 sync`` (the AWS CLI must be installed and signed in, ``aws sso login``).
The bucket layout mirrors the local tree: ``s3://<bucket>/outputs/<run>/`` and
``s3://<bucket>/data/cache/reconstructions/``. Tiers are cumulative: ``records`` (JSON, YAML, logs,
CSV, Markdown, HTML, PNG), ``artefacts`` (+ NIfTI and NumPy volumes, frame arrays and the viewer's
VTI/STL exports), ``checkpoints`` (+ Lightning checkpoints and TensorBoard logs), ``all`` (everything
except foundation-model weight files, ``*.pt``/``*.pth``/``*.safetensors``, which never belong in a
run directory). Nothing outside the output root or the reconstruction cache is ever uploaded, nothing
is deleted on either side, and ``.tmp`` files are always skipped. Run names are paths relative to ``outputs/``
and nest the way ``hydra.run.dir`` nests them (``<experiment>/<timestamp>`` unless a run directory
is given), so ``list`` shows one level at a time. The local ``outputs/aws`` mirror written by
``instance.sh pull-outputs`` is refused, so it can never be pushed back under itself.
``sync.after_run`` in the Hydra config pushes a tier automatically when an evaluate, reconstruct,
segment, benchmark, viewer (after its exports) or train run ends (never ``synth``), within
``sync.timeout_s`` (null or 0: no limit); a failed or timed-out push is logged and never fails the run.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

DEFAULT_BUCKET = "sonovision-capstone-216241083409"
BUCKET_ENV = "SONOVISION_S3_BUCKET"
OUTPUTS_PREFIX = "outputs"
CACHE_PREFIX = "data/cache/reconstructions"
MIRROR_DIR = "aws"  # instance.sh pull-outputs mirrors the whole bucket into outputs/aws
DEFAULT_TIMEOUT_S = 600.0
RECORD_PATTERNS: tuple[str, ...] = (
    "*.json",
    "*.yaml",
    "*.yml",
    "*.log",
    "*.csv",
    "*.md",
    "*.txt",
    "*.html",
    "*.png",
    "*.patch",  # git_diff.patch: the uncommitted code of a dirty run
)
ARTEFACT_PATTERNS: tuple[str, ...] = ("*.nii", "*.nii.gz", "*.npz", "*.npy", "*.svg", "*.vti", "*.stl")
CHECKPOINT_PATTERNS: tuple[str, ...] = ("*.ckpt", "*tfevents*")
TIERS: dict[str, tuple[str, ...] | None] = {
    "records": RECORD_PATTERNS,
    "artefacts": RECORD_PATTERNS + ARTEFACT_PATTERNS,
    "checkpoints": RECORD_PATTERNS + ARTEFACT_PATTERNS + CHECKPOINT_PATTERNS,
    "all": None,
}
ALWAYS_EXCLUDED: tuple[str, ...] = ("*.tmp", "*__pycache__*", "*.pt", "*.pth", "*.safetensors")
LOGGER = logging.getLogger("sonovision.cli.sync")


class SyncError(RuntimeError):
    """A sync request that must not proceed (bad tier, path outside the allowed roots, no AWS CLI)."""


def bucket_from_env(explicit: str | None = None) -> str:
    return explicit or os.environ.get(BUCKET_ENV) or DEFAULT_BUCKET


def output_root(override: str | Path | None = None) -> Path:
    """Where run directories live: ``--output-root``, ``$SONOVISION_OUTPUT_ROOT`` or ``./outputs``."""
    return Path(override or os.environ.get("SONOVISION_OUTPUT_ROOT") or Path.cwd() / "outputs").resolve()


def cache_root(data_root: str | Path | None = None) -> Path:
    """The reconstruction cache directory under the data root (``$SONOVISION_DATA_ROOT`` or ``./data``)."""
    root = Path(data_root or os.environ.get("SONOVISION_DATA_ROOT") or Path.cwd() / "data")
    return (root / "cache" / "reconstructions").resolve()


def run_name(run_dir: str | Path, root: Path) -> str:
    """The bucket-relative name of ``run_dir``; refuses anything outside ``root``."""
    resolved = Path(run_dir).resolve()
    try:
        relative = resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise SyncError(f"{resolved} is outside the output root {root}; only run directories are synced") from exc
    if relative == Path() or relative.parts[0] in {".", ".."}:
        raise SyncError(f"{resolved} is the output root itself; name one run directory under it")
    if relative.parts[0] == MIRROR_DIR:
        raise SyncError(
            f"{resolved} is inside the bucket mirror outputs/{MIRROR_DIR} (instance.sh pull-outputs); "
            "push the original run directory, not the mirror"
        )
    return relative.as_posix()


def filter_args(tier: str) -> list[str]:
    """``aws s3 sync`` include/exclude arguments for ``tier`` (later rules win, so excludes come last)."""
    if tier not in TIERS:
        raise SyncError(f"unknown tier {tier!r}; choose one of {', '.join(TIERS)}")
    patterns = TIERS[tier]
    args: list[str] = []
    if patterns is not None:
        args += ["--exclude", "*"]
        for pattern in patterns:
            args += ["--include", pattern]
    for pattern in ALWAYS_EXCLUDED:
        args += ["--exclude", pattern]
    return args


def sync_command(source: str, destination: str, tier: str, *, dry_run: bool = False) -> list[str]:
    command = ["aws", "s3", "sync", source, destination, *filter_args(tier)]
    if dry_run:
        command.append("--dryrun")
    return command


def run_aws(command: Sequence[str], *, timeout: float | None = None) -> int:
    """Run the AWS CLI; a ``timeout`` (seconds) kills it and raises ``subprocess.TimeoutExpired``."""
    executable = shutil.which(command[0])
    if executable is None:
        raise SyncError("the AWS CLI (`aws`) is not installed or not on PATH; see docs/compute.md")
    LOGGER.info("running: %s", " ".join(command))
    return subprocess.run([executable, *command[1:]], check=False, timeout=timeout).returncode


def push_run(
    run_dir: str | Path,
    tier: str,
    *,
    bucket: str,
    root: Path,
    dry_run: bool = False,
    timeout: float | None = None,
) -> int:
    name = run_name(run_dir, root)
    source = Path(run_dir).resolve()
    if not source.is_dir():
        raise SyncError(f"{source} is not a directory")
    command = sync_command(str(source), f"s3://{bucket}/{OUTPUTS_PREFIX}/{name}", tier, dry_run=dry_run)
    return run_aws(command, timeout=timeout)


def pull_run(name: str, tier: str, *, bucket: str, root: Path, dry_run: bool = False) -> int:
    destination = root / name
    run_name(destination, root)  # the name must stay under the output root
    return run_aws(sync_command(f"s3://{bucket}/{OUTPUTS_PREFIX}/{name}", str(destination), tier, dry_run=dry_run))


def push_cache(*, bucket: str, cache_dir: Path, dry_run: bool = False) -> int:
    if not cache_dir.is_dir():
        raise SyncError(f"reconstruction cache {cache_dir} does not exist yet")
    return run_aws(sync_command(str(cache_dir), f"s3://{bucket}/{CACHE_PREFIX}", "all", dry_run=dry_run))


def pull_cache(*, bucket: str, cache_dir: Path, dry_run: bool = False) -> int:
    return run_aws(sync_command(f"s3://{bucket}/{CACHE_PREFIX}", str(cache_dir), "all", dry_run=dry_run))


def list_runs(*, bucket: str, prefix: str = "") -> int:
    """One level of names under ``outputs/<prefix>/``; run names nest like ``hydra.run.dir``."""
    below = prefix.strip("/")
    return run_aws(["aws", "s3", "ls", f"s3://{bucket}/{OUTPUTS_PREFIX}/" + (f"{below}/" if below else "")])


def sync_after_run(sync_cfg: Mapping[str, Any] | None, run_dir: str | Path, root: str | Path) -> None:
    """Post-run hook: push ``run_dir`` at the configured tier within ``timeout_s``. Logs problems, never raises."""
    settings = dict(sync_cfg or {})
    tier = settings.get("after_run")
    if not tier:
        return
    bucket = bucket_from_env(settings.get("bucket"))
    limit = settings.get("timeout_s", DEFAULT_TIMEOUT_S)
    for handler in logging.getLogger().handlers:  # the job log is a record: ship everything written so far
        handler.flush()
    try:
        timeout = None if limit is None or float(limit) <= 0 else float(limit)  # null or 0: no limit
        code = push_run(run_dir, str(tier), bucket=bucket, root=Path(root).resolve(), timeout=timeout)
    except subprocess.TimeoutExpired:
        LOGGER.warning(
            "post-run sync of %s gave up after %s s; push it later with sonovision-sync push", run_dir, timeout
        )
        return
    except (SyncError, OSError, TypeError, ValueError) as exc:
        LOGGER.warning("post-run sync skipped: %s", exc)
        return
    if code != 0:
        LOGGER.warning(
            "post-run sync of %s failed (aws exit %d); push it later with sonovision-sync push", run_dir, code
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bucket", help=f"S3 bucket (default ${BUCKET_ENV} or {DEFAULT_BUCKET})")
    parser.add_argument(
        "--output-root", help="directory that holds run directories (default $SONOVISION_OUTPUT_ROOT or ./outputs)"
    )
    parser.add_argument(
        "--data-root", help="data root holding cache/reconstructions (default $SONOVISION_DATA_ROOT or ./data)"
    )
    parser.add_argument("--dry-run", action="store_true", help="show what would be transferred (aws --dryrun)")
    commands = parser.add_subparsers(dest="command", required=True)
    push = commands.add_parser("push", help="local run directories -> bucket")
    push.add_argument("runs", nargs="+", help="run directories under the output root")
    push.add_argument("--tier", default="records", choices=list(TIERS))
    pull = commands.add_parser("pull", help="bucket -> local run directories")
    pull.add_argument("names", nargs="+", help="run names as listed by `list`")
    pull.add_argument("--tier", default="records", choices=list(TIERS))
    commands.add_parser("push-cache", help="data/cache/reconstructions -> bucket")
    commands.add_parser("pull-cache", help="bucket -> data/cache/reconstructions")
    listing = commands.add_parser("list", help="one level of run names in the bucket")
    listing.add_argument("prefix", nargs="?", default="", help="look one level below this name (default: top level)")
    args = parser.parse_args(argv)
    bucket = bucket_from_env(args.bucket)
    root = output_root(args.output_root)
    cache_dir = cache_root(args.data_root)
    try:
        codes: list[int] = []
        if args.command == "push":
            codes = [push_run(run, args.tier, bucket=bucket, root=root, dry_run=args.dry_run) for run in args.runs]
        elif args.command == "pull":
            codes = [pull_run(name, args.tier, bucket=bucket, root=root, dry_run=args.dry_run) for name in args.names]
        elif args.command == "push-cache":
            codes = [push_cache(bucket=bucket, cache_dir=cache_dir, dry_run=args.dry_run)]
        elif args.command == "pull-cache":
            codes = [pull_cache(bucket=bucket, cache_dir=cache_dir, dry_run=args.dry_run)]
        elif args.command == "list":
            codes = [list_runs(bucket=bucket, prefix=args.prefix)]
    except SyncError as exc:
        raise SystemExit(str(exc)) from exc
    except OSError as exc:
        raise SystemExit(f"the AWS CLI could not be run: {exc}") from exc
    failed = [code for code in codes if code != 0]
    if failed:
        raise SystemExit(f"aws exited with {failed[0]}")


if __name__ == "__main__":
    main()
