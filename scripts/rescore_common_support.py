"""Add common-support scores to finished runs from their saved files, without refitting (audit F-03, F-11).

Runs made before the common support existed recorded 3D reference scores over the whole grid and
withheld scores over every frame. For each ``<run>/<subject>/`` with ``reconstruction.nii.gz`` and
``fitting.npz`` this computes what a current run records itself (:mod:`sonovision.eval.support`):

- ``common_support_fraction``: the share of the grid the compounding baseline observes from the
  saved fitting frames;
- ``reference_common/*`` and ``reference_unobserved/*``: the saved volume against the source volume
  on that footprint and outside it (only when the frames were resliced from that source);
- ``withheld_inside_*`` / ``withheld_beyond_*`` and per-frame ``support_fraction``;
- ``withheld_organ_psnr``: PSNR inside each withheld frame's organ mask.

Withheld scores are recomputed through :func:`sonovision.eval.protocols.evaluate_withheld` from the
planes the run scored (``withheld_rendered.npz``; for volume-rendered runs without it, the volume
reslice, which is what was scored). Every recomputed per-frame PSNR is checked against the one the run
recorded. Runs whose scored planes cannot be recovered get the inside/beyond split of their recorded
per-frame scores and no organ PSNR.

Results go to ``<subject>/rescored.json``. ``sonovision-results`` reads that file beside
``metrics.json`` and never lets it replace a metric the run recorded itself.

    python scripts/rescore_common_support.py outputs/trusted-crosssweep-* --workers 4
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from sonovision.data.io import load_sweep, load_volume
from sonovision.data.types import Sweep
from sonovision.eval.metrics import image_similarity
from sonovision.eval.protocols import evaluate_withheld, mean_defined, modelling_sweep
from sonovision.eval.results_table import RESCORED_FILE, file_sha256
from sonovision.eval.support import (
    INSIDE_FRACTION,
    SUPPORT_GRID_MM,
    SUPPORT_KERNEL_MM,
    SUPPORT_MARGIN_MM,
    frame_support_fractions,
    observed_support,
    resample_support,
    support_grid,
)
from sonovision.eval.thresholds import merge_rescored
from sonovision.eval.types import MetricReport, MetricValue
from sonovision.geometry.resample import resample_reference
from sonovision.recon.base import IntegrationStatus, MethodInfo, ReconstructionResult
from sonovision.recon.cache import ReconstructionCache
from sonovision.viz.scene import load_references, load_viewer_run

PSNR_CHECK_DB = 1e-4
"""Largest accepted difference between a recomputed and a recorded per-frame PSNR."""


SOURCE = "scripts/rescore_common_support.py"


def _already_rescored(case: Path) -> bool:
    """This script's metrics are in the case's current rescored.json (other scripts' entries do not count)."""
    path = case / RESCORED_FILE
    if not path.is_file():
        return False
    rescored = MetricReport.load(path)
    if rescored.metadata.get("metrics_sha256") != file_sha256(case / "metrics.json"):
        return False
    return SOURCE in (rescored.metadata.get("sources") or {}) or rescored.metadata.get("source") == SOURCE


def _commit() -> str | None:
    try:
        root = Path(__file__).resolve().parents[1]
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _ssim_window(run_dir: Path) -> int:
    from omegaconf import OmegaConf

    config = run_dir / "config.yaml"
    if config.is_file():
        value = OmegaConf.select(OmegaConf.load(config), "eval.reconstruction.ssim_window")
        if value is not None:
            return int(value)
    return 7


def _scored_planes(case_dir: Path, withheld: Sweep, render_mode: str | None) -> tuple[np.ndarray | None, str]:
    path = case_dir / "withheld_rendered.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            images = np.asarray(data["images"], dtype=np.float32)
        if images.shape == withheld.images.shape:
            return images, "withheld_rendered.npz"
    if render_mode == "volume":
        return None, "volume reslice (what a volume-rendered run scored)"
    return None, "recorded per-frame scores (scored planes not saved)"


def _from_recorded(report: MetricReport, withheld: Sweep, fractions: np.ndarray, inside: float) -> list[MetricValue]:
    """Inside/beyond means of the per-frame scores the run recorded (no renders available)."""
    recorded = {m.name: m for m in report.metrics}
    split: dict[str, list[MetricValue]] = {f"{p}_{k}": [] for p in ("inside", "beyond") for k in ("psnr", "ssim")}
    metrics: list[MetricValue] = []
    for index, fraction in enumerate(fractions):
        frame_id = withheld.frame_ids[index] if withheld.frame_ids is not None else str(index)
        prefix = f"withheld/{index:04d}_{frame_id}/"
        if not np.isfinite(fraction):
            continue
        metrics.append(MetricValue(f"{prefix}support_fraction", float(fraction), category="coverage"))
        part = "inside" if fraction >= inside else "beyond"
        for key in ("psnr", "ssim"):
            if f"{prefix}{key}" in recorded:
                split[f"{part}_{key}"].append(recorded[f"{prefix}{key}"])
    for name, values in split.items():
        unit = "dB" if name.endswith("psnr") else ""
        metrics.append(mean_defined(values, f"withheld_{name}", category="image_similarity", unit=unit))
    for part in ("inside", "beyond"):
        metrics.append(MetricValue(f"withheld_{part}_count", float(len(split[f"{part}_psnr"])), category="coverage"))
    return metrics


def rescore_subject(
    run_dir: Path,
    subject: str,
    data_root: str | None,
    kernel_mm: float,
    inside: float,
    cache_dir: Path | None = None,
    grid_mm: float = SUPPORT_GRID_MM,
    margin_mm: float = SUPPORT_MARGIN_MM,
) -> dict[str, Any]:
    case_dir = run_dir / subject
    report = MetricReport.load(case_dir / "metrics.json")
    volume = load_volume(case_dir / "reconstruction.nii.gz")
    fitting = load_sweep(case_dir / "fitting.npz")
    # The pipeline's own modelling sweep (keeps rigid_atol, which pose validation needs for some adapters).
    model = modelling_sweep(
        fitting, dataset=fitting.metadata.get("dataset"), synthetic=bool(report.metadata.get("synthetic", False))
    )
    # Runs that share fitting frames and grid (every method on one gap row) share the footprint: cached.
    cache = None if cache_dir is None else ReconstructionCache(cache_dir, mode="read_write")
    base_grid = support_grid(model, grid_mm, margin_mm)
    base = observed_support(model, base_grid, kernel_mm, cache=cache)
    support = resample_support(base, base_grid, volume.grid)
    window = _ssim_window(run_dir)
    metrics: list[MetricValue] = [MetricValue("common_support_fraction", float(support.mean()), category="coverage")]
    notes: dict[str, Any] = {}
    # The run scored a 3D reference only when the frames were resliced from it (or are synthetic).
    if any(m.name == "reference/ssim" and m.defined for m in report.metrics):
        references = load_references(load_viewer_run(run_dir, subject), data_root)
        if references.intensity is not None:
            reference, inside_reference = resample_reference(references.intensity, volume.grid)
            for prefix, region in (
                ("reference_common/", inside_reference & support),
                ("reference_unobserved/", inside_reference & ~support),
            ):
                metrics.extend(
                    image_similarity(volume.array, reference.array, mask=region, prefix=prefix, window_size=window)
                )
    withheld_path = case_dir / "withheld.npz"
    if withheld_path.is_file():
        withheld = load_sweep(withheld_path)
        fractions = frame_support_fractions(withheld, base, base_grid)
        render_mode = (report.metadata.get("reconstruction") or {}).get("render_mode")
        planes, source = _scored_planes(case_dir, withheld, render_mode)
        notes["withheld_planes"] = source
        if planes is None and render_mode != "volume":
            metrics.extend(_from_recorded(report, withheld, fractions, inside))
        else:
            lookup = None if planes is None else {p.tobytes(): i for i, p in enumerate(withheld.poses)}

            def renderer(pose: np.ndarray, shape_hw: tuple[int, int], spacing_rc: tuple[float, float]) -> np.ndarray:
                assert planes is not None and lookup is not None
                return planes[lookup[np.asarray(pose, dtype=withheld.poses.dtype).tobytes()]]

            result = ReconstructionResult(
                volume=volume,
                method=MethodInfo("rescored", IntegrationStatus.SIMPLIFIED, "saved run"),
                fit_seconds=0.0,
                poses=fitting.poses,
                pose_source=fitting.pose_source,
                plane_renderer=None if planes is None else renderer,
            )
            scored = evaluate_withheld(
                result,
                withheld,
                None,
                window_size=window,
                mask_metrics=False,
                support_fractions=fractions,
                inside_fraction=inside,
            )
            recorded = {m.name: m.value for m in report.metrics}
            diffs = [
                abs(m.value - recorded[m.name])
                for m in scored
                if m.name.startswith("withheld/")
                and m.name.endswith("/psnr")
                and m.defined
                and recorded.get(m.name) is not None
            ]
            notes["per_frame_psnr_max_abs_diff_db"] = float(max(diffs)) if diffs else None
            if diffs and max(diffs) > PSNR_CHECK_DB:
                raise RuntimeError(
                    f"{case_dir}: recomputed withheld PSNR differs from the recorded one by {max(diffs):.2e} dB"
                )
            metrics.extend(scored)
    present = {m.name for m in report.metrics}
    new = [m for m in metrics if m.name not in present]
    # Merged with what other rescoring scripts wrote (tuned/*, label errors); recorded metrics never replaced.
    merge_rescored(
        case_dir,
        new,
        source=SOURCE,
        notes={
            "commit": _commit(),
            "support_kernel_mm": kernel_mm,
            "support_grid_mm": grid_mm,
            "support_margin_mm": margin_mm,
            "volume_on_support_grid": bool(volume.grid.same_geometry(base_grid)),
            "inside_fraction": inside,
            **notes,
        },
    )
    values = {m.name: m.value for m in new}
    return {
        "run": run_dir.name,
        "subject": subject,
        "common_support_fraction": values.get("common_support_fraction"),
        "reference_common/ssim": values.get("reference_common/ssim"),
        "withheld_inside_count": values.get("withheld_inside_count"),
        **notes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="run directories (<run>/<subject>/metrics.json)")
    parser.add_argument("--data-root", default=None, help="move the runs' recorded data paths here")
    parser.add_argument("--kernel-mm", type=float, default=SUPPORT_KERNEL_MM)
    parser.add_argument("--grid-mm", type=float, default=SUPPORT_GRID_MM)
    parser.add_argument("--margin-mm", type=float, default=SUPPORT_MARGIN_MM)
    parser.add_argument("--inside-fraction", type=float, default=INSIDE_FRACTION)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="reconstruction cache for the footprints (e.g. data/cache/reconstructions); default: no cache",
    )
    parser.add_argument("--skip-existing", action="store_true", help="leave subjects that already have the file")
    args = parser.parse_args(argv)
    jobs = []
    for run_dir in args.runs:
        for metrics in sorted(run_dir.glob("*/metrics.json")):
            case = metrics.parent
            if not (case / "reconstruction.nii.gz").is_file() or not (case / "fitting.npz").is_file():
                continue
            if args.skip_existing and _already_rescored(case):
                continue
            jobs.append((run_dir, case.name))
    failures = 0
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [
            pool.submit(
                rescore_subject,
                run,
                subject,
                args.data_root,
                args.kernel_mm,
                args.inside_fraction,
                args.cache_dir,
                args.grid_mm,
                args.margin_mm,
            )
            for run, subject in jobs
        ]
        for (run, subject), future in zip(jobs, futures, strict=True):
            try:
                print(json.dumps(future.result()), flush=True)
            except Exception as exc:  # report every subject, then fail
                failures += 1
                print(json.dumps({"run": run.name, "subject": subject, "error": str(exc)}), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
