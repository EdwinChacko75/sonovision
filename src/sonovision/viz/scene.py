"""Finished run directories as viewer input: volumes, frames, scored planes, scores and references.

Pure NumPy and file I/O; nothing here fits, scores or draws. A *run* is an output directory of a
SonoVision CLI: ``<run>/<subject>/`` holds ``reconstruction.nii.gz``, ``segmentation.nii.gz``,
``fitting.npz``, ``withheld.npz``, ``metrics.json`` and, for runs since 2026-11-27,
``withheld_rendered.npz``; ``<run>/config.yaml`` is the resolved configuration.

Every number a viewer shows comes from the run's own ``metrics.json``. The reconstructed plane it
shows for a withheld pose is the plane that was scored whenever the run makes that possible, and
says so when it does not (:data:`SCORED_SOURCE_TEXT`). References are evaluation data (C3): they
are loaded for display only, through the run's own dataset adapter.
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from sonovision.data.io import load_sweep, load_volume
from sonovision.data.types import Sweep, Volume, VolumeGrid
from sonovision.eval.results_table import RunRecord, load_run
from sonovision.eval.types import MetricReport, MetricValue
from sonovision.geometry.transforms import resample_plane

ScoredSource = Literal["saved_render", "volume_reslice", "unscored_volume_reslice"]

#: Pane captions for where a reconstructed withheld plane comes from.
SCORED_SOURCE_TEXT: dict[str, str] = {
    "saved_render": "the scored render",
    "volume_reslice": "volume reslice, which is what was scored",
    "unscored_volume_reslice": "volume reslice, NOT the scored render (run saved no renders)",
}
FRAME_SCORE_KEYS = ("psnr", "ssim", "organ_dice")


@dataclass
class ViewerRun:
    """One subject of one finished run, as a viewer needs it."""

    label: str
    directory: Path
    subject: str
    volume: Volume
    segmentation: Volume | None
    fitting: Sweep | None
    withheld: Sweep | None
    scored: np.ndarray | None
    scored_source: ScoredSource | None
    report: MetricReport
    coverage: np.ndarray | None = None

    @property
    def case_dir(self) -> Path:
        return self.directory / self.subject

    @property
    def metadata(self) -> dict[str, Any]:
        return self.report.metadata

    @property
    def render_mode(self) -> str | None:
        return (self.metadata.get("reconstruction") or {}).get("render_mode")

    @property
    def method(self) -> str:
        return str(((self.metadata.get("reconstruction") or {}).get("method") or {}).get("name", "?"))

    @property
    def segmenter(self) -> str | None:
        name = ((self.metadata.get("segmentation") or {}).get("method") or {}).get("name")
        return None if name is None else str(name)

    @property
    def display_notice(self) -> str | None:
        notice = self.volume.metadata.get("display_notice")
        return None if notice is None else str(notice)

    @property
    def withheld_frame_ids(self) -> list[str]:
        if self.withheld is None:
            return []
        return list(self.withheld.frame_ids or [str(i) for i in range(self.withheld.n_frames)])

    def metric(self, name: str) -> MetricValue | None:
        return self.report.get(name)

    def frame_scores(self, index: int) -> dict[str, float | None]:
        """Stored per-frame scores of withheld frame ``index`` (``None`` where undefined or absent)."""
        ids = self.withheld_frame_ids
        if not 0 <= index < len(ids):
            raise IndexError(f"withheld frame {index} out of range for {len(ids)} frames")
        prefix = f"withheld/{index:04d}_{ids[index]}/"
        scores: dict[str, float | None] = {}
        for key in FRAME_SCORE_KEYS:
            metric = self.report.get(prefix + key)
            scores[key] = (
                float(metric.value) if metric is not None and metric.defined and metric.value is not None else None
            )
        return scores

    def frames_by_score(self, key: str = "psnr") -> dict[str, int]:
        """Worst, median and best withheld frame by a stored per-frame score (empty if none is defined)."""
        scored = [
            (value, i) for i in range(len(self.withheld_frame_ids)) if (value := self.frame_scores(i)[key]) is not None
        ]
        if not scored:
            return {}
        ordered = [i for _, i in sorted(scored)]
        return {"worst": ordered[0], "median": ordered[(len(ordered) - 1) // 2], "best": ordered[-1]}


def load_scored_renders(case_dir: Path, withheld: Sweep) -> np.ndarray | None:
    """The planes the pipeline scored, in ``withheld.npz`` order by construction, or ``None`` if not saved."""
    path = Path(case_dir) / "withheld_rendered.npz"
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as record:
        images = np.asarray(record["images"])
    if images.shape != withheld.images.shape or not np.isfinite(images).all():
        raise ValueError(f"{path}: saved scored planes have an invalid shape or nonfinite values")
    return images.astype(np.float32, copy=False)


def scored_planes(
    volume: Volume, withheld: Sweep, render_mode: str | None, saved: np.ndarray | None
) -> tuple[np.ndarray, ScoredSource]:
    """Reconstructed plane per withheld pose and where it comes from.

    Saved renders are what was scored. A volume-rendered run was scored on reslices of its volume,
    so reslicing reproduces them exactly. A model-rendered run without saved renders can only be
    shown as a volume reslice, which differs from what was scored and is labelled so.
    """
    if saved is not None:
        return saved, "saved_render"
    planes = np.stack(
        [
            resample_plane(volume, pose, withheld.frame_shape_hw, withheld.spacing_rc, mode="linear", fill_value=0.0)
            for pose in withheld.poses
        ]
    ).astype(np.float32)
    return planes, "volume_reslice" if render_mode == "volume" else "unscored_volume_reslice"


def load_viewer_run(run_dir: str | Path, subject: str, label: str | None = None) -> ViewerRun:
    """Load one subject of one run; raises when the files disagree with the scored report."""
    run_dir = Path(run_dir)
    case_dir = run_dir / subject
    if not (case_dir / "metrics.json").is_file():
        raise FileNotFoundError(f"{run_dir} has no {subject}/metrics.json")
    report = MetricReport.load(case_dir / "metrics.json")
    if report.subject_id != subject:
        raise ValueError(f"{case_dir}: metrics.json describes subject {report.subject_id!r}")
    volume = load_volume(case_dir / "reconstruction.nii.gz")
    segmentation_path = case_dir / "segmentation.nii.gz"
    segmentation = load_volume(segmentation_path) if segmentation_path.is_file() else None
    if segmentation is not None and not segmentation.grid.same_geometry(volume.grid):
        raise ValueError(f"{case_dir}: segmentation and reconstruction grids differ")
    fitting = load_sweep(case_dir / "fitting.npz") if (case_dir / "fitting.npz").is_file() else None
    withheld = load_sweep(case_dir / "withheld.npz") if (case_dir / "withheld.npz").is_file() else None
    scored: np.ndarray | None = None
    source: ScoredSource | None = None
    render_mode = (report.metadata.get("reconstruction") or {}).get("render_mode")
    if withheld is not None and withheld.n_frames:
        recorded = report.metadata.get("withheld_frame_ids")
        if recorded is not None and list(recorded) != list(withheld.frame_ids or []):
            raise ValueError(f"{case_dir}: withheld frame ids disagree with the scored report")
        scored, source = scored_planes(volume, withheld, render_mode, load_scored_renders(case_dir, withheld))
    coverage = None
    coverage_path = case_dir / "coverage_mask.nii.gz"
    if coverage_path.is_file():
        mask = load_volume(coverage_path)
        if mask.grid.same_geometry(volume.grid):
            coverage = mask.array > 0.5  # saved as a float volume
    return ViewerRun(
        label=label or run_dir.name,
        directory=run_dir,
        subject=subject,
        volume=volume,
        segmentation=segmentation,
        fitting=fitting,
        withheld=withheld,
        scored=scored,
        scored_source=source,
        report=report,
        coverage=coverage,
    )


def check_comparable(runs: Sequence[ViewerRun]) -> None:
    """Refuse to put runs side by side whose withheld frames differ (e.g. fraction vs gap protocol)."""
    if not runs:
        raise ValueError("at least one run is required")
    first = runs[0]
    for run in runs[1:]:
        if run.subject != first.subject:
            raise ValueError("runs shown together must describe the same subject")
        if run.withheld_frame_ids != first.withheld_frame_ids:
            raise ValueError(
                f"{run.label} withholds different frames from {first.label} for {run.subject}; "
                "view runs of different protocols in separate sessions"
            )


def load_runs(specs: Sequence[tuple[str | Path, str | None]], subject: str) -> list[ViewerRun]:
    """Load ``(path, label)`` run specs for one subject and check they can be compared frame by frame."""
    runs = [load_viewer_run(path, subject, label) for path, label in specs]
    labels = [run.label for run in runs]
    if len(set(labels)) != len(labels):
        raise ValueError(f"run labels must be unique, got {labels}")
    check_comparable(runs)
    return runs


def load_records(specs: Sequence[tuple[str | Path, str | None]]) -> list[RunRecord]:
    """Per-subject metric reports of every run, for cohort tables (no volumes are read)."""
    return [load_run(path, label) for path, label in specs]


def common_subjects(records: Sequence[RunRecord]) -> list[str]:
    if not records:
        return []
    return sorted(set.intersection(*(record.subjects for record in records)))


@dataclass
class References:
    """Evaluation references of one subject, for display only."""

    intensity: Volume | None
    labels: Volume | None
    origin: str


def load_references(run: ViewerRun) -> References:
    """Reference volumes through the dataset adapter recorded in ``<run>/config.yaml``.

    The adapter is built for this one subject where its constructor allows it, so discovery and
    validation stay cheap, and :meth:`SweepDataset.reference_volumes` skips building a sweep where
    the adapter supports that. The expert labels must sit on the lattice the run was scored on.
    """
    from hydra.utils import get_class, instantiate
    from omegaconf import OmegaConf

    config_path = run.directory / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"{config_path} is missing; references cannot be located")
    cfg = OmegaConf.load(config_path)
    if "data" not in cfg or "_target_" not in cfg.data:
        raise ValueError(f"{config_path} has no data adapter")
    parameters = inspect.signature(get_class(str(cfg.data._target_))).parameters
    overrides: dict[str, Any] = {}
    if "subjects" in parameters:
        overrides["subjects"] = [run.subject]
    if "validate" in parameters:
        overrides["validate"] = False
    dataset = instantiate(cfg.data, **overrides)
    intensity, labels = dataset.reference_volumes(run.subject)
    expected = run.metadata.get("segmentation_evaluation_grid")
    if (
        labels is not None
        and expected is not None
        and not labels.grid.same_geometry(VolumeGrid.from_dict(expected), atol=1e-3)
    ):
        raise ValueError(f"{run.label}: reference labels are not on the lattice {run.subject} was scored on")
    return References(intensity, labels, origin=f"{dataset.name} adapter from {config_path}")
