"""Browser viewer for finished runs: a review mode (is the reconstruction and segmentation good?)
and a learn mode (the educational display of a reconstruction and its labelled parts).

Served with trame from this machine only: the 3D view is rendered here on the GPU (EGL) and only
images reach the browser. The server listens on a loopback address and refuses clients without the
per-launch secret in the URL; panes are sent in that authenticated channel, never as files.
Educational use only; nothing here is a diagnostic tool.

``ViewerSession`` holds the data (pure NumPy, no rendering); ``ViewerApp`` binds it to one PyVista
scene and the page. Every number shown is read from the runs' own ``metrics.json``.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import uuid
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from sonovision.data.types import Volume, VolumeGrid
from sonovision.geometry.transforms import resample_plane
from sonovision.viz.compare import (
    IntensityComparison,
    LabelComparison,
    compare_intensity,
    compare_labels,
    grid_slice,
    outside_grid_voxels,
    panel_image,
    predicted_outline,
    reference_labels_on_grid,
    slice_spacing,
)
from sonovision.viz.scene import (
    SCORED_SOURCE_TEXT,
    References,
    ViewerRun,
    common_subjects,
    dataset_citations,
    load_records,
    load_references,
    load_runs,
)
from sonovision.viz.viewer import DISCLAIMER

Mode = Literal["review", "learn"]
LabelSource = Literal["prediction", "reference"]

#: Per-method rows of the metrics card: (metric name, caption, digits).
METRIC_ROWS = (
    ("withheld_psnr", "withheld PSNR (dB)", 2),
    ("withheld_ssim", "withheld SSIM", 3),
    ("reference/ssim", "3D SSIM vs source", 3),
    ("whole_organ_dice", "organ Dice", 3),
    ("mssd_mm", "MSSD (mm)", 2),
    ("hd95_mm", "HD95 (mm)", 2),
    ("reconstruction_fit_seconds", "fit (s)", 0),
)
COHORT_METRICS = ("whole_organ_dice", "mssd_mm", "withheld_psnr", "withheld_ssim", "reference/ssim")
EXPERT_RGB = (50, 205, 50)
PREDICTED_RGB = (255, 99, 71)
ERROR_RANGE = 0.25  # absolute intensity error mapped to the brightest colour (as viz/diagnostics.py)
DIFFERENCE_RANGE = 0.5  # signed difference mapped to the ends of the diverging map
CACHED_SUBJECTS = 2


def _grid_key(volume: Volume) -> str:
    return json.dumps(volume.grid.to_dict(), sort_keys=True)


def _format(value: float | None, digits: int) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


@dataclass
class SubjectData:
    """Everything shown for one subject: its runs and their display-grid comparisons."""

    subject: str
    runs: list[ViewerRun]
    intensity: dict[str, IntensityComparison] = field(default_factory=dict)
    labels: dict[str, LabelComparison] = field(default_factory=dict)
    expert_labels: dict[str, Volume] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def run(self, label: str) -> ViewerRun:
        for run in self.runs:
            if run.label == label:
                return run
        raise KeyError(label)


class ViewerSession:
    """Runs, subjects and references; comparisons computed once per subject, lattices then dropped."""

    def __init__(
        self,
        specs: Sequence[tuple[str | Path, str | None]],
        mode: Mode = "review",
        subject: str | None = None,
        *,
        with_references: bool = True,
        data_root: str | Path | None = None,
        references_loader: Callable[..., References] = load_references,
    ) -> None:
        if mode not in ("review", "learn"):
            raise ValueError("mode must be 'review' or 'learn'")
        if mode == "learn" and len(specs) != 1:
            raise ValueError("learn mode shows one run")
        self.specs = [(Path(path), label) for path, label in specs]
        self.mode: Mode = mode
        self.records = load_records(self.specs)
        self.subjects = common_subjects(self.records)
        if not self.subjects:
            raise ValueError("the runs have no subject in common")
        self.with_references = with_references
        self.data_root = data_root
        self._load_references = references_loader
        self._cache: OrderedDict[str, SubjectData] = OrderedDict()
        self.current = self.load(subject or self.subjects[0])

    @property
    def labels(self) -> list[str]:
        return [run.label for run in self.current.runs]

    def load(self, subject: str) -> SubjectData:
        if subject not in self.subjects:
            raise KeyError(f"{subject} is not a subject of every run")
        if subject in self._cache:
            self._cache.move_to_end(subject)
            return self._cache[subject]
        data = SubjectData(subject, load_runs(self.specs, subject))
        if self.with_references:
            self._attach_references(data)
        self._cache[subject] = data
        while len(self._cache) > CACHED_SUBJECTS:
            self._cache.popitem(last=False)
        return data

    def _attach_references(self, data: SubjectData) -> None:
        try:
            references = self._load_references(data.runs[0], data_root=self.data_root)
        except (FileNotFoundError, KeyError, OSError, ValueError) as exc:
            data.notes.append(f"References unavailable: {exc}")
            return
        intensity_by_grid: dict[str, IntensityComparison] = {}
        labels_by_grid: dict[str, tuple[Volume, np.ndarray]] = {}
        outside_by_grid: dict[str, int] = {}
        for run in data.runs:
            key = _grid_key(run.volume)
            if references.intensity is not None:
                if key not in intensity_by_grid:
                    intensity_by_grid[key] = compare_intensity(run.volume, references.intensity)
                data.intensity[run.label] = intensity_by_grid[key]
            if references.labels is None:
                continue
            expected = run.metadata.get("segmentation_evaluation_grid")
            if expected is not None and not references.labels.grid.same_geometry(
                VolumeGrid.from_dict(expected), atol=1e-3
            ):
                data.notes.append(f"{run.label}: scored on a different reference lattice; no label overlay")
                continue
            if key not in labels_by_grid:
                labels_by_grid[key] = reference_labels_on_grid(references.labels, run.volume.grid)
                outside_by_grid[key] = outside_grid_voxels(references.labels, run.volume.grid)
            data.expert_labels[run.label] = labels_by_grid[key][0]
            if run.segmentation is not None:
                data.labels[run.label] = compare_labels(
                    run.segmentation, references.labels, labels_by_grid[key], outside_by_grid[key]
                )
        if references.intensity is None:
            data.notes.append("No intensity reference for this dataset: reference volume and differences are hidden")


# ---------------------------------------------------------------------------- the page
class ViewerApp:
    """One trame page and one PyVista scene bound to a :class:`ViewerSession`."""

    def __init__(
        self,
        session: ViewerSession,
        server: Any = None,
        *,
        label_source: LabelSource = "prediction",
        snapshot_dir: str | Path | None = None,
        window_size: tuple[int, int] = (1000, 800),
    ) -> None:
        import pyvista as pv
        from trame.app import get_server

        from sonovision.viz.layers import Scene

        if label_source not in ("prediction", "reference"):
            raise ValueError("label_source must be 'prediction' or 'reference'")
        if label_source == "reference" and not session.with_references:
            raise ValueError("expert labels need references")
        self.session = session
        self.mode = session.mode
        self.label_source: LabelSource = label_source
        # Default next to the first run (outputs/viewer/ for runs under the ignored outputs/), not the cwd.
        self.snapshot_dir = (
            Path(snapshot_dir) if snapshot_dir is not None else session.specs[0][0].resolve().parent / "viewer"
        )
        self.server = server or get_server(f"sonovision-viewer-{uuid.uuid4().hex[:8]}", client_type="vue3")
        self.state, self.ctrl = self.server.state, self.server.controller
        self.plotter = pv.Plotter(off_screen=True, window_size=list(window_size))
        self.scene = Scene(self.plotter)
        self._label_ids: list[int] = []
        self._pending: str | None = None  # subject being loaded off the event loop
        self._initial_state()
        self._bind()
        self.show_subject(session.current)
        self.scene.reset_camera()
        self._build_ui()

    # ------------------------------------------------------------------ state
    def _initial_state(self) -> None:
        s = self.state
        s.update(
            {
                "mode": self.mode,
                "disclaimer": DISCLAIMER,
                "citations": dataset_citations([record.directory for record in self.session.records]),
                "busy": False,
                "status": "",
                "subjects": self.session.subjects,
                "subject": self.session.current.subject,
                "methods": self.session.labels,
                "method": self.session.labels[0],
                "volume_source": "reconstruction",
                "volume_sources": ["reconstruction", "reference", "off"]
                if self.mode == "review"
                else ["reconstruction", "off"],
                "opacity_presets": ["faint", "soft", "dense"],
                "opacity_preset": "soft",
                "opacity_scale": 1.0,
                "window": [0.0, 1.0],
                "show_slices": self.mode == "learn",  # review shows slices in the comparison strip
                "slice_opacity": 0.6,
                "slice_i": 0,
                "slice_j": 0,
                "slice_k": 0,
                "slice_max": [1, 1, 1],
                "clip_on": False,
                "clip_axis": 0,
                "clip_pos": 0.5,
                "notes": [],
                "notice": "",
                # review
                "show_pred": True,
                "op_pred": 0.5,
                "show_expert": True,
                "op_expert": 0.35,
                "show_fp": False,
                "show_fn": False,
                "op_errors": 0.8,
                "show_support": False,
                "has_reference": False,
                "has_support": False,
                "overlay_note": "",
                "show_frame": True,
                "frame_index": 0,
                "frame_count": 1,
                "frame_measured": "",
                "frame_scored": "",
                "frame_error": "",
                "frame_caption": "",
                "frame_picks": {},
                "strip_axis": 2,
                "strip_ref": "",
                "strip_recon": "",
                "strip_diff": "",
                "strip_caption": "",
                "metric_headers": [],
                "metric_rows": [],
                "cohort_metric": "whole_organ_dice",
                "cohort_metrics": list(COHORT_METRICS),
                "cohort_rows": [],
                # learn
                "label_items": [],
                "label_title": "",
                "probe_index": 0,
                "probe_count": 1,
                "probe_frame": "",
                "probe_recon": "",
                "probe_caption": "",
                "snapshot": "",
            }
        )

    @property
    def data(self) -> SubjectData:
        return self.session.current

    @property
    def run(self) -> ViewerRun:
        return self.data.run(self.state.method)

    def _bind(self) -> None:
        s, c = self.state, self.ctrl
        s.change("subject")(self._on_subject)
        s.change("method")(lambda **_: self._refresh(self.update_method))
        s.change("volume_source")(lambda **_: self._refresh(self.update_volume))
        s.change("opacity_preset", "opacity_scale", "window")(lambda **_: self._refresh(self.style_volume))
        s.change("show_slices", "slice_opacity", "slice_i", "slice_j", "slice_k")(
            lambda **_: self._refresh(self.update_slices, self.update_strip)
        )
        s.change("clip_on", "clip_axis", "clip_pos")(lambda **_: self._refresh(self.update_clip))
        s.change("show_pred", "op_pred", "show_expert", "op_expert", "show_fp", "show_fn", "op_errors", "show_support")(
            lambda **_: self._refresh(self.update_review_layers)
        )
        s.change("frame_index", "show_frame")(lambda **_: self._refresh(self.update_frame))
        s.change("strip_axis")(lambda **_: self._refresh(self.update_strip))
        s.change("cohort_metric")(lambda **_: self._refresh(self.update_cohort))
        s.change("probe_index")(lambda **_: self._refresh(self.update_probe))
        c.set_subject = self.request_subject
        c.pick_frame = self.pick_frame
        c.toggle_label = self.toggle_label
        c.label_opacity = self.set_label_opacity
        c.save_screenshot = self._on_screenshot
        c.reset_camera = self.reset_camera

    def _refresh(self, *updates: Callable[[], None]) -> None:
        for update in updates:
            update()
        self.ctrl.view_update()

    # ------------------------------------------------------------------ subject and method
    def _on_subject(self, subject: str, **_: Any) -> None:
        if subject not in (self.data.subject, self._pending):
            self.request_subject(subject)

    def request_subject(self, subject: str) -> bool:
        """Load a subject off the event loop (a cold TRUSTED cache takes minutes), then redraw.

        One load at a time: a request while another is pending is ignored (returns False), and the
        page's own ``subject`` update does not schedule a second load of the same subject.
        """
        if self._pending is not None or subject == self.data.subject:
            return False
        self._pending = subject
        self.state.subject = subject
        self.state.busy = True
        self.state.status = f"Loading {subject}…"

        async def switch() -> None:
            try:
                data = await asyncio.get_running_loop().run_in_executor(None, self.session.load, subject)
            except Exception as exc:  # reported on the page; the server keeps running
                self._pending = None
                with self.state:
                    self.state.busy, self.state.status = False, f"Could not load {subject}: {exc}"
                    self.state.subject = self.data.subject
                return
            self._pending = None
            with self.state:
                try:
                    self.show_subject(data)
                    self.state.status = ""
                except Exception as exc:  # reported on the page; the selector must not stay disabled
                    self.state.status = f"Could not draw {subject}: {exc}"
                    self.state.subject = self.data.subject  # else the next flush would request it again
                finally:
                    self.state.busy = False
            self.ctrl.view_update()

        from trame.app import asynchronous

        asynchronous.create_task(switch())
        return True

    def show_subject(self, data: SubjectData) -> None:
        """Make ``data`` current and redraw every layer and pane for it."""
        self.session.current = data
        s = self.state
        s.subject = data.subject
        s.methods = [run.label for run in data.runs]
        if s.method not in s.methods:
            s.method = s.methods[0]
        grid = data.runs[0].volume.grid
        s.slice_max = [n - 1 for n in grid.shape_xyz]
        s.slice_i, s.slice_j, s.slice_k = [(n - 1) // 2 for n in grid.shape_xyz]
        s.notes = list(data.notes)
        first = data.runs[0].fitting
        # Start the probe mid-sweep: the first frame of a sweep usually sits at its edge, outside the organ.
        s.probe_index = 0 if first is None else first.n_frames // 2
        self.update_method()
        self.update_cohort()

    def update_method(self) -> None:
        run, s = self.run, self.state
        labels = "" if not run.segmenter else f" + {run.segmenter}"
        if run.segmentation_route == "frames":
            labels += " (frames route: 2D segmentation fused onto this grid)"
        notices = [f"{run.label}: {run.method}{labels}"]
        if run.display_notice:
            notices.append(run.display_notice)
        s.notice = " · ".join(notices)
        s.has_reference = run.label in self.data.intensity
        s.has_support = run.coverage is not None
        if not s.has_reference and s.volume_source == "reference":
            s.volume_source = "reconstruction"
        # Slider ranges follow the run on show: runs of one subject may sit on different grids.
        shape = run.volume.grid.shape_xyz
        s.slice_max = [n - 1 for n in shape]
        s.slice_i, s.slice_j, s.slice_k = [
            int(np.clip(int(value), 0, n - 1))
            for value, n in zip((s.slice_i, s.slice_j, s.slice_k), shape, strict=True)
        ]
        self.update_volume()  # re-slices too
        self.update_clip()
        if self.mode == "review":
            s.frame_count = max(1, len(run.withheld_frame_ids))
            s.frame_index = min(int(s.frame_index), s.frame_count - 1)
            s.frame_picks = run.frames_by_score("psnr")
            self.update_review_layers(rebuild=True)
            self.update_frame()
            self.update_strip()
            self.update_metrics()
        else:
            self.update_labels(rebuild=True)
            s.probe_count = max(1, 0 if run.fitting is None else run.fitting.n_frames)
            s.probe_index = min(int(s.probe_index), s.probe_count - 1)
            self.update_probe()

    # ------------------------------------------------------------------ volume, slices, clipping
    def _shown_volume(self) -> Volume | None:
        source = self.state.volume_source
        if source == "off":
            return None
        if source == "reference" and self.run.label in self.data.intensity:
            return self.data.intensity[self.run.label].reference
        return self.run.volume

    def update_volume(self) -> None:
        s = self.state
        self.scene.set_volume(self._shown_volume(), preset=s.opacity_preset, scale=s.opacity_scale, window=s.window)
        self.update_slices()

    def style_volume(self) -> None:
        s = self.state
        self.scene.style_volume(preset=s.opacity_preset, scale=s.opacity_scale, window=s.window)
        self.scene.set_slice_window(s.window)

    def update_slices(self) -> None:
        s = self.state
        volume = self._shown_volume() or self.run.volume
        self.scene.set_slices(
            volume,
            (int(s.slice_i), int(s.slice_j), int(s.slice_k)),
            window=s.window,
            opacity=s.slice_opacity,
            visible=bool(s.show_slices),
        )

    def update_clip(self) -> None:
        s = self.state
        self.scene.set_clip(bool(s.clip_on), int(s.clip_axis), float(s.clip_pos), self.run.volume.grid)

    # ------------------------------------------------------------------ review layers and panes
    def _expert_mask(self, run: ViewerRun) -> np.ndarray | None:
        comparison = self.data.labels.get(run.label)
        if comparison is not None:
            return comparison.reference
        expert = self.data.expert_labels.get(run.label)
        return None if expert is None else expert.array > 0

    def update_review_layers(self, rebuild: bool = False) -> None:
        if self.mode != "review":
            return
        s, run, scene = self.state, self.run, self.scene
        from sonovision.viz.layers import (
            EXPERT_COLOUR,
            FALSE_NEGATIVE_COLOUR,
            FALSE_POSITIVE_COLOUR,
            SUPPORT_COLOUR,
            label_colour,
            mask_volume,
        )

        comparison = self.data.labels.get(run.label)
        grid = run.volume.grid
        if rebuild:
            if run.segmentation is not None:
                scene.set_surface(
                    "predicted", mask_volume(run.segmentation.array > 0, grid, "predicted"), 1, label_colour(1)
                )
            else:
                scene.remove("predicted")
            expert = self._expert_mask(run)
            if expert is not None:
                scene.set_surface("expert", mask_volume(expert, grid, "expert"), 1, EXPERT_COLOUR)
            else:
                scene.remove("expert")
            if comparison is not None:
                scene.set_surface(
                    "false-positive", mask_volume(comparison.false_positive, grid, "FP"), 1, FALSE_POSITIVE_COLOUR
                )
                scene.set_surface(
                    "false-negative", mask_volume(comparison.false_negative, grid, "FN"), 1, FALSE_NEGATIVE_COLOUR
                )
                stored = run.metric("whole_organ_dice")
                stored_text = _format(None if stored is None or not stored.defined else stored.value, 3)
                s.overlay_note = (
                    f"Overlay on the reconstruction grid: Dice {_format(comparison.dice, 3)} "
                    f"(stored, on the reference lattice: {stored_text}); "
                    f"{comparison.outside_grid_reference_voxels} expert voxels lie outside this grid."
                )
            else:
                for name in ("false-positive", "false-negative"):
                    scene.remove(name)
                if expert is not None:
                    s.overlay_note = "Expert labels shown; this run has no segmentation to compare with them."
                elif self.session.with_references:
                    s.overlay_note = "No expert labels for this run."
                else:
                    s.overlay_note = "References off."
            if run.coverage is not None:
                scene.set_surface("support", mask_volume(run.coverage, grid, "observed"), 1, SUPPORT_COLOUR)
            else:
                scene.remove("support")
        for name, shown, opacity in (
            ("predicted", s.show_pred, s.op_pred),
            ("expert", s.show_expert, s.op_expert),
            ("false-positive", s.show_fp, s.op_errors),
            ("false-negative", s.show_fn, s.op_errors),
            ("support", s.show_support, 0.15),
        ):
            scene.set_visible(name, bool(shown))
            scene.set_opacity(name, float(opacity))

    def update_frame(self) -> None:
        s, run = self.state, self.run
        if self.mode != "review" or run.withheld is None or run.scored is None or not run.withheld.n_frames:
            s.frame_measured = s.frame_scored = s.frame_error = ""
            s.frame_caption = "This run withheld no frames."
            self.scene.set_frame(None)
            return
        withheld, index = run.withheld, int(np.clip(int(s.frame_index), 0, run.withheld.n_frames - 1))
        pose, measured, scored = withheld.poses[index], withheld.images[index], run.scored[index]
        outlines: list[tuple[np.ndarray, tuple[int, int, int]]] = []
        if withheld.masks is not None:
            outlines.append((withheld.masks[index] > 0, EXPERT_RGB))
        if run.segmentation is not None:
            outlines.append(
                (predicted_outline(run.segmentation, pose, withheld.frame_shape_hw, withheld.spacing_rc), PREDICTED_RGB)
            )
        spacing = withheld.spacing_rc
        s.frame_measured = panel_image(measured, vmin=0.0, vmax=1.0, outlines=outlines, spacing_rc=spacing)
        s.frame_scored = panel_image(scored, vmin=0.0, vmax=1.0, outlines=outlines, spacing_rc=spacing)
        s.frame_error = panel_image(
            np.abs(scored.astype(np.float64) - measured), vmin=0.0, vmax=ERROR_RANGE, cmap="error", spacing_rc=spacing
        )
        scores = run.frame_scores(index)
        source = SCORED_SOURCE_TEXT[run.scored_source or "unscored_volume_reslice"]
        s.frame_caption = (
            f"Withheld frame {run.withheld_frame_ids[index]} ({index + 1} of {withheld.n_frames}): "
            f"PSNR {_format(scores['psnr'], 2)} dB, SSIM {_format(scores['ssim'], 3)}, "
            f"organ Dice {_format(scores['organ_dice'], 3)} (stored). Middle panel: {source}."
        )
        self.scene.set_frame(measured, pose, spacing, visible=bool(s.show_frame))

    def update_strip(self) -> None:
        if self.mode != "review":
            return
        s, run = self.state, self.run
        axis = int(s.strip_axis)
        grid = run.volume.grid
        index = int(np.clip(int((s.slice_i, s.slice_j, s.slice_k)[axis]), 0, grid.shape_xyz[axis] - 1))
        spacing = slice_spacing(grid, axis)
        recon = grid_slice(run.volume.array, axis, index)
        outlines: list[tuple[np.ndarray, tuple[int, int, int]]] = []
        expert = self._expert_mask(run)
        if expert is not None:
            outlines.append((grid_slice(expert, axis, index), EXPERT_RGB))
        if run.segmentation is not None:
            outlines.append((grid_slice(run.segmentation.array > 0, axis, index), PREDICTED_RGB))
        s.strip_recon = panel_image(recon, vmin=0.0, vmax=1.0, outlines=outlines, spacing_rc=spacing)
        intensity = self.data.intensity.get(run.label)
        if intensity is not None:
            reference = np.where(intensity.support, intensity.reference.array, np.nan)
            s.strip_ref = panel_image(
                grid_slice(reference, axis, index), vmin=0.0, vmax=1.0, outlines=outlines, spacing_rc=spacing
            )
            s.strip_diff = panel_image(
                grid_slice(intensity.difference(run.volume), axis, index),
                vmin=-DIFFERENCE_RANGE,
                vmax=DIFFERENCE_RANGE,
                cmap="diverging",
                spacing_rc=spacing,
            )
        else:
            s.strip_ref = s.strip_diff = ""
        rows, cols = {0: ("k", "j"), 1: ("k", "i"), 2: ("j", "i")}[axis]
        s.strip_caption = (
            f"Grid slice {'ijk'[axis]} = {index} (rows {rows}, columns {cols}). Green: expert, red: predicted. "
            f"Difference = reconstruction minus reference, blue below, red above, ±{DIFFERENCE_RANGE}."
        )

    def update_metrics(self) -> None:
        s = self.state
        s.metric_headers = ["metric", *[run.label for run in self.data.runs]]
        rows = []
        for name, caption, digits in METRIC_ROWS:
            cells = []
            for run in self.data.runs:
                metric = run.metric(name)
                if metric is None:
                    cells.append("—")
                elif not metric.defined or metric.value is None:
                    cells.append(f"undefined: {metric.reason}" if metric.reason else "undefined")
                else:
                    cells.append(_format(float(metric.value), digits))
            rows.append({"name": caption, "cells": cells})
        s.metric_rows = rows

    def update_cohort(self) -> None:
        s = self.state
        metric = s.cohort_metric
        rows = []
        columns: dict[str, list[float]] = {record.label: [] for record in self.session.records}
        for subject in self.session.subjects:
            cells = []
            for record in self.session.records:
                value = record.reports[subject].get(metric)
                if value is None or not value.defined or value.value is None:
                    cells.append("n/a")
                else:
                    columns[record.label].append(float(value.value))
                    cells.append(_format(float(value.value), 3))
            rows.append({"subject": subject, "cells": cells, "current": subject == self.data.subject})
        mean = [
            f"{np.mean(values):.3f} ± {np.std(values, ddof=1):.3f}"
            if len(values) >= 2
            else (f"{np.mean(values):.3f}" if values else "n/a")
            for values in columns.values()
        ]
        rows.append({"subject": "mean ± sd", "cells": mean, "current": False})
        s.cohort_rows = rows

    def pick_frame(self, which: str) -> None:
        picks = self.state.frame_picks or {}
        if which in picks:
            self.state.frame_index = int(picks[which])

    # ------------------------------------------------------------------ learn layers and probe
    def _learn_labels(self) -> tuple[Volume | None, str]:
        run = self.run
        if self.label_source == "reference":
            return self.data.expert_labels.get(run.label), "Expert reference labels"
        return run.segmentation, "Predicted labels"

    def update_labels(self, rebuild: bool = False) -> None:
        from sonovision.viz.viewer import label_colors

        labels, title = self._learn_labels()
        self.state.label_title = title
        if rebuild:
            for label_id in self._label_ids:
                self.scene.remove(f"label-{label_id}")
            items = []
            self._label_ids = []
            if labels is not None:
                names = labels.labels or {}
                colours = label_colors(int(v) for v in np.unique(labels.array))
                for label_id in sorted(int(v) for v in np.unique(labels.array) if v > 0):
                    colour = colours[label_id]
                    if self.scene.set_surface(f"label-{label_id}", labels, label_id, colour, opacity=0.6):
                        self._label_ids.append(label_id)
                        name = str(names.get(label_id, f"label {label_id}")).replace("_", " ")
                        items.append({"id": label_id, "name": name, "colour": colour, "visible": True, "opacity": 0.6})
            self.state.label_items = items

    def toggle_label(self, label_id: int, visible: bool) -> None:
        self.scene.set_visible(f"label-{int(label_id)}", bool(visible))
        self.state.label_items = [
            {**item, "visible": bool(visible)} if item["id"] == int(label_id) else item
            for item in self.state.label_items
        ]
        self.ctrl.view_update()

    def set_label_opacity(self, label_id: int, opacity: float) -> None:
        self.scene.set_opacity(f"label-{int(label_id)}", float(opacity))
        self.state.label_items = [
            {**item, "opacity": float(opacity)} if item["id"] == int(label_id) else item
            for item in self.state.label_items
        ]
        self.ctrl.view_update()

    def update_probe(self) -> None:
        if self.mode != "learn":
            return
        s, run = self.state, self.run
        fitting = run.fitting
        if fitting is None or not fitting.n_frames:
            s.probe_frame = s.probe_recon = ""
            s.probe_caption = "This run kept no input frames."
            self.scene.set_frame(None)
            return
        index = int(np.clip(int(s.probe_index), 0, fitting.n_frames - 1))
        pose, image, spacing = fitting.poses[index], fitting.images[index], fitting.spacing_rc
        recon = resample_plane(run.volume, pose, fitting.frame_shape_hw, spacing, mode="linear", fill_value=0.0)
        labels, _ = self._learn_labels()
        outlines = []
        if labels is not None:
            colour = EXPERT_RGB if self.label_source == "reference" else PREDICTED_RGB
            outlines.append((predicted_outline(labels, pose, fitting.frame_shape_hw, spacing), colour))
        s.probe_frame = panel_image(image, vmin=0.0, vmax=1.0, outlines=outlines, spacing_rc=spacing)
        s.probe_recon = panel_image(recon, vmin=0.0, vmax=1.0, outlines=outlines, spacing_rc=spacing)
        frame_id = fitting.frame_ids[index] if fitting.frame_ids else str(index)
        s.probe_caption = (
            f"Input frame {frame_id} ({index + 1} of {fitting.n_frames}), shown in yellow in 3D. Left: the 2D "
            "ultrasound image; right: the same plane cut from the 3D reconstruction. Outline: labels on that plane."
        )
        self.scene.set_frame(image, pose, spacing)

    # ------------------------------------------------------------------ actions
    def _on_screenshot(self) -> None:
        """Page trigger: returns nothing, since a trigger's result goes back over the websocket."""
        self.save_screenshot()

    def save_screenshot(self) -> Path:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%f")[:-3] + "Z"
        stem = f"{stamp}_{self.mode}_{self.state.method}"
        path = self.snapshot_dir / self.data.subject / f"{stem}.png"
        counter = 1
        while path.exists():
            path, counter = path.with_name(f"{stem}_{counter}.png"), counter + 1
        self.scene.screenshot(path)
        self.state.snapshot = f"Saved {path}"
        return path

    def reset_camera(self) -> None:
        self.scene.reset_camera()
        self.ctrl.view_update()

    # ------------------------------------------------------------------ page
    def _build_ui(self) -> None:
        from trame.ui.vuetify3 import SinglePageWithDrawerLayout
        from trame.widgets import html
        from trame.widgets import vuetify3 as v3
        from trame_pyvista import PyVistaRemoteView

        review = self.mode == "review"
        img = (
            "flex: 1 1 0; min-width: 0; width: 100%; height: auto; image-rendering: pixelated; border: 1px solid #555;"
        )
        with SinglePageWithDrawerLayout(self.server, full_height=True) as layout:
            layout.title.set_text(f"SonoVision · {'Review' if review else 'Learn'}")
            with layout.toolbar:
                v3.VChip("Educational only", color="warning", size="small", classes="ml-2")
                v3.VSpacer()
                v3.VSelect(
                    v_model=("subject",),
                    items=("subjects",),
                    label="Subject",
                    density="compact",
                    hide_details=True,
                    disabled=("busy",),
                    style="max-width: 150px",
                    classes="mx-2",
                )
                if review:
                    with v3.VBtnToggle(v_model=("method",), mandatory=True, density="compact", classes="mx-2"):
                        v3.VBtn("{{ m }}", v_for="m in methods", key="m", value=("m",), size="small")
                v3.VBtn("Reset view", click=self.ctrl.reset_camera, variant="text", size="small")
                v3.VBtn("Screenshot", click=self.ctrl.save_screenshot, variant="text", size="small")
                v3.VProgressLinear(indeterminate=True, absolute=True, location="bottom", active=("busy",))
            with layout.drawer as drawer:
                drawer.width = 320
                with v3.VContainer(classes="pa-3"):
                    html.Div("Volume", classes="text-subtitle-2")
                    with v3.VRadioGroup(v_model=("volume_source",), inline=True, density="compact", hide_details=True):
                        v3.VRadio(
                            v_for="v in volume_sources",
                            key="v",
                            label=("v",),
                            value=("v",),
                            disabled=("v === 'reference' && !has_reference",),
                        )
                    v3.VSelect(
                        v_model=("opacity_preset",),
                        items=("opacity_presets",),
                        label="Opacity preset",
                        density="compact",
                        hide_details=True,
                    )
                    v3.VSlider(
                        v_model=("opacity_scale",),
                        min=0,
                        max=3,
                        step=0.05,
                        label="Opacity",
                        density="compact",
                        hide_details=True,
                    )
                    v3.VRangeSlider(
                        v_model=("window",),
                        min=0,
                        max=1,
                        step=0.01,
                        label="Window",
                        density="compact",
                        hide_details=True,
                    )
                    v3.VDivider(classes="my-2")
                    v3.VSwitch(
                        v_model=("show_slices",), label="Orthogonal slices", density="compact", hide_details=True
                    )
                    for axis, key in enumerate(("slice_i", "slice_j", "slice_k")):
                        v3.VSlider(
                            v_model=(key,),
                            min=0,
                            max=(f"slice_max[{axis}]",),
                            step=1,
                            label="ijk"[axis],
                            density="compact",
                            hide_details=True,
                        )
                    v3.VSlider(
                        v_model=("slice_opacity",),
                        min=0,
                        max=1,
                        step=0.05,
                        label="Slice opacity",
                        density="compact",
                        hide_details=True,
                    )
                    v3.VDivider(classes="my-2")
                    v3.VSwitch(
                        v_model=("clip_on",), label="Clip (cut the organ open)", density="compact", hide_details=True
                    )
                    with v3.VBtnToggle(v_model=("clip_axis",), mandatory=True, density="compact"):
                        for axis in range(3):
                            v3.VBtn("ijk"[axis], value=axis, size="small")
                    v3.VSlider(
                        v_model=("clip_pos",),
                        min=0,
                        max=1,
                        step=0.01,
                        label="Cut",
                        density="compact",
                        hide_details=True,
                    )
                    v3.VDivider(classes="my-2")
                    if review:
                        html.Div("Segmentation", classes="text-subtitle-2")
                        for key, opacity, text, colour in (
                            ("show_pred", "op_pred", "Predicted", "red"),
                            ("show_expert", "op_expert", "Expert (reference)", "green"),
                        ):
                            v3.VSwitch(v_model=(key,), label=text, color=colour, density="compact", hide_details=True)
                            v3.VSlider(
                                v_model=(opacity,), min=0, max=1, step=0.05, density="compact", hide_details=True
                            )
                        v3.VSwitch(
                            v_model=("show_fp",),
                            label="False positive (magenta)",
                            color="purple",
                            density="compact",
                            hide_details=True,
                        )
                        v3.VSwitch(
                            v_model=("show_fn",),
                            label="False negative (blue)",
                            color="blue",
                            density="compact",
                            hide_details=True,
                        )
                        v3.VSlider(
                            v_model=("op_errors",),
                            min=0,
                            max=1,
                            step=0.05,
                            label="Error opacity",
                            density="compact",
                            hide_details=True,
                        )
                        v3.VSwitch(
                            v_model=("show_support",),
                            label="Observed support",
                            disabled=("!has_support",),
                            density="compact",
                            hide_details=True,
                        )
                        v3.VSwitch(
                            v_model=("show_frame",), label="Withheld frame in 3D", density="compact", hide_details=True
                        )
                    else:
                        html.Div("{{ label_title }}", classes="text-subtitle-2")
                        with html.Div(v_for="item in label_items", key="item.id"):
                            v3.VSwitch(
                                model_value=("item.visible",),
                                label=("item.name",),
                                color=("item.colour",),
                                density="compact",
                                hide_details=True,
                                update_modelValue=(self.ctrl.toggle_label, "[item.id, $event]"),
                            )
                            v3.VSlider(
                                model_value=("item.opacity",),
                                min=0,
                                max=1,
                                step=0.05,
                                density="compact",
                                hide_details=True,
                                update_modelValue=(self.ctrl.label_opacity, "[item.id, $event]"),
                            )
            with layout.content, html.Div(classes="d-flex", style="height: calc(100vh - 64px);"):
                with html.Div(style="flex: 1 1 58%; min-width: 0; position: relative;"):
                    view = PyVistaRemoteView(self.plotter, interactive_ratio=1, still_ratio=1)
                    self.ctrl.view_update = view.update
                with html.Div(style="flex: 1 1 42%; overflow-y: auto;", classes="pa-2"):
                    v3.VAlert("{{ disclaimer }}", type="warning", variant="tonal", density="compact", classes="mb-2")
                    html.Div("Data: {{ c }}", v_for="c in citations", key="c", classes="text-caption mb-1")
                    html.Div("{{ notice }}", classes="text-caption mb-1")
                    v3.VAlert(
                        "{{ n }}",
                        v_for="n in notes",
                        key="n",
                        type="info",
                        variant="tonal",
                        density="compact",
                        classes="mb-1",
                    )
                    html.Div("{{ status }}", v_show="status", classes="text-caption text-warning")
                    html.Div("{{ snapshot }}", v_show="snapshot", classes="text-caption")
                    if review:
                        self._review_panes(html, v3, img)
                    else:
                        self._learn_panes(html, v3, img)

    def _review_panes(self, html: Any, v3: Any, img: str) -> None:
        with v3.VCard(classes="mb-2", variant="outlined"):
            v3.VCardTitle("Withheld frames: measured | reconstructed | |error|", classes="text-subtitle-2")
            with v3.VCardText():
                with html.Div(classes="d-flex ga-1"):
                    for key in ("frame_measured", "frame_scored", "frame_error"):
                        html.Img(src=(key,), style=img)
                v3.VSlider(
                    v_model=("frame_index",),
                    min=0,
                    max=("frame_count - 1",),
                    step=1,
                    density="compact",
                    hide_details=True,
                )
                with html.Div(classes="d-flex ga-1"):
                    for which in ("worst", "median", "best"):
                        v3.VBtn(which, size="x-small", variant="tonal", click=(self.ctrl.pick_frame, f"['{which}']"))
                html.Div("{{ frame_caption }}", classes="text-caption")
        with v3.VCard(classes="mb-2", variant="outlined"):
            v3.VCardTitle("Slice: reference | reconstruction | difference", classes="text-subtitle-2")
            with v3.VCardText():
                with v3.VBtnToggle(v_model=("strip_axis",), mandatory=True, density="compact"):
                    for axis in range(3):
                        v3.VBtn("ijk"[axis], value=axis, size="x-small")
                with html.Div(classes="d-flex ga-1 mt-1"):
                    for key in ("strip_ref", "strip_recon", "strip_diff"):
                        html.Img(src=(key,), v_show=key, style=img)
                html.Div("{{ strip_caption }}", classes="text-caption")
                html.Div("{{ overlay_note }}", classes="text-caption")
        with v3.VCard(classes="mb-2", variant="outlined"):
            v3.VCardTitle("Scores for this subject (stored)", classes="text-subtitle-2")
            with v3.VTable(density="compact"):
                with html.Thead(), html.Tr():
                    html.Th("{{ h }}", v_for="h in metric_headers", key="h")
                with html.Tbody(), html.Tr(v_for="row in metric_rows", key="row.name"):
                    html.Td("{{ row.name }}")
                    html.Td("{{ c }}", v_for="(c, i) in row.cells", key="i")
        with v3.VCard(classes="mb-2", variant="outlined"):
            v3.VCardTitle("Cohort (click a subject)", classes="text-subtitle-2")
            with v3.VCardText():
                v3.VSelect(v_model=("cohort_metric",), items=("cohort_metrics",), density="compact", hide_details=True)
            with v3.VTable(density="compact"):
                with html.Thead(), html.Tr():
                    html.Th("subject")
                    html.Th("{{ m }}", v_for="m in methods", key="m")
                with (
                    html.Tbody(),
                    html.Tr(
                        v_for="row in cohort_rows", key="row.subject", style=("row.current ? 'font-weight: bold' : ''",)
                    ),
                ):
                    with html.Td():
                        v3.VBtn(
                            "{{ row.subject }}",
                            v_if="row.subject !== 'mean ± sd'",
                            size="x-small",
                            variant="text",
                            disabled=("busy",),
                            click=(self.ctrl.set_subject, "[row.subject]"),
                        )
                        html.Span("{{ row.subject }}", v_else=True)
                    html.Td("{{ c }}", v_for="(c, i) in row.cells", key="i")

    def _learn_panes(self, html: Any, v3: Any, img: str) -> None:
        with v3.VCard(classes="mb-2", variant="outlined"):
            v3.VCardTitle("From 2D frames to 3D", classes="text-subtitle-2")
            with v3.VCardText():
                with html.Div(classes="d-flex ga-1"):
                    html.Img(src=("probe_frame",), style=img)
                    html.Img(src=("probe_recon",), style=img)
                v3.VSlider(
                    v_model=("probe_index",),
                    min=0,
                    max=("probe_count - 1",),
                    step=1,
                    label="Frame",
                    density="compact",
                    hide_details=True,
                )
                html.Div("{{ probe_caption }}", classes="text-caption")
        with v3.VCard(classes="mb-2", variant="outlined"):
            v3.VCardTitle("How to look", classes="text-subtitle-2")
            v3.VCardText(
                "Drag to rotate, scroll to zoom. Lower the opacity or switch the clip on to see inside. Each coloured "
                "surface is one labelled structure; toggle them on the left. The yellow frame is the probe image "
                "selected above, placed where it was acquired."
            )


def url_host(host: str) -> str:
    """Host part of a URL: IPv6 addresses go in brackets."""
    return f"[{host}]" if ":" in host else host


def launch(
    specs: Sequence[tuple[str | Path, str | None]],
    mode: Mode,
    *,
    subject: str | None = None,
    with_references: bool = True,
    data_root: str | Path | None = None,
    label_source: LabelSource = "prediction",
    host: str = "127.0.0.1",
    port: int = 0,
    snapshot_dir: str | Path | None = None,
    announce: Callable[[str], None] | None = None,
) -> None:
    """Serve the viewer on ``host`` until interrupted; announce the one URL that can connect."""
    import sys

    from trame.app import get_server

    if announce is None:

        def announce(message: str) -> None:  # flushed: the URL must appear even when stdout is a file
            print(message, flush=True)

    session = ViewerSession(specs, mode, subject, with_references=with_references, data_root=data_root)
    server = get_server(f"sonovision-{mode}", client_type="vue3")
    key = secrets.token_urlsafe(32)
    # The key goes to wslink as a parser default, never on a command line (other users can read /proc).
    server.cli.set_defaults(authKey=key)
    sys.argv = sys.argv[:1]  # trame parses the command line; ours is already consumed
    ViewerApp(session, server, label_source=label_source, snapshot_dir=snapshot_dir)

    @server.controller.add("on_server_ready")
    def _ready(**_: Any) -> None:
        announce(
            "SonoVision viewer ready (educational use only).\n"
            f"Open in VS Code (Command Palette > 'Simple Browser: Show') or a local browser:\n"
            f"  http://{url_host(host)}:{server.port}/?secret={key}\n"
            "The page drops the key from its address after loading: to reload, paste this URL again. Ctrl+C stops."
        )

    server.start(host=host, port=port, open_browser=False, show_connection_info=False, timeout=0)
