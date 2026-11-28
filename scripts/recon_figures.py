#!/usr/bin/env python
"""Side-by-side reconstruction-accuracy figures from finished runs (no refitting).

Every panel is read back from a run directory: withheld frames, the saved scored predictions,
the saved volume and per-frame scores in ``metrics.json``. Older model-rendered runs require
their recorded checkpoint when scored planes were not saved; volume-rendered runs can resample
their saved volume. Model scores never describe a substituted volume render.

Modes::

  planes   withheld frames (one per sweep family, the frame with most organ pixels) x methods
  volume   orthogonal reference-lattice slices of the source volume x reconstructed volumes
  lattice  paper-protocol test plane on the fitted lattice vs 0.3 mm off it, per method

Examples::

  python scripts/recon_figures.py planes --subject 263L --out outputs/figures/263L_planes.png \
      compounding=outputs/trusted-baseline-compounding-threshold \
      ultranerf=outputs/trusted-ultranerf-test implicitvol=outputs/trusted-implicitvol-test
  python scripts/recon_figures.py lattice --subject 263L --out outputs/figures/263L_lattice.png \
      compounding=outputs/paper-protocol-compounding,outputs/paper-protocol-offlattice-compounding \
      implicitvol=outputs/paper-protocol-implicitvol,outputs/paper-protocol-offlattice-implicitvol

Figures contain TRUSTED-derived images: keep them with the run outputs, not in Git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf

from sonovision.data.io import load_sweep, load_volume
from sonovision.data.types import Sweep, Volume
from sonovision.geometry.resample import resample_reference
from sonovision.geometry.transforms import resample_plane
from sonovision.viz.diagnostics import DISCLAIMER, save_figure

Renderer = Callable[[np.ndarray, tuple[int, int], tuple[float, float]], np.ndarray]
ERROR_MAX = 0.25
LABELS = {
    "compounding": "compounding",
    "ultranerf": "Ultra-NeRF",
    "implicitvol": "ImplicitVol",
    "ultragauss": "UltraGauss",
}


@dataclass
class Run:
    name: str
    directory: Path
    subject: str
    withheld: Sweep
    volume: Volume
    scores: dict[str, float]
    render: Renderer
    render_mode: str

    def frame_scores(self, index: int) -> tuple[float | None, float | None]:
        frame_id = self.withheld.frame_ids[index] if self.withheld.frame_ids else str(index)
        prefix = f"withheld/{index:04d}_{frame_id}/"
        return self.scores.get(prefix + "psnr"), self.scores.get(prefix + "ssim")


def _label(name: str) -> str:
    return LABELS.get(name, name)


def _score_text(psnr: float | None, ssim: float | None) -> str:
    parts = []
    if psnr is not None:
        parts.append(f"{psnr:.1f} dB")
    if ssim is not None:
        parts.append(f"SSIM {ssim:.3f}")
    return " / ".join(parts)


def _checkpoint_for(run_dir: Path, subject: str, cfg, recorded_path=None, expected_hash=None) -> Path | None:
    """Checkpoint the run used for ``subject``: its own training directory or the one it inferred from."""
    local = run_dir / "reconstruction_training" / subject / "last.ckpt"
    candidates = [Path(recorded_path)] if recorded_path else []
    configured = cfg.recon.get("checkpoint_path") if "recon" in cfg else None
    if configured:
        candidates.append(Path(configured))
        # Per-subject runs overwrite config.yaml with the last subject; swap the subject component.
        candidates.append(Path(configured).parent.parent / subject / Path(configured).name)
    candidates.append(local)
    for candidate in dict.fromkeys(candidates):
        if not candidate.is_file():
            continue
        if expected_hash is not None:
            with candidate.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
                    continue
        return candidate
    return None


def load_run(spec: str, subject: str, scratch: Path) -> Run:
    name, _, directory = spec.partition("=")
    run_dir = Path(directory)
    case_dir = run_dir / subject
    if not case_dir.is_dir():
        raise FileNotFoundError(f"{run_dir} has no case directory for {subject}")
    withheld = load_sweep(case_dir / "withheld.npz")
    volume = load_volume(case_dir / "reconstruction.nii.gz")
    report = json.loads((case_dir / "metrics.json").read_text())
    scores = {m["name"]: float(m["value"]) for m in report["metrics"] if m.get("defined") and m["value"] is not None}
    metadata = report.get("metadata", {})
    if metadata.get("withheld_frame_ids", withheld.frame_ids) != withheld.frame_ids:
        raise ValueError(f"{name}: withheld frame IDs disagree with the scored report")
    reconstruction = metadata.get("reconstruction", {})
    render_mode = reconstruction.get("render_mode")
    if render_mode not in {"model", "volume"}:
        raise ValueError(f"{name}: report has no recognized reconstruction render_mode")
    saved = case_dir / "withheld_rendered.npz"
    if saved.is_file():
        with np.load(saved, allow_pickle=False) as record:
            predictions = record["images"]
        if predictions.shape != withheld.images.shape or not np.isfinite(predictions).all():
            raise ValueError(f"{name}: saved scored planes have invalid shape or nonfinite values")

        def render(pose: np.ndarray, shape_hw: tuple[int, int], spacing_rc: tuple[float, float]) -> np.ndarray:
            if tuple(shape_hw) == withheld.frame_shape_hw and tuple(spacing_rc) == withheld.spacing_rc:
                for index, known_pose in enumerate(withheld.poses):
                    if np.array_equal(pose, known_pose):
                        return predictions[index].copy()
            raise ValueError(f"{name}: requested plane is not among the saved scored withheld planes")

    elif render_mode == "volume":

        def render(pose: np.ndarray, shape_hw: tuple[int, int], spacing_rc: tuple[float, float]) -> np.ndarray:
            return resample_plane(volume, pose, shape_hw, spacing_rc, mode="linear", fill_value=0.0)

    else:
        cfg = OmegaConf.load(run_dir / "config.yaml")
        extras = reconstruction.get("extras", {})
        checkpoint = _checkpoint_for(
            run_dir, subject, cfg, extras.get("checkpoint_path"), extras.get("checkpoint_sha256")
        )
        if checkpoint is None:
            raise ValueError(f"{name}: model-rendered scores require saved scored planes or the recorded checkpoint")
        fitting = load_sweep(case_dir / "fitting.npz")
        recon_cfg = OmegaConf.to_container(cfg.recon, resolve=True)
        assert isinstance(recon_cfg, dict)
        recon_cfg.update(
            checkpoint_path=str(checkpoint), resume_from=None, output_dir=str(scratch / name), device="auto"
        )
        reconstructor = instantiate(recon_cfg)
        result = reconstructor.fit(fitting, volume.grid)
        if result.plane_renderer is None:
            raise RuntimeError(f"{name}: checkpoint inference returned no model renderer")
        render_mode, render = "model", result.render_plane
    return Run(name, run_dir, subject, withheld, volume, scores, render, render_mode)


def representative_frames(withheld: Sweep) -> list[int]:
    """One withheld frame per sweep family: the one with the most organ pixels (content-based, not score-based)."""
    sweep_ids = withheld.sweep_ids or ["sweep"] * len(withheld.images)
    chosen: dict[str, int] = {}
    for index, sweep_id in enumerate(sweep_ids):
        if withheld.masks is not None:
            area = int((withheld.masks[index] > 0).sum())
        else:
            area = -abs(index - len(sweep_ids) // 2)
        best = chosen.get(sweep_id)
        if best is None or area > _area(withheld, best):
            chosen[sweep_id] = index
    return [chosen[s] for s in dict.fromkeys(sweep_ids)]


def _area(withheld: Sweep, index: int) -> int:
    if withheld.masks is None:
        return -abs(index - len(withheld.images) // 2)
    return int((withheld.masks[index] > 0).sum())


def _figure(rows: int, columns: int, cell: float = 2.6):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(columns * cell + 0.8, rows * cell * 1.02 + 1.0), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(rows, columns, squeeze=False)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    return figure, axes


def _show_gray(ax, image: np.ndarray, title: str) -> None:
    ax.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(title, fontsize=8)


def _show_error(ax, error: np.ndarray, title: str):
    heatmap = ax.imshow(error, cmap="magma", vmin=0, vmax=ERROR_MAX, interpolation="nearest")
    ax.set_title(title, fontsize=8)
    return heatmap


def _contour(ax, mask: np.ndarray | None) -> None:
    if mask is not None and (mask > 0).any():
        ax.contour(mask > 0, levels=[0.5], colors=["#42a5ff"], linewidths=0.8)


def planes_figure(runs: Sequence[Run], frames: Sequence[int], out: Path) -> None:
    reference = runs[0].withheld
    for run in runs[1:]:
        if not (
            run.withheld.frame_ids == reference.frame_ids
            and run.withheld.spacing_rc == reference.spacing_rc
            and np.array_equal(run.withheld.poses, reference.poses)
            and np.array_equal(run.withheld.images, reference.images)
        ):
            raise ValueError(f"{run.name}: withheld frames differ from {runs[0].name}; runs must share a protocol")
    figure, axes = _figure(2 * len(frames), 1 + len(runs))
    heatmap = None
    for row, index in enumerate(frames):
        source = reference.images[index]
        mask = None if reference.masks is None else reference.masks[index]
        frame_id = reference.frame_ids[index] if reference.frame_ids else str(index)
        _show_gray(axes[2 * row, 0], source, f"withheld {frame_id}")
        _show_gray(axes[2 * row + 1, 0], source, "source + organ label")
        _contour(axes[2 * row + 1, 0], mask)
        for column, run in enumerate(runs, start=1):
            rendered = run.render(reference.poses[index], reference.frame_shape_hw, reference.spacing_rc)
            psnr, ssim = run.frame_scores(index)
            _show_gray(axes[2 * row, column], rendered, f"{_label(run.name)}\n{_score_text(psnr, ssim)}")
            heatmap = _show_error(axes[2 * row + 1, column], np.abs(rendered - source), "|error|")
    if heatmap is not None:
        figure.colorbar(
            heatmap, ax=axes[:, -1].tolist(), shrink=0.5, label=f"|rendered - withheld| (clips at {ERROR_MAX})"
        )
    summary = "   ".join(
        f"{_label(r.name)}: {_score_text(r.scores.get('withheld_psnr'), r.scores.get('withheld_ssim'))}" for r in runs
    )
    figure.suptitle(
        f"{runs[0].subject}: withheld planes never seen by any method (render: "
        f"{', '.join(f'{_label(r.name)}={r.render_mode}' for r in runs)})\n{summary}\n{DISCLAIMER}",
        fontsize=9,
    )
    save_figure(figure, out)


def volume_figure(runs: Sequence[Run], out: Path, data_cfg) -> None:
    dataset = instantiate(data_cfg)
    case = dataset.load(runs[0].subject)
    source = case.reference_intensity_volume
    labels = case.reference_label_volume
    if source is None:
        raise ValueError("volume mode needs a dataset whose cases carry a reference intensity volume")
    foreground = np.argwhere(labels.array > 0) if labels is not None else np.empty((0, 3), int)
    centre = (
        ((foreground.min(0) + foreground.max(0)) // 2).tolist()
        if foreground.size
        else [s // 2 for s in source.array.shape]
    )
    resampled = []
    covered = np.zeros(source.array.shape, dtype=bool)
    for run in runs:
        array, support = resample_reference(run.volume, source.grid)
        shown = np.array(array.array, dtype=np.float32)
        shown[~support] = np.nan
        resampled.append(shown)
        covered |= support
    # Crop every column to the union of reconstruction supports (plus a margin) so the panels show
    # the reconstructed region rather than the whole scanner field of view.
    margin = 8
    where = np.argwhere(covered)
    lower = np.maximum(where.min(0) - margin, 0)
    upper = np.minimum(where.max(0) + margin + 1, np.asarray(source.array.shape))
    crop = tuple(slice(int(lo), int(hi)) for lo, hi in zip(lower, upper, strict=True))
    centre = [int(np.clip(c, lo, hi - 1)) for c, lo, hi in zip(centre, lower, upper, strict=True)]
    figure, axes = _figure(3, 1 + len(runs))
    for axis, index in enumerate(centre):
        src = np.take(source.array[crop], index - int(lower[axis]), axis=axis)
        _show_gray(axes[axis, 0], src, f"source volume, {'zyx'[axis]}={index}")
        if labels is not None:
            _contour(axes[axis, 0], np.take(labels.array[crop], index - int(lower[axis]), axis=axis))
        for column, (run, shown) in enumerate(zip(runs, resampled, strict=True), start=1):
            image = np.take(shown[crop], index - int(lower[axis]), axis=axis)
            ax = axes[axis, column]
            ax.set_facecolor("#555555")
            ax.imshow(np.ma.masked_invalid(image), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ssim, psnr = run.scores.get("reference/ssim"), run.scores.get("reference/psnr")
            ax.set_title(f"{_label(run.name)}\n3D {_score_text(psnr, ssim)}", fontsize=8)
    figure.suptitle(
        f"{runs[0].subject}: reconstructed volumes resampled onto the source lattice, cropped to the "
        f"reconstruction grid (grey = outside support; blue = reference kidney label)\n{DISCLAIMER}",
        fontsize=9,
    )
    save_figure(figure, out)


def lattice_figure(pairs: Sequence[tuple[Run, Run]], out: Path, frame: int | None) -> None:
    on_ref = pairs[0][0].withheld
    index = frame if frame is not None else representative_frames(on_ref)[0]
    frame_id = on_ref.frame_ids[index] if on_ref.frame_ids else str(index)
    figure, axes = _figure(len(pairs), 6)
    heatmap = None
    for row, (on, off) in enumerate(pairs):
        for half, (run, tag) in enumerate(((on, "on-lattice"), (off, "0.3 mm off-lattice"))):
            source = run.withheld.images[index]
            rendered = run.render(run.withheld.poses[index], run.withheld.frame_shape_hw, run.withheld.spacing_rc)
            psnr, ssim = run.frame_scores(index)
            base = 3 * half
            _show_gray(axes[row, base], source, f"{tag} test plane {frame_id}")
            _show_gray(axes[row, base + 1], rendered, f"{_label(run.name)}\n{_score_text(psnr, ssim)}")
            heatmap = _show_error(axes[row, base + 2], np.abs(rendered - source), "|error|")
    if heatmap is not None:
        figure.colorbar(heatmap, ax=axes[:, -1].tolist(), shrink=0.6, label=f"|rendered - test| (clips at {ERROR_MAX})")
    figure.suptitle(
        f"{pairs[0][0].subject}: paper-protocol orthogonal test plane {frame_id} sampled on the fitted 0.6 mm "
        f"lattice (left) and shifted half a slice (right)\n{DISCLAIMER}",
        fontsize=9,
    )
    save_figure(figure, out)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("planes", "volume", "lattice"))
    parser.add_argument("runs", nargs="+", help="name=run_dir (lattice: name=on_lattice_dir,off_lattice_dir)")
    parser.add_argument("--subject", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--frames", type=int, nargs="*", help="withheld frame indices (planes); default one per sweep")
    parser.add_argument("--frame", type=int, help="withheld frame index (lattice); default most organ pixels")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="recon_figures_") as tmp:
        scratch = Path(tmp)
        if args.mode == "lattice":
            pairs = []
            for spec in args.runs:
                name, _, dirs = spec.partition("=")
                on_dir, _, off_dir = dirs.partition(",")
                if not off_dir:
                    raise SystemExit(f"{spec}: lattice mode needs name=on_dir,off_dir")
                pairs.append(
                    (
                        load_run(f"{name}={on_dir}", args.subject, scratch),
                        load_run(f"{name}={off_dir}", args.subject, scratch),
                    )
                )
            lattice_figure(pairs, args.out, args.frame)
            return
        runs = [load_run(spec, args.subject, scratch) for spec in args.runs]
        if args.mode == "planes":
            frames = args.frames or representative_frames(runs[0].withheld)
            planes_figure(runs, frames, args.out)
        else:
            cfg = OmegaConf.load(runs[0].directory / "config.yaml")
            volume_figure(runs, args.out, cfg.data)
    print(args.out)


if __name__ == "__main__":
    main()
