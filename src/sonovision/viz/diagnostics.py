"""Headless error reports; no model fitting or parameter selection occurs here.

Matplotlib is an optional viz dependency, imported only when reports are requested.
Image errors use normalized intensity units. Segmentation errors exclude ignore=-1.
"""

from __future__ import annotations

import html
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sonovision.data.io import write_json
from sonovision.data.types import Sweep, Volume
from sonovision.eval.types import MetricReport
from sonovision.geometry.resample import resample_volume
from sonovision.recon.base import ReconstructionResult

DISCLAIMER = "Educational only. Not anatomical validation or for diagnosis."


def _figure(rows: int, columns: int, *, width: float = 12) -> tuple[Any, Any]:
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError as exc:
        raise ImportError("Diagnostic plots require sonovision[viz]; or set diagnostics.enabled=false") from exc
    figure = Figure(figsize=(width, rows * 3.0 + 0.6), layout="constrained")
    FigureCanvasAgg(figure)
    return figure, figure.subplots(rows, columns, squeeze=False)


def save_figure(figure: Any, path: Path) -> np.ndarray:
    """Save an actual rendered PNG and return uint8 HWC pixels for TensorBoard."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=100)
    figure.canvas.draw()
    return np.asarray(figure.canvas.buffer_rgba())[..., :3].copy()


def segmentation_errors(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """0 correct, 1 false positive, 2 false negative, 3 wrong class, 4 ignored.

    FP/FN describe foreground union (>0); wrong-class errors have foreground on both
    sides but disagree in tissue ID. Missing target support never counts as an error.
    """
    if prediction.shape != target.shape:
        raise ValueError("prediction and target shapes must match")
    valid = target >= 0
    result = np.zeros(target.shape, np.uint8)
    result[valid & (prediction > 0) & (target == 0)] = 1
    result[valid & (prediction == 0) & (target > 0)] = 2
    result[valid & (prediction > 0) & (target > 0) & (prediction != target)] = 3
    result[~valid] = 4
    return result


def segmentation_panel(
    image: np.ndarray,
    target: np.ndarray,
    prediction: np.ndarray,
    *,
    title: str,
    num_classes: int,
) -> tuple[Any, dict[str, Any]]:
    """Three fixed orthogonal index slices, chosen from target geometry, never prediction.

    Display axes are voxel indices, not anatomical orientations. Full grid metadata is
    recorded separately by callers. Target-derived slice locations stay fixed across epochs.
    """
    from matplotlib.colors import BoundaryNorm, ListedColormap

    if image.ndim != 3 or image.shape != target.shape or image.shape != prediction.shape:
        raise ValueError("Expected matching 3D image, target and prediction")
    errors = segmentation_errors(prediction, target)
    foreground = np.argwhere(target > 0)
    centre = (
        ((foreground.min(0) + foreground.max(0)) // 2).tolist()
        if foreground.size
        else [size // 2 for size in target.shape]
    )
    figure, axes = _figure(3, 4)
    from matplotlib import colormaps

    palette = colormaps["tab20"](np.linspace(0, 1, num_classes))
    palette[0] = [0, 0, 0, 1]
    labels = ListedColormap(palette).with_extremes(bad=(0, 0, 0, 0))
    error_cmap = ListedColormap(["#101010", "#ff4b4b", "#42a5ff", "#e95dff", "#888888"])
    for axis, index in enumerate(centre):
        slices = [np.take(array, index, axis=axis) for array in (image, target, prediction, errors)]
        for column, (name, array) in enumerate(zip(("Input", "Target", "Prediction", "Errors"), slices, strict=True)):
            ax = axes[axis, column]
            if column == 0:
                ax.imshow(array, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            elif column == 3:
                ax.imshow(array, cmap=error_cmap, norm=BoundaryNorm(np.arange(6) - 0.5, 5), interpolation="nearest")
            else:
                ax.imshow(slices[0], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                ax.imshow(
                    np.ma.masked_where((array == 0) | (slices[1] < 0), array),
                    cmap=labels,
                    vmin=-0.5,
                    vmax=num_classes - 0.5,
                    interpolation="nearest",
                    alpha=0.55,
                )
                ax.imshow(
                    np.ma.masked_where(slices[1] >= 0, np.ones_like(array)),
                    cmap=ListedColormap(["#888888"]).with_extremes(bad=(0, 0, 0, 0)),
                    vmin=0,
                    vmax=1,
                    interpolation="nearest",
                )
            ax.set_title(f"{name} | {'zyx'[axis]}={index}", fontsize=9)
            ax.set_xlabel("voxel index")
            ax.set_ylabel("voxel index")
    figure.suptitle(f"{title}\nRed: FP | Blue: FN | Magenta: wrong tissue | Grey: ignored\n{DISCLAIMER}", fontsize=10)
    return figure, {
        "slice_indices_zyx": centre,
        "slice_selection": "centre of target foreground bounding box, otherwise grid centre",
        "error_counts": {
            name: int((errors == i).sum()) for i, name in enumerate(("correct", "fp", "fn", "wrong_class", "ignored"))
        },
        "display_axes": "voxel indices, no anatomical orientation inferred",
    }


def plot_learning_curves(
    history: Sequence[Mapping[str, Any]], path: Path, *, validation_metric: str = "val/dice"
) -> None:
    figure, axes = _figure(1, 2)
    for key in ("train/loss_epoch", "val/loss"):
        rows = [row for row in history if row.get(key) is not None]
        axes[0, 0].plot([r["epoch"] for r in rows], [r[key] for r in rows], marker="o", label=key)
    axes[0, 0].set(xlabel="Completed epoch (zero based)", ylabel="Loss")
    axes[0, 0].legend()
    rows = [r for r in history if r.get(validation_metric) is not None]
    axes[0, 1].plot([r["epoch"] for r in rows], [r[validation_metric] for r in rows], marker="o")
    axes[0, 1].set(xlabel="Completed epoch (zero based)", ylabel=validation_metric)
    if validation_metric == "val/dice":
        axes[0, 1].set(ylabel="Validation foreground Dice", ylim=(0, 1))
    figure.suptitle(f"Training / validation monitors (not test scores)\n{DISCLAIMER}", fontsize=10)
    save_figure(figure, path)


def residual_panel(
    original: np.ndarray,
    rendered: np.ndarray,
    *,
    title: str,
    spacing_rc: tuple[float, float],
    residual_max: float = 0.25,
) -> Any:
    """Reusable full-frame measured/predicted/error panel for training and evaluation."""
    figure, axes = _figure(1, 3)
    h, w = original.shape
    sy, sx = spacing_rc
    extent = [-sx / 2, (w - 0.5) * sx, (h - 0.5) * sy, -sy / 2]
    for ax, array, name in zip(
        axes[0],
        (original, rendered, np.abs(rendered - original)),
        ("Measured image", "Reconstructed plane", "Absolute intensity error"),
        strict=True,
    ):
        heatmap = ax.imshow(
            array,
            cmap="magma" if name.startswith("Absolute") else "gray",
            vmin=0,
            vmax=residual_max if name.startswith("Absolute") else 1,
            extent=extent,
        )
        ax.set(title=name, xlabel="Frame-local x (mm)", ylabel="Frame-local y (mm)")
    figure.colorbar(heatmap, ax=axes[0, 2], label=f"|prediction - image| (display clips at {residual_max:g})")
    figure.suptitle(f"{title}\n{DISCLAIMER}", fontsize=10)
    return figure


def write_gallery(directory: Path, title: str, images: Sequence[tuple[str, str]]) -> None:
    parts = [
        f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title>",
        "<style>body{max-width:1200px;margin:2em auto;font-family:sans-serif}img{width:100%}</style>",
        f"<h1>{html.escape(title)}</h1><p>{DISCLAIMER}</p>",
    ]
    for filename, caption in images:
        parts.append(
            f"<h2>{html.escape(caption)}</h2><img src='{html.escape(filename, quote=True)}' "
            f"alt='{html.escape(caption, quote=True)}'>"
        )
    (directory / "index.html").write_text("\n".join(parts), encoding="utf-8")


def write_case_diagnostics(
    reconstruction: ReconstructionResult,
    withheld: Sweep | None,
    segmentation: Volume | None,
    reference: Volume | None,
    report: MetricReport,
    directory: Path,
    *,
    worst_frames: int = 4,
    representative_frames: int = 3,
    residual_max: float = 0.25,
) -> None:
    """Final evaluation plots: worst MAE + uniformly spaced withheld frames, bounded PNGs.

    Ranking uses full-frame normalized MAE, including missing support as zero, like the
    existing image metrics. Residual colour scale is fixed across all frames; only display
    saturates at residual_max. JSON errors remain unclipped. No labels are fabricated.
    """
    if worst_frames < 0 or representative_frames < 0 or not np.isfinite(residual_max) or residual_max <= 0:
        raise ValueError("Frame counts must be nonnegative and residual_max must be positive finite")
    directory.mkdir(parents=True, exist_ok=True)
    gallery: list[tuple[str, str]] = []
    rows: list[dict[str, Any]] = []
    scores = {metric.name: metric.value for metric in report.metrics}
    if withheld is not None:
        for index, pose in enumerate(withheld.poses):
            rendered = reconstruction.render_plane(pose, withheld.frame_shape_hw, withheld.spacing_rc)
            error = np.abs(rendered - withheld.images[index])
            frame_id = withheld.frame_ids[index] if withheld.frame_ids is not None else str(index)
            prefix = f"withheld/{index:04d}_{frame_id}/"
            rows.append(
                {
                    "index": index,
                    "frame_id": frame_id,
                    "mae": float(error.mean()),
                    "psnr": scores.get(prefix + "psnr"),
                    "ssim": scores.get(prefix + "ssim"),
                }
            )
        worst = sorted(range(len(rows)), key=lambda i: (-rows[i]["mae"], i))[:worst_frames]
        representative = np.linspace(0, len(rows) - 1, min(representative_frames, len(rows)), dtype=int).tolist()
        selected = list(dict.fromkeys(worst + representative))
        for index in selected:
            original = withheld.images[index]
            rendered = reconstruction.render_plane(withheld.poses[index], withheld.frame_shape_hw, withheld.spacing_rc)
            figure, axes = _figure(1, 3)
            h, w = original.shape
            sy, sx = withheld.spacing_rc
            extent = [-sx / 2, (w - 0.5) * sx, (h - 0.5) * sy, -sy / 2]
            for ax, array, title in zip(
                axes[0],
                (original, rendered, np.abs(rendered - original)),
                ("Withheld image", "Reconstructed plane", "Absolute intensity error"),
                strict=True,
            ):
                heatmap = ax.imshow(
                    array,
                    cmap="magma" if title.startswith("Absolute") else "gray",
                    vmin=0,
                    vmax=residual_max if title.startswith("Absolute") else 1,
                    extent=extent,
                )
                ax.set(title=title, xlabel="Frame-local x (mm)", ylabel="Frame-local y (mm)")
            figure.colorbar(heatmap, ax=axes[0, 2], label=f"|prediction - image| (display clips at {residual_max:g})")
            row = rows[index]
            figure.suptitle(
                f"{report.subject_id} | {row['frame_id']} | MAE {row['mae']:.4f}\n{DISCLAIMER}", fontsize=10
            )
            filename = f"frame_{index:04d}.png"
            save_figure(figure, directory / filename)
            gallery.append(
                (
                    filename,
                    f"{'Worst-MAE selection' if index in worst else 'Representative selection'}: {row['frame_id']}",
                )
            )
        figure, axes = _figure(1, 3)
        for ax, name in zip(axes[0], ("mae", "psnr", "ssim"), strict=True):
            values = [row for row in rows if row[name] is not None]
            ax.plot([row["index"] for row in values], [row[name] for row in values], marker=".")
            ax.set(xlabel="Withheld frame index (acquisition order)", ylabel=name.upper())
        figure.suptitle(
            f"{report.subject_id}: withheld-frame errors, {reconstruction.render_mode} renderer\n{DISCLAIMER}",
            fontsize=10,
        )
        save_figure(figure, directory / "frame_scores.png")
        gallery.insert(0, ("frame_scores.png", "All withheld frames; undefined scores omitted"))
    else:
        worst, selected = [], []
    segmentation_record: dict[str, Any] = {
        "available": False,
        "reason": "segmentation or verified reference labels unavailable",
    }
    if segmentation is not None and reference is not None:
        prediction = resample_volume(segmentation, reference.grid).array
        target = reference.array
        binary = len(segmentation.labels or {}) == 1
        if binary:
            prediction, target = (prediction > 0).astype(np.int64), (target > 0).astype(np.int64)
        label_ids = [*list(segmentation.labels or {}), *list(reference.labels or {})] if not binary else [1]
        num_classes = int(max(target.max(), prediction.max(), *label_ids)) + 1
        image = resample_volume(reconstruction.volume, reference.grid).array
        figure, selection = segmentation_panel(
            image,
            target,
            prediction,
            title=f"{report.subject_id}: final evaluation",
            num_classes=num_classes,
        )
        save_figure(figure, directory / "segmentation_errors.png")
        gallery.append(
            ("segmentation_errors.png", "Reference-lattice segmentation errors; missing reconstruction is background")
        )
        segmentation_record = {
            "available": True,
            "semantics": "foreground union" if binary else "exact tissue IDs",
            "grid": reference.grid.to_dict(),
            "class_names": segmentation.labels,
            **selection,
        }
    write_json(
        directory / "report.json",
        {
            "schema_version": 1,
            "subject_id": report.subject_id,
            "role": "final_evaluation",
            "synthetic": report.metadata.get("synthetic", False),
            "render_mode": reconstruction.render_mode,
            "frames": rows,
            "worst_indices": worst,
            "selected_indices": selected,
            "ranking": "descending full-frame MAE; ties by withheld index",
            "intensity_range": [0, 1],
            "residual_display_max": residual_max,
            "segmentation": segmentation_record,
            "disclaimer": DISCLAIMER,
        },
    )
    write_gallery(directory, f"{report.subject_id}: final evaluation diagnostics", gallery)
