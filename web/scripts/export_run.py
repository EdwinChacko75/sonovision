#!/usr/bin/env python3
"""Export one subject of a finished SonoVision run to the JSON the browser viewer loads.

The run is read through ``sonovision-web``'s own loader (:func:`sonovision.viz.scene.load_viewer_run`),
and the review layers are built with that viewer's helpers, so the page shows what the run scored:

- the reconstruction as Gaussians (one per kept voxel, world mm, thinned evenly to the page budget);
- predicted and expert organ surfaces, and false-positive / false-negative regions between them;
- withheld frames as measured | reconstructed | error panes with expert (green) and predicted (red)
  outlines, each frame's place in 3D, and its stored PSNR, SSIM and organ Dice;
- the run's stored scores and the dataset citation.

It works for every reconstruction method (compounding, ImplicitVol, Ultra-NeRF, UltraGauss) because
it reads the run's outputs, not a method's checkpoint. Nothing is refitted or written into the run.

    python web/scripts/export_run.py outputs/trusted-nnunet3d-v1-test-lcc --subject 263L -o 263L.json

Expert layers need the dataset on this machine (``--data-root``, as for ``sonovision-web``); without
it, pass ``--no-reference`` and the page shows the reconstruction, prediction and frames only.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes

from sonovision.data.types import Volume, VolumeGrid
from sonovision.viz.compare import (
    compare_labels,
    frame_grid,
    panel_image,
    predicted_outline,
    reference_labels_on_grid,
)
from sonovision.viz.scene import SCORED_SOURCE_TEXT, ViewerRun, dataset_citations, load_references, load_viewer_run

# Colours as in sonovision-web (viz/web.py, viz/layers.py).
EXPERT_RGB = (50, 205, 50)
PREDICTED_RGB = (255, 99, 71)
SURFACE_COLOURS = {
    "predicted": "#ff6347",
    "expert": "#32cd32",
    "false_positive": "#e95dff",
    "false_negative": "#42a5ff",
}
SURFACE_NAMES = {
    "predicted": "Predicted",
    "expert": "Expert",
    "false_positive": "False positive",
    "false_negative": "False negative",
}
ERROR_RANGE = 0.25
SCORE_ROWS = (
    ("withheld_psnr", "Withheld PSNR (dB)", 2),
    ("withheld_ssim", "Withheld SSIM", 3),
    ("whole_organ_dice", "Organ Dice", 3),
    ("mssd_mm", "MSSD (mm)", 2),
    ("hd95_mm", "HD95 (mm)", 2),
    ("reconstruction_fit_seconds", "Fit time (s)", 0),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="Run directory (holds <subject>/reconstruction.nii.gz).")
    parser.add_argument("--subject", required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--name", default=None, help="Title in the viewer. Default: '<subject> · <method>'.")
    parser.add_argument(
        "--mask",
        choices=("predicted", "expert", "none"),
        default="predicted",
        help="Gaussians near the predicted organ, the expert organ, or the whole volume. Default: predicted.",
    )
    parser.add_argument("--label", type=int, default=None, help="Only this label id of the mask. Default: all foreground.")
    parser.add_argument("--margin-mm", type=float, default=4.0, help="Tissue context kept around the mask.")
    parser.add_argument("--data-root", default=None, help="Where the dataset lives on this machine (expert layers).")
    parser.add_argument("--no-reference", action="store_true", help="Skip expert, false-positive and false-negative layers.")
    parser.add_argument("--min-intensity", type=float, default=0.06, help="Drop voxels darker than this after windowing.")
    parser.add_argument(
        "--max",
        dest="max_gaussians",
        type=int,
        default=12000,
        help="Gaussian budget, thinned evenly. The default matches what the page draws at once. 0 keeps all.",
    )
    parser.add_argument("--percentiles", type=float, nargs=2, default=(1.0, 99.5), metavar=("LO", "HI"))
    parser.add_argument("--frames", type=int, default=24, help="Withheld frames to include (0 for none).")
    parser.add_argument("--no-surfaces", action="store_true", help="Leave out the segmentation surfaces.")
    args = parser.parse_args()
    if args.max_gaussians < 0 or args.margin_mm < 0 or args.frames < 0 or not 0 <= args.min_intensity < 1:
        raise SystemExit("--max, --frames and --margin-mm must be >= 0 and --min-intensity in [0, 1)")
    lo_pct, hi_pct = args.percentiles
    if not 0 <= lo_pct < hi_pct <= 100:
        raise SystemExit("--percentiles must satisfy 0 <= LO < HI <= 100")
    if args.mask == "expert" and args.no_reference:
        raise SystemExit("--mask expert needs the reference; drop --no-reference")

    run = load_viewer_run(args.run, args.subject)
    grid = run.volume.grid
    predicted = None if run.segmentation is None else np.asarray(run.segmentation.array) > 0
    expert, comparison = _expert(run, args)

    region = _region(run, predicted, expert, args)
    payload: dict[str, Any] = {"name": args.name or f"{args.subject} · {run.method}"}
    payload.update(_gaussians(run, region, args))
    payload["source"] = {
        "run": run.directory.resolve().name,
        "subject": args.subject,
        "method": run.method,
        "segmenter": run.segmenter,
        "notice": run.display_notice,
    }
    if not args.no_surfaces:
        masks = {"predicted": predicted, "expert": expert}
        if comparison is not None:
            masks["false_positive"] = comparison.false_positive
            masks["false_negative"] = comparison.false_negative
        payload["surfaces"] = [
            _surface(key, mask, grid) for key, mask in masks.items() if mask is not None and mask.any()
        ]
        if comparison is not None and comparison.dice is not None:
            payload["overlayDice"] = round(comparison.dice, 3)
    if args.frames:
        payload["frames"], payload["framePicks"] = _frames(run, args.frames)
    payload["scores"] = _scores(run)
    citations = dataset_citations([run.directory])
    if citations:
        payload["citation"] = citations

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")))
    size_mb = args.output.stat().st_size / 1e6
    print(
        f"wrote {args.output} ({size_mb:.1f} MB): {payload['count']} Gaussians, "
        f"{len(payload.get('surfaces', []))} surfaces, {len(payload.get('frames', []))} withheld frames "
        f"({run.method}, {args.mask} mask)"
    )
    for citation in citations:
        print(f"cite with any display of this data: {citation}")


# ---------------------------------------------------------------------------- reference
def _expert(run: ViewerRun, args: argparse.Namespace):
    """Expert foreground on the reconstruction grid and its comparison with the prediction, if available."""
    if args.no_reference:
        return None, None
    try:
        references = load_references(run, args.data_root)
    except (OSError, ValueError, ImportError) as exc:
        if args.mask == "expert":
            raise SystemExit(f"expert labels unavailable: {exc}") from exc
        print(f"note: no expert layers ({exc}); pass --data-root, or --no-reference to silence this")
        return None, None
    if references.labels is None:
        if args.mask == "expert":
            raise SystemExit(f"the dataset has no expert labels for {run.subject}")
        return None, None
    resampled = reference_labels_on_grid(references.labels, run.volume.grid)
    expert = np.asarray(resampled[0].array) > 0
    comparison = None
    if run.segmentation is not None:
        comparison = compare_labels(run.segmentation, references.labels, resampled)
    return expert, comparison


# ---------------------------------------------------------------------------- Gaussians
def _region(run: ViewerRun, predicted, expert, args: argparse.Namespace) -> np.ndarray | None:
    if args.mask == "none":
        return None
    if args.mask == "predicted":
        if run.segmentation is None:
            raise SystemExit(f"{run.case_dir} has no segmentation.nii.gz; use --mask expert or --mask none")
        labels = np.asarray(run.segmentation.array)
        mask = labels == args.label if args.label is not None else predicted
    else:
        mask = expert
    if mask is None or not mask.any():
        raise SystemExit(f"the {args.mask} mask of {run.subject} is empty; try --mask none or another --label")
    return _grow(mask, run.volume.grid, args.margin_mm)


def _grow(mask: np.ndarray, grid: VolumeGrid, margin_mm: float) -> np.ndarray:
    if margin_mm <= 0:
        return mask
    sz, sy, sx = grid.spacing_zyx
    rz, ry, rx = (max(0, round(margin_mm / s)) for s in (sz, sy, sx))
    zz, yy, xx = np.ogrid[-rz : rz + 1, -ry : ry + 1, -rx : rx + 1]
    ball = (zz * sz) ** 2 + (yy * sy) ** 2 + (xx * sx) ** 2 <= margin_mm**2
    return ndimage.binary_dilation(mask, structure=ball)


def _gaussians(run: ViewerRun, region: np.ndarray | None, args: argparse.Namespace) -> dict[str, Any]:
    grid = run.volume.grid
    values = np.asarray(run.volume.array, dtype=np.float32)
    lo, hi = np.percentile(values[region] if region is not None else values, args.percentiles)
    if not hi > lo:
        hi = lo + 1e-6
    intensity = np.clip((values - lo) / (hi - lo), 0.0, 1.0)

    keep = intensity >= args.min_intensity
    if region is not None:
        keep &= region
    if run.coverage is not None:
        keep &= run.coverage  # voxels no fitting frame touched hold no data, only fill
    total = int(keep.sum())
    if total == 0:
        raise SystemExit("no voxel passes the mask and --min-intensity")

    # Thin evenly, never by brightness: keeping only bright voxels would hollow out dark tissue.
    stride = 1
    if args.max_gaussians and total > args.max_gaussians:
        stride = max(1, math.floor((total / args.max_gaussians) ** (1.0 / 3.0)))
        lattice = np.zeros_like(keep)
        lattice[::stride, ::stride, ::stride] = True
        keep &= lattice
    k_idx, j_idx, i_idx = np.nonzero(keep)  # array is [D, H, W] = (k, j, i)
    spread = 1.0
    if args.max_gaussians and k_idx.size > args.max_gaussians:
        spread = (k_idx.size / args.max_gaussians) ** (1.0 / 3.0)
        chosen = np.sort(np.random.default_rng(0).choice(k_idx.size, args.max_gaussians, replace=False))
        k_idx, j_idx, i_idx = k_idx[chosen], j_idx[chosen], i_idx[chosen]
    weight = intensity[k_idx, j_idx, i_idx]

    positions = grid.index_to_world(np.stack([i_idx, j_idx, k_idx], axis=1).astype(np.float64))
    sigma = 0.5 * stride * spread * np.asarray(grid.spacing_xyz, dtype=np.float64)
    opacity = np.clip(0.12 + 0.78 * weight**1.2, 0.0, 1.0)
    n = positions.shape[0]
    out: dict[str, Any] = {
        "count": n,
        "positions": _round(positions, 3),
        "scales": _round(np.tile(sigma, (n, 1)), 4),
        "intensity": _round(weight, 4),
        "opacity": _round(opacity, 4),
    }
    quaternion = _direction_quaternion(grid.direction)
    if not np.allclose(quaternion, (0.0, 0.0, 0.0, 1.0), atol=1e-9):  # the viewer defaults to identity
        out["quaternions"] = _round(np.tile(quaternion, (n, 1)), 5)
    return out


def _direction_quaternion(direction: np.ndarray) -> np.ndarray:
    """xyzw rotation from the grid's index axes to world; a mirrored grid flips one axis, which a Gaussian ignores."""
    matrix = np.asarray(direction, dtype=np.float64).copy()
    if np.linalg.det(matrix) < 0:
        matrix[:, 0] *= -1
    return Rotation.from_matrix(matrix).as_quat()


# ---------------------------------------------------------------------------- surfaces
def _surface(key: str, mask: np.ndarray, grid: VolumeGrid) -> dict[str, Any]:
    """Isosurface of a binary mask in world mm. Lightly smoothed for display; the masks are unchanged."""
    step = 1 if mask.sum() < 250_000 else 2
    field = ndimage.gaussian_filter(np.pad(mask, 2).astype(np.float32), sigma=0.7)
    verts, faces, _normals, _values = marching_cubes(field, level=0.5, step_size=step, allow_degenerate=False)
    ijk = verts[:, ::-1] - 2.0  # (k, j, i) padded -> (i, j, k)
    world = grid.index_to_world(ijk)
    if np.linalg.det(grid.direction) < 0:  # keep outward normals on mirrored grids
        faces = faces[:, ::-1]
    return {
        "key": key,
        "name": SURFACE_NAMES[key],
        "color": SURFACE_COLOURS[key],
        "positions": _round(world, 2),
        "indices": faces.astype(int).reshape(-1).tolist(),
    }


# ---------------------------------------------------------------------------- frames
def _frames(run: ViewerRun, limit: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    withheld, scored = run.withheld, run.scored
    if withheld is None or scored is None or not withheld.n_frames:
        return [], {}
    n = withheld.n_frames
    picks = run.frames_by_score("psnr")
    chosen = set(np.linspace(0, n - 1, min(limit, n)).round().astype(int).tolist()) | set(picks.values())
    order = sorted(chosen)
    h, w = withheld.frame_shape_hw
    spacing = withheld.spacing_rc
    scale = 2 if max(h, w) < 200 else 1
    source = SCORED_SOURCE_TEXT[run.scored_source or "unscored_volume_reslice"]
    frames = []
    for index in order:
        pose, measured, rendered = withheld.poses[index], withheld.images[index], scored[index]
        outlines: list[tuple[np.ndarray, tuple[int, int, int]]] = []
        if withheld.masks is not None:
            outlines.append((withheld.masks[index] > 0, EXPERT_RGB))
        if run.segmentation is not None:
            outlines.append((predicted_outline(run.segmentation, pose, (h, w), spacing), PREDICTED_RGB))
        plane = frame_grid(pose, (h, w), spacing)
        corners = plane.index_to_world(
            np.array([[-0.5, -0.5, 0], [w - 0.5, -0.5, 0], [w - 0.5, h - 0.5, 0], [-0.5, h - 0.5, 0]], dtype=np.float64)
        )
        scores = run.frame_scores(index)
        frames.append(
            {
                "id": run.withheld_frame_ids[index],
                "index": index,
                "corners": _round(corners, 3),
                "measured": panel_image(measured, vmin=0.0, vmax=1.0, outlines=outlines, spacing_rc=spacing, scale=scale),
                "reconstructed": panel_image(
                    rendered, vmin=0.0, vmax=1.0, outlines=outlines, spacing_rc=spacing, scale=scale
                ),
                "error": panel_image(
                    np.abs(rendered.astype(np.float64) - measured),
                    vmin=0.0,
                    vmax=ERROR_RANGE,
                    cmap="error",
                    spacing_rc=spacing,
                    scale=scale,
                ),
                "psnr": _maybe(scores["psnr"], 2),
                "ssim": _maybe(scores["ssim"], 3),
                "dice": _maybe(scores["organ_dice"], 3),
            }
        )
    position = {index: i for i, index in enumerate(order)}
    return frames, {"total": n, "source": source, **{k: position[v] for k, v in picks.items()}}


# ---------------------------------------------------------------------------- scores
def _scores(run: ViewerRun) -> list[dict[str, Any]]:
    rows = []
    for key, label, digits in SCORE_ROWS:
        metric = run.metric(key)
        if metric is not None and metric.defined and metric.value is not None:
            rows.append({"label": label, "value": round(float(metric.value), digits)})
    return rows


def _maybe(value: float | None, digits: int) -> float | None:
    return None if value is None else round(float(value), digits)


def _round(values: np.ndarray, digits: int) -> list[float]:
    return [round(float(value), digits) for value in np.asarray(values).reshape(-1)]


if __name__ == "__main__":
    main()
