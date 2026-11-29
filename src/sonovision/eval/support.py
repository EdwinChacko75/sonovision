"""One observation footprint per case, shared by every method (audit findings F-03 and F-11).

Whole-grid 3D scores and whole-sweep withheld scores mix two questions: how well a method fills
in between the frames it was given, and what it guesses where no frame looked. The *common
support* separates them. It is the set of voxels the locked compounding baseline observes
(``recon=compounding``: distance-weighted kernel of radius 1.5 mm, before hole filling), that is,
every voxel whose centre lies within ``kernel_radius_mm`` of a fitting pixel centre. It depends only
on the fitting frames and the grid, never on a reference, so it is the same footprint for every
method scored on the same case.

- 3D: ``reference_common/*`` scores the volume on the support, ``reference_unobserved/*`` on the
  rest of the reference's support (extrapolation, reported separately, never mixed in).
- Withheld planes: each frame records the share of its field of view (measured pixels above
  ``fov_threshold``) that falls in the support. Frames at or above ``inside_fraction`` are
  *inside* the fitted sweeps; the rest are *beyond* them (``withheld_inside_*``,
  ``withheld_beyond_*``).
"""

from __future__ import annotations

import numpy as np

from sonovision.data.types import Sweep, VolumeGrid
from sonovision.geometry.transforms import frame_pixel_centers_world
from sonovision.recon.base import ReconstructionResult, Reconstructor
from sonovision.recon.cache import ReconstructionCache, reconstruct
from sonovision.recon.compounding import CompoundingReconstructor

SUPPORT_KERNEL_MM = 1.5
"""Kernel radius of the locked compounding baseline (``configs/recon/compounding.yaml``)."""

INSIDE_FRACTION = 0.95
"""A withheld frame is inside the fitted sweeps when this share of its field of view is in the support."""


def _check_kernel(kernel_radius_mm: float) -> float:
    if not np.isfinite(kernel_radius_mm) or kernel_radius_mm <= 0:
        raise ValueError("support kernel_radius_mm must be positive finite")
    return float(kernel_radius_mm)


def observed_support(
    sweep: Sweep,
    grid: VolumeGrid,
    kernel_radius_mm: float = SUPPORT_KERNEL_MM,
    *,
    cache: ReconstructionCache | None = None,
) -> np.ndarray:
    """Boolean ``[D, H, W]`` mask of the voxels of ``grid`` the compounding baseline observes from ``sweep``.

    Computed with the baseline's own accumulation (no hole filling), so it equals the
    ``coverage_mask`` a ``recon=compounding`` run records on the same grid. ``sweep`` must be the
    modelling sweep (fitting frames, no masks or labels).
    """
    baseline = CompoundingReconstructor(
        grid_spacing_xyz=grid.spacing_xyz,
        method="distance_weighted",
        kernel_radius_mm=_check_kernel(kernel_radius_mm),
        hole_fill_radius_vox=0,
    )
    result, _ = reconstruct(baseline, sweep, grid, cache=cache)
    return np.asarray(result.extras["coverage_mask"], dtype=bool)


def reusable_support(
    reconstructor: Reconstructor, result: ReconstructionResult, kernel_radius_mm: float = SUPPORT_KERNEL_MM
) -> np.ndarray | None:
    """The method's own observed mask when it is the baseline footprint by construction, else ``None``.

    True for distance-weighted compounding (and subclasses such as ``compounding_idwfill``) with the
    same kernel radius: its ``coverage_mask`` is taken before hole filling or backfill.
    """
    if not isinstance(reconstructor, CompoundingReconstructor):
        return None
    if reconstructor.method != "distance_weighted":
        return None
    if not np.isclose(reconstructor.kernel_radius_mm, _check_kernel(kernel_radius_mm), rtol=0.0, atol=1e-12):
        return None
    mask = result.extras.get("coverage_mask")
    if mask is None or np.shape(mask) != result.volume.grid.shape_zyx:
        return None
    return np.asarray(mask, dtype=bool)


def frame_support_fractions(
    frames: Sweep, support: np.ndarray, grid: VolumeGrid, *, fov_threshold: float = 1e-6
) -> np.ndarray:
    """Per frame, the share of its field of view whose pixel centres fall in a support voxel.

    The field of view is the measured pixels above ``fov_threshold``; each pixel centre is assigned to
    its nearest voxel, and centres outside the grid count as unsupported. A frame with an empty field
    of view gets NaN (neither inside nor beyond).
    """
    support = np.asarray(support, dtype=bool)
    if support.shape != grid.shape_zyx:
        raise ValueError("support must match the grid shape")
    shape_xyz = np.asarray(grid.shape_xyz)
    fractions = np.full(frames.n_frames, np.nan)
    for index, (image, pose) in enumerate(zip(frames.images, frames.poses, strict=True)):
        fov = image > fov_threshold
        if not fov.any():
            continue
        centres = frame_pixel_centers_world(pose, frames.frame_shape_hw, frames.spacing_rc)[fov]
        ijk = np.floor(grid.world_to_index(centres) + 0.5).astype(np.int64)
        inside = np.all((ijk >= 0) & (ijk < shape_xyz), axis=1)
        hit = np.zeros(len(ijk), dtype=bool)
        i, j, k = ijk[inside].T
        hit[inside] = support[k, j, i]
        fractions[index] = float(hit.mean())
    return fractions
