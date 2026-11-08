"""Intensity normalisation and geometry-preserving frame preprocessing.

Every operation that changes pixel geometry (crop, resize) returns an updated :class:`Sweep`
whose poses/spacing keep pixel centres at the same world positions, so downstream code never
has to know whether preprocessing happened.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.ndimage import zoom

from sonovision.data.types import Sweep, SweepValidationError
from sonovision.geometry.transforms import make_pose

NormalizeMethod = Literal["minmax", "percentile", "dtype", "none"]


def to_float01(
    images: np.ndarray,
    method: NormalizeMethod = "dtype",
    percentiles: tuple[float, float] = (0.5, 99.5),
    per_frame: bool = False,
    eps: float = 1e-8,
) -> np.ndarray:
    """Convert frames to float32 in ``[0, 1]``.

    Args:
        images: ``[N, H, W]`` (or ``[H, W]``) array of any numeric dtype.
        method: ``"dtype"`` divides by the dtype range (uint8 -> 255, uint16 -> 65535) and
            min-max normalises floats; ``"minmax"`` rescales to the observed range;
            ``"percentile"`` clips to the given percentiles before rescaling; ``"none"`` only
            casts and validates.
        per_frame: Normalise every frame independently (otherwise the whole stack shares one range).
    """
    arr = np.asarray(images)
    if not np.all(np.isfinite(arr)):
        raise SweepValidationError("images contain NaN or Inf; clean the input before normalising")
    if method == "dtype":
        if arr.dtype == np.uint8:
            return (arr.astype(np.float32) / 255.0).astype(np.float32)
        if arr.dtype == np.uint16:
            return (arr.astype(np.float32) / 65535.0).astype(np.float32)
        if np.issubdtype(arr.dtype, np.integer):
            method = "minmax"
        elif arr.min() >= 0 and arr.max() <= 1:
            return arr.astype(np.float32)
        else:
            method = "minmax"
    arr = arr.astype(np.float32)
    if method == "none":
        if arr.min() < 0 or arr.max() > 1:
            raise SweepValidationError("method='none' requires images already in [0, 1]")
        return arr
    axes = tuple(range(1, arr.ndim)) if (per_frame and arr.ndim == 3) else None
    if method == "percentile":
        lo = np.percentile(arr, percentiles[0], axis=axes, keepdims=True)
        hi = np.percentile(arr, percentiles[1], axis=axes, keepdims=True)
        arr = np.clip(arr, lo, hi)
    else:
        lo = arr.min(axis=axes, keepdims=True)
        hi = arr.max(axis=axes, keepdims=True)
    out = (arr - lo) / np.maximum(hi - lo, eps)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def crop_sweep(sweep: Sweep, row0: int, row1: int, col0: int, col1: int) -> Sweep:
    """Crop every frame to ``[row0:row1, col0:col1]`` and shift poses so world geometry is unchanged."""
    h, w = sweep.frame_shape_hw
    if not (0 <= row0 < row1 <= h and 0 <= col0 < col1 <= w):
        raise ValueError(f"invalid crop rows [{row0},{row1}) cols [{col0},{col1}) for frames of shape {(h, w)}")
    shift = make_pose(np.eye(3), np.array([col0 * sweep.spacing_rc[1], row0 * sweep.spacing_rc[0], 0.0]))
    poses = np.einsum("nij,jk->nik", sweep.poses, shift)
    return Sweep(
        images=sweep.images[:, row0:row1, col0:col1],
        poses=poses,
        spacing_rc=sweep.spacing_rc,
        subject_id=sweep.subject_id,
        masks=None if sweep.masks is None else sweep.masks[:, row0:row1, col0:col1],
        labels=sweep.labels,
        frame_ids=list(sweep.frame_ids or []),
        sweep_ids=list(sweep.sweep_ids or []),
        pose_source=sweep.pose_source,
        metadata={**sweep.metadata, "crop": [row0, row1, col0, col1]},
    )


def resize_sweep(sweep: Sweep, shape_hw: tuple[int, int]) -> Sweep:
    """Resample frames to ``shape_hw`` keeping the physical field of view.

    The new pixel spacing is ``old_spacing * old_shape / new_shape`` and the pose is shifted by
    half the spacing difference so that the *outer edges* of the image stay fixed in world
    space (``align_corners=False`` semantics).
    """
    h, w = sweep.frame_shape_hw
    nh, nw = int(shape_hw[0]), int(shape_hw[1])
    if nh <= 0 or nw <= 0:
        raise ValueError(f"target shape must be positive, got {shape_hw}")
    factors = (nh / h, nw / w)
    new_spacing = (sweep.spacing_rc[0] * h / nh, sweep.spacing_rc[1] * w / nw)
    images = np.stack([zoom(img, factors, order=1, mode="nearest", grid_mode=True) for img in sweep.images]).astype(
        np.float32
    )
    images = np.clip(images, 0.0, 1.0)
    masks = None
    if sweep.masks is not None:
        masks = np.stack([zoom(m, factors, order=0, mode="nearest", grid_mode=True) for m in sweep.masks]).astype(
            sweep.masks.dtype
        )
    dx = 0.5 * (new_spacing[1] - sweep.spacing_rc[1])
    dy = 0.5 * (new_spacing[0] - sweep.spacing_rc[0])
    shift = make_pose(np.eye(3), np.array([dx, dy, 0.0]))
    poses = np.einsum("nij,jk->nik", sweep.poses, shift)
    return Sweep(
        images=images,
        poses=poses,
        spacing_rc=new_spacing,
        subject_id=sweep.subject_id,
        masks=masks,
        labels=sweep.labels,
        frame_ids=list(sweep.frame_ids or []),
        sweep_ids=list(sweep.sweep_ids or []),
        pose_source=sweep.pose_source,
        metadata={**sweep.metadata, "resized_from": [h, w]},
    )


def normalize_sweep(sweep: Sweep, method: NormalizeMethod = "minmax", per_frame: bool = False) -> Sweep:
    """Return a sweep with intensities normalised to ``[0, 1]``."""
    images = to_float01(sweep.images, method=method, per_frame=per_frame)
    return Sweep(
        images=images,
        poses=sweep.poses,
        spacing_rc=sweep.spacing_rc,
        subject_id=sweep.subject_id,
        masks=sweep.masks,
        labels=sweep.labels,
        frame_ids=list(sweep.frame_ids or []),
        sweep_ids=list(sweep.sweep_ids or []),
        pose_source=sweep.pose_source,
        metadata={**sweep.metadata, "normalization": method},
    )
