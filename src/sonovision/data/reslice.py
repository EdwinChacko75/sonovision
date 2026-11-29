"""Posed 2D frames resliced from a real 3D reference volume.

This generator turns a labelled 3D ultrasound volume into a :class:`~sonovision.data.types.Sweep`
by sampling planes along explicit sweep trajectories. The frames carry the **real tissue texture
of the source volume** but **no acquisition physics of their own**: shadows, interface brightness
and speckle are frozen to the original 3D probe direction and never change with the slicing
angle, and frames never disagree with each other. Reconstruction on such data tests geometry,
interpolation and gap handling, not the fusion of inconsistent real views. Nothing is added to
the sampled intensities: no simulated attenuation, speckle or noise is fabricated.

World coordinates are the NIfTI affine's millimetres, preserved verbatim.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from sonovision.data.freehand import beam_alignment
from sonovision.data.synthetic import FrameSimConfig, PhantomConfig, SweepSpec, make_sweep_poses
from sonovision.data.types import Sweep, SweepValidationError, Volume, VolumeGrid
from sonovision.geometry.transforms import frame_pixel_centers_world, resample_plane

ACQUISITION = "resliced_reference_volume"


@dataclass(frozen=True)
class FrameSpec:
    """Pixel lattice of every resliced frame and the probe stand-off above the organ."""

    shape_hw: tuple[int, int] = (128, 128)
    spacing_rc: tuple[float, float] = (0.5, 0.5)
    probe_offset_mm: float = 5.0

    def __post_init__(self) -> None:
        if len(self.shape_hw) != 2 or any(not isinstance(n, int) or n < 2 for n in self.shape_hw):
            raise ValueError("shape_hw must be two integers >= 2")
        if len(self.spacing_rc) != 2 or any(not np.isfinite(s) or s <= 0 for s in self.spacing_rc):
            raise ValueError("spacing_rc must be two positive finite millimetre values")
        if not np.isfinite(self.probe_offset_mm):
            raise ValueError("probe_offset_mm must be finite")


# ----------------------------------------------------------------------------- NIfTI input
def grid_from_affine(affine: np.ndarray, shape_xyz: tuple[int, int, int], *, atol: float = 1e-4) -> VolumeGrid:
    """Physical grid of a NIfTI array from its voxel-to-world affine (mm).

    Only rigid-plus-scaling affines are accepted: the three direction columns must be
    orthogonal after removing the voxel spacing. Sheared headers are rejected rather than
    silently approximated.
    """
    affine = np.asarray(affine, dtype=np.float64)
    if affine.shape != (4, 4) or not np.allclose(affine[3], [0, 0, 0, 1], atol=1e-9):
        raise SweepValidationError("NIfTI affine must be a 4x4 homogeneous matrix")
    linear = affine[:3, :3]
    spacing = np.linalg.norm(linear, axis=0)
    if np.any(~np.isfinite(spacing)) or np.any(spacing <= 0):
        raise SweepValidationError("NIfTI affine has a degenerate voxel axis")
    direction = linear / spacing
    if not np.allclose(direction.T @ direction, np.eye(3), atol=atol):
        raise SweepValidationError("NIfTI affine is sheared; direction columns are not orthonormal")
    # Re-orthonormalise the float32 header exactly so the grid contract holds bit-for-bit.
    u, _, vt = np.linalg.svd(direction)
    direction = u @ vt
    return VolumeGrid(
        shape_zyx=(int(shape_xyz[2]), int(shape_xyz[1]), int(shape_xyz[0])),
        spacing_xyz=(float(spacing[0]), float(spacing[1]), float(spacing[2])),
        origin_xyz=(float(affine[0, 3]), float(affine[1, 3]), float(affine[2, 3])),
        direction=direction,
    )


def _read_nifti(path: str | Path, what: str) -> tuple[np.ndarray, VolumeGrid]:
    image = nib.load(str(path))
    if not isinstance(image, nib.Nifti1Image):
        raise SweepValidationError(f"Expected a NIfTI-1 {what} image at {path}")
    raw = np.asanyarray(image.dataobj)
    if raw.ndim == 4 and raw.shape[3] == 1:
        raw = raw[..., 0]
    if raw.ndim != 3:
        raise SweepValidationError(f"Expected a 3D {what} NIfTI, got shape {raw.shape}")
    return raw, grid_from_affine(image.affine, raw.shape)


def load_nifti_intensity(path: str | Path) -> Volume:
    """Load a B-mode NIfTI as float32 in ``[0, 1]`` scaled by the stored integer dtype range."""
    raw, grid = _read_nifti(path, "intensity")
    if np.issubdtype(raw.dtype, np.integer):
        info = np.iinfo(raw.dtype)
        if info.min < 0 and raw.min() < 0:
            raise SweepValidationError("Signed intensity NIfTI with negative values is not supported")
        scale, scaling = float(info.max), f"{raw.dtype.name}/{info.max}"
    else:
        if not np.all(np.isfinite(raw)):
            raise SweepValidationError("Intensity NIfTI contains NaN or Inf")
        if raw.min() < 0 or raw.max() > 1:
            raise SweepValidationError("Floating intensity NIfTI must already lie in [0, 1]")
        scale, scaling = 1.0, "none"
    array = (raw.astype(np.float32) / scale).transpose(2, 1, 0).copy()
    return Volume(array, grid, kind="intensity", metadata={"source": str(path), "intensity_scaling": scaling})


def load_nifti_labels(
    path: str | Path, value_map: dict[int, int], labels: dict[int, str], *, integer_atol: float = 1e-3
) -> Volume:
    """Load a label NIfTI, remapping stored values (e.g. 255 or 1.0) to compact class ids.

    Floating-point masks are accepted when every voxel lies within ``integer_atol`` of an
    integer (some tools write 0/1 masks as float with 1e-13-scale numerical noise); anything
    further from an integer, such as interpolated or probabilistic values, is rejected.
    """
    raw, grid = _read_nifti(path, "label")
    if not np.issubdtype(raw.dtype, np.integer):
        if not np.all(np.isfinite(raw)):
            raise SweepValidationError("Label NIfTI contains NaN or Inf")
        rounded = np.rint(raw)
        if np.abs(raw - rounded).max() > integer_atol:
            raise SweepValidationError("Label NIfTI holds non-integer values (interpolated or probabilistic?)")
        raw = rounded.astype(np.int64)
    present = {int(v) for v in np.unique(raw)}
    unknown = present - set(value_map) - {0}
    if unknown:
        raise SweepValidationError(f"Label NIfTI contains unmapped values {sorted(unknown)}")
    if set(value_map.values()) - set(labels):
        raise SweepValidationError("value_map targets must all be named in labels")
    mapped = np.zeros(raw.shape, dtype=np.uint8)
    for stored, class_id in value_map.items():
        mapped[raw == stored] = class_id
    array = mapped.transpose(2, 1, 0).copy()
    return Volume(array, grid, kind="label", labels=dict(labels), metadata={"source": str(path)})


# ----------------------------------------------------------------------------- reslicing
def frame_validity(
    grid: VolumeGrid, pose: np.ndarray, shape_hw: tuple[int, int], spacing_rc: tuple[float, float]
) -> np.ndarray:
    """Boolean ``[H, W]`` map of pixels whose centres fall inside the source volume."""
    ijk = grid.world_to_index(frame_pixel_centers_world(pose, shape_hw, spacing_rc))
    upper = np.asarray(grid.shape_zyx[::-1], dtype=np.float64) - 1.0
    return np.all((ijk >= 0.0) & (ijk <= upper), axis=-1)


def foreground_bounds_mm(labels: Volume) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned world bounds ``(min_xyz, max_xyz)`` of all positive label voxels."""
    k, j, i = np.nonzero(labels.array > 0)
    if i.size == 0:
        raise SweepValidationError("Label volume has no foreground voxels to place sweeps around")
    lo_ijk = [int(np.min(a)) for a in (i, j, k)]
    hi_ijk = [int(np.max(a)) for a in (i, j, k)]
    corners = np.array(
        [[a, b, c] for a in (lo_ijk[0], hi_ijk[0]) for b in (lo_ijk[1], hi_ijk[1]) for c in (lo_ijk[2], hi_ijk[2])]
    )
    world = labels.grid.index_to_world(corners.astype(np.float64))
    return world.min(axis=0), world.max(axis=0)


def reslice_sweep(
    intensity: Volume,
    labels: Volume | None,
    sweeps: Sequence[SweepSpec],
    frame: FrameSpec,
    subject_id: str,
    *,
    dataset: str,
    metadata: dict[str, Any] | None = None,
    beam_world: Sequence[float] | None = None,
) -> Sweep:
    """Sample posed frames (and per-frame label masks) from a reference volume.

    Sweep trajectories are placed relative to the foreground bounding box of ``labels`` (or
    the whole volume when no labels exist), using the synthetic pose generator: the probe
    starts ``frame.probe_offset_mm`` above the box along world ``-y`` and looks down ``+y``;
    ``azimuth``/``tilt`` in each :class:`SweepSpec` rotate the trajectory. This choice of
    probe side is a deterministic convention in world mm, unrelated to the source probe.

    ``beam_world`` (world +y or -y) rotates every sweep rigidly about the box centre so the probe
    looks along that direction from the matching face of the box (``None`` keeps the legacy
    convention bit-for-bit; other directions are rejected, see
    :func:`~sonovision.data.freehand.beam_alignment`). On TRUSTED the
    legacy ``+y`` beam points from the deep side of the kidney back toward the original 3D probe,
    against the direction the sound travelled; ``[0, -1, 0]`` restores the true acoustic window.
    """
    if not sweeps:
        raise ValueError("At least one sweep specification is required")
    if labels is not None and not labels.grid.same_geometry(intensity.grid):
        raise SweepValidationError("Label and intensity volumes must share one physical grid")
    if labels is not None:
        lo, hi = foreground_bounds_mm(labels)
    else:
        corners = intensity.grid.corners_world()
        lo, hi = corners.min(axis=0), corners.max(axis=0)
    center, radii = (lo + hi) / 2.0, np.maximum((hi - lo) / 2.0, 1e-3)
    alignment = beam_alignment(beam_world, center)
    placement = PhantomConfig(organ_center_mm=tuple(center.tolist()), organ_radii_mm=tuple(radii.tolist()))
    frame_cfg = FrameSimConfig(
        shape_hw=frame.shape_hw, spacing_rc=frame.spacing_rc, probe_offset_mm=frame.probe_offset_mm
    )

    images, masks, poses, frame_ids, sweep_ids, valid_fraction = [], [], [], [], [], []
    for index, spec in enumerate(sweeps):
        sweep_poses = make_sweep_poses(spec, frame_cfg, placement)
        if beam_world is not None:
            sweep_poses = np.einsum("ij,njk->nik", alignment, sweep_poses)
        sweep_id = f"{spec.kind}{index}"
        for i, pose in enumerate(sweep_poses):
            images.append(
                resample_plane(intensity, pose, frame.shape_hw, frame.spacing_rc, mode="linear", fill_value=0.0)
            )
            if labels is not None:
                masks.append(
                    resample_plane(labels, pose, frame.shape_hw, frame.spacing_rc, mode="nearest", fill_value=0)
                )
            valid = frame_validity(intensity.grid, pose, frame.shape_hw, frame.spacing_rc)
            valid_fraction.append(float(valid.mean()))
            poses.append(pose)
            frame_ids.append(f"{sweep_id}/{i:04d}")
            sweep_ids.append(sweep_id)
    stacked = np.clip(np.stack(images).astype(np.float32), 0.0, 1.0)
    return Sweep(
        stacked,
        np.stack(poses),
        frame.spacing_rc,
        subject_id,
        masks=None if labels is None else np.stack(masks).astype(np.uint8),
        labels=None if labels is None else dict(labels.labels or {}),
        frame_ids=frame_ids,
        sweep_ids=sweep_ids,
        pose_source="simulated",
        metadata={
            "dataset": dataset,
            "synthetic": False,
            "acquisition": ACQUISITION,
            "acquisition_note": (
                "frames resliced from one real 3D volume: real texture, poses exact by construction, "
                "no view-dependent artefacts; reconstruction tests geometry not acoustics"
            ),
            "frame": asdict(frame),
            "sweeps": [asdict(spec) for spec in sweeps],
            "placement_bounds_mm": {"min_xyz": lo.tolist(), "max_xyz": hi.tolist()},
            "frame_valid_fraction": valid_fraction,
            **({} if beam_world is None else {"beam_world": [float(v) for v in beam_world]}),
            **(metadata or {}),
        },
    )
