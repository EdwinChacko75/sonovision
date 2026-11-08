"""Rigid-transform helpers and frame <-> volume coordinate mapping (NumPy).

See ``docs/conventions.md``. All functions take and return world coordinates in millimetres and
poses as ``4x4`` ``T_world_from_frame`` matrices. Differentiable (PyTorch) counterparts live in
:mod:`sonovision.geometry.torch_sampling`.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.ndimage import map_coordinates

from sonovision.data.types import Sweep, Volume, VolumeGrid

InterpMode = Literal["linear", "nearest"]


# ---------------------------------------------------------------------------- basic rigid ops
def rotation_matrix(axis: str | np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotation matrix (3x3) about a principal axis ``'x'|'y'|'z'`` or an arbitrary unit vector."""
    if isinstance(axis, str):
        axis_vec = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}[axis.lower()]
    else:
        axis_vec = np.asarray(axis, dtype=np.float64)
        norm = np.linalg.norm(axis_vec)
        if norm == 0:
            raise ValueError("rotation axis must be non-zero")
        axis_vec = axis_vec / norm
    x, y, z = axis_vec
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    cc = 1.0 - c
    return np.array(
        [
            [c + x * x * cc, x * y * cc - z * s, x * z * cc + y * s],
            [y * x * cc + z * s, c + y * y * cc, y * z * cc - x * s],
            [z * x * cc - y * s, z * y * cc + x * s, c + z * z * cc],
        ]
    )


def make_pose(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Assemble a ``4x4`` homogeneous transform from ``3x3`` rotation and ``(3,)`` translation."""
    pose = np.eye(4)
    pose[:3, :3] = np.asarray(rotation, dtype=np.float64)
    pose[:3, 3] = np.asarray(translation, dtype=np.float64)
    return pose


def invert_pose(pose: np.ndarray) -> np.ndarray:
    """Inverse of a rigid transform (uses the transpose of the rotation block)."""
    pose = np.asarray(pose, dtype=np.float64)
    rot_t = pose[..., :3, :3].swapaxes(-1, -2)
    inv = np.zeros_like(pose)
    inv[..., :3, :3] = rot_t
    inv[..., :3, 3] = -np.einsum("...ij,...j->...i", rot_t, pose[..., :3, 3])
    inv[..., 3, 3] = 1.0
    return inv


def compose(*poses: np.ndarray) -> np.ndarray:
    """Compose transforms left-to-right: ``compose(A, B)`` applies ``B`` first, then ``A``."""
    out = np.eye(4)
    for pose in poses:
        out = out @ np.asarray(pose, dtype=np.float64)
    return out


def is_rigid(pose: np.ndarray, atol: float = 1e-6) -> bool:
    """True if ``pose`` is a proper rigid transform (orthonormal rotation, det +1, homogeneous row)."""
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (4, 4):
        return False
    rot = pose[:3, :3]
    return bool(
        np.allclose(rot.T @ rot, np.eye(3), atol=atol)
        and np.isclose(np.linalg.det(rot), 1.0, atol=atol)
        and np.allclose(pose[3], [0, 0, 0, 1], atol=atol)
    )


def apply_pose(pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply ``pose`` to points ``[..., 3]``."""
    points = np.asarray(points, dtype=np.float64)
    return points @ pose[:3, :3].T + pose[:3, 3]


# ---------------------------------------------------------------------------- frame geometry
def pixel_to_plane_mm(rows: np.ndarray, cols: np.ndarray, spacing_rc: tuple[float, float]) -> np.ndarray:
    """Map pixel indices to frame-plane coordinates ``(x, y, 0)`` in mm."""
    rows = np.asarray(rows, dtype=np.float64)
    cols = np.asarray(cols, dtype=np.float64)
    x = cols * spacing_rc[1]
    y = rows * spacing_rc[0]
    return np.stack([x, y, np.zeros_like(x)], axis=-1)


def frame_pixel_centers_world(
    pose: np.ndarray, shape_hw: tuple[int, int], spacing_rc: tuple[float, float]
) -> np.ndarray:
    """World coordinates ``[H, W, 3]`` of every pixel centre of a frame with the given pose."""
    h, w = shape_hw
    rows, cols = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    plane = pixel_to_plane_mm(rows, cols, spacing_rc)
    return apply_pose(np.asarray(pose), plane)


def frame_corners_world(pose: np.ndarray, shape_hw: tuple[int, int], spacing_rc: tuple[float, float]) -> np.ndarray:
    """World coordinates ``[4, 3]`` of the outer corners of a frame (half-pixel padded)."""
    h, w = shape_hw
    rows = np.array([-0.5, -0.5, h - 0.5, h - 0.5])
    cols = np.array([-0.5, w - 0.5, -0.5, w - 0.5])
    return apply_pose(np.asarray(pose), pixel_to_plane_mm(rows, cols, spacing_rc))


def sweep_bounds_world(
    poses: np.ndarray, shape_hw: tuple[int, int], spacing_rc: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned world bounding box ``(min_xyz, max_xyz)`` covering all frames."""
    corners = np.concatenate([frame_corners_world(p, shape_hw, spacing_rc) for p in poses], axis=0)
    return corners.min(axis=0), corners.max(axis=0)


def grid_from_sweep(sweep: Sweep, spacing_xyz: tuple[float, float, float], margin_mm: float = 0.0) -> VolumeGrid:
    """Axis-aligned :class:`VolumeGrid` enclosing every frame of ``sweep``."""
    lo, hi = sweep_bounds_world(sweep.poses, sweep.frame_shape_hw, sweep.spacing_rc)
    return VolumeGrid.from_bounds(lo, hi, spacing_xyz, margin_mm=margin_mm)


# ---------------------------------------------------------------------------- resampling
def sample_volume_at_world_points(
    volume: Volume,
    points_xyz: np.ndarray,
    mode: InterpMode = "linear",
    fill_value: float = 0.0,
) -> np.ndarray:
    """Sample ``volume`` at world points ``[..., 3]``; points outside the grid get ``fill_value``."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    ijk = volume.grid.world_to_index(pts.reshape(-1, 3))
    # Physical/index roundtrips on rotated grids can put exact boundary centres a few
    # ulps outside the centre domain. SciPy's constant mode would turn those into fill
    # values. Snap only within a small index tolerance; actual outside samples remain
    # outside and keep the declared fill behaviour.
    upper = np.asarray(volume.grid.shape_xyz, dtype=np.float64) - 1
    ijk = np.where(np.abs(ijk) <= 1e-7, 0.0, ijk)
    ijk = np.where(np.abs(ijk - upper) <= 1e-7, upper, ijk)
    coords = np.stack([ijk[:, 2], ijk[:, 1], ijk[:, 0]], axis=0)  # map_coordinates wants (k, j, i)
    order = 1 if mode == "linear" else 0
    array = volume.array
    if mode == "nearest" or np.issubdtype(array.dtype, np.integer):
        order = 0
    values = map_coordinates(
        array.astype(np.float64 if order else array.dtype), coords, order=order, mode="constant", cval=fill_value
    )
    out = values.reshape(pts.shape[:-1])
    return out.astype(array.dtype) if order == 0 else out.astype(np.float32)


def resample_plane(
    volume: Volume,
    pose: np.ndarray,
    shape_hw: tuple[int, int],
    spacing_rc: tuple[float, float],
    mode: InterpMode = "linear",
    fill_value: float = 0.0,
) -> np.ndarray:
    """Extract the 2D slice ``[H, W]`` of ``volume`` seen by a frame at ``pose``.

    This is the single operation shared by evaluation (withheld-plane consistency), the viewer
    (original vs reconstructed slice comparison) and synthetic data generation.
    """
    points = frame_pixel_centers_world(pose, shape_hw, spacing_rc)
    return sample_volume_at_world_points(volume, points, mode=mode, fill_value=fill_value)


def frame_depth_mm(shape_hw: tuple[int, int], spacing_rc: tuple[float, float]) -> np.ndarray:
    """Per-pixel depth (distance along the frame's y axis) in mm, ``[H, W]``."""
    h, w = shape_hw
    return np.repeat((np.arange(h) * spacing_rc[0])[:, None], w, axis=1)
