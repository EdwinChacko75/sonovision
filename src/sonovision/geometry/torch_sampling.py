"""Differentiable (PyTorch) counterparts of the NumPy geometry helpers.

These are used by neural reconstruction methods (implicit fields, Gaussian fields, NeRF-style
renderers) and by pose-refinement code. Conventions are identical to
:mod:`sonovision.geometry.transforms`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from sonovision.data.types import VolumeGrid


def grid_tensors(
    grid: VolumeGrid, device: torch.device | str | None = None, dtype: torch.dtype = torch.float32
) -> dict[str, Tensor]:
    """Return ``origin``, ``spacing``, ``direction`` and ``size_xyz`` tensors for a grid."""
    return {
        "origin": torch.tensor(grid.origin_xyz, device=device, dtype=dtype),
        "spacing": torch.tensor(grid.spacing_xyz, device=device, dtype=dtype),
        "direction": torch.tensor(grid.direction, device=device, dtype=dtype),
        "size_xyz": torch.tensor(grid.shape_xyz, device=device, dtype=dtype),
    }


def world_to_index_torch(points_xyz: Tensor, grid: VolumeGrid) -> Tensor:
    """World mm ``[..., 3]`` -> continuous voxel index ``[..., 3]`` in (i, j, k) order."""
    g = grid_tensors(grid, device=points_xyz.device, dtype=points_xyz.dtype)
    local = (points_xyz - g["origin"]) @ g["direction"]
    return local / g["spacing"]


def index_to_world_torch(ijk: Tensor, grid: VolumeGrid) -> Tensor:
    g = grid_tensors(grid, device=ijk.device, dtype=ijk.dtype)
    return (ijk * g["spacing"]) @ g["direction"].T + g["origin"]


def world_to_normalized(points_xyz: Tensor, grid: VolumeGrid) -> Tensor:
    """World mm -> ``grid_sample`` normalised coordinates in ``[-1, 1]`` (``align_corners=True``)."""
    ijk = world_to_index_torch(points_xyz, grid)
    size = torch.tensor(grid.shape_xyz, device=points_xyz.device, dtype=points_xyz.dtype)
    return 2.0 * ijk / (size - 1.0).clamp(min=1.0) - 1.0


def sample_volume_torch(
    array: Tensor,
    grid: VolumeGrid,
    points_xyz: Tensor,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
) -> Tensor:
    """Trilinearly sample ``array`` (``[D, H, W]`` or ``[C, D, H, W]``) at world points ``[..., 3]``.

    Returns ``[...]`` for a single-channel array or ``[..., C]`` for multi-channel input.
    Differentiable with respect to both ``array`` and ``points_xyz``.
    """
    squeeze = array.ndim == 3
    if squeeze:
        array = array[None]
    if array.ndim != 4:
        raise ValueError(f"array must be [D,H,W] or [C,D,H,W], got {tuple(array.shape)}")
    norm = world_to_normalized(points_xyz, grid)
    flat = norm.reshape(1, 1, 1, -1, 3)
    sampled = F.grid_sample(array[None], flat, mode=mode, padding_mode=padding_mode, align_corners=True)
    out = sampled[0, :, 0, 0, :].T.reshape(*points_xyz.shape[:-1], array.shape[0])
    return out[..., 0] if squeeze else out


def frame_pixel_centers_world_torch(
    poses: Tensor, shape_hw: tuple[int, int], spacing_rc: tuple[float, float]
) -> Tensor:
    """World coordinates ``[N, H, W, 3]`` of pixel centres for poses ``[N, 4, 4]`` (differentiable)."""
    h, w = shape_hw
    rows = torch.arange(h, device=poses.device, dtype=poses.dtype) * spacing_rc[0]
    cols = torch.arange(w, device=poses.device, dtype=poses.dtype) * spacing_rc[1]
    yy, xx = torch.meshgrid(rows, cols, indexing="ij")
    plane = torch.stack([xx, yy, torch.zeros_like(xx)], dim=-1)  # [H, W, 3]
    rot = poses[:, None, None, :3, :3]
    trans = poses[:, None, None, :3, 3]
    return torch.einsum("nhwij,hwj->nhwi", rot.expand(-1, h, w, -1, -1), plane) + trans


def skew(w: Tensor) -> Tensor:
    """Skew-symmetric matrices ``[..., 3, 3]`` of vectors ``[..., 3]``."""
    zeros = torch.zeros_like(w[..., 0])
    return torch.stack(
        [
            torch.stack([zeros, -w[..., 2], w[..., 1]], dim=-1),
            torch.stack([w[..., 2], zeros, -w[..., 0]], dim=-1),
            torch.stack([-w[..., 1], w[..., 0], zeros], dim=-1),
        ],
        dim=-2,
    )


def so3_exp(w: Tensor, eps: float = 1e-6) -> Tensor:
    """Rodrigues exponential map ``[..., 3]`` -> rotation matrices ``[..., 3, 3]`` (small-angle safe)."""
    theta = torch.linalg.norm(w, dim=-1, keepdim=True)[..., None]  # [..., 1, 1]
    k = skew(w)
    k2 = k @ k
    small = theta < eps
    theta_safe = torch.where(small, torch.ones_like(theta), theta)
    a = torch.where(small, 1.0 - theta**2 / 6.0, torch.sin(theta_safe) / theta_safe)
    b = torch.where(small, 0.5 - theta**2 / 24.0, (1.0 - torch.cos(theta_safe)) / theta_safe**2)
    eye = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(k)
    return eye + a * k + b * k2


def se3_exp(xi: Tensor, eps: float = 1e-6) -> Tensor:
    """SE(3) exponential map: twists ``[..., 6]`` (``[v, w]``) -> ``4x4`` transforms."""
    v, w = xi[..., :3], xi[..., 3:]
    theta = torch.linalg.norm(w, dim=-1, keepdim=True)[..., None]
    k = skew(w)
    k2 = k @ k
    small = theta < eps
    theta_safe = torch.where(small, torch.ones_like(theta), theta)
    b = torch.where(small, 0.5 - theta**2 / 24.0, (1.0 - torch.cos(theta_safe)) / theta_safe**2)
    c = torch.where(small, 1.0 / 6.0 - theta**2 / 120.0, (theta_safe - torch.sin(theta_safe)) / theta_safe**3)
    eye = torch.eye(3, device=xi.device, dtype=xi.dtype).expand_as(k)
    rot = so3_exp(w, eps)
    v_mat = eye + b * k + c * k2
    trans = (v_mat @ v[..., None])[..., 0]
    out = torch.zeros(*xi.shape[:-1], 4, 4, device=xi.device, dtype=xi.dtype)
    out[..., :3, :3] = rot
    out[..., :3, 3] = trans
    out[..., 3, 3] = 1.0
    return out


def apply_delta_pose(poses: Tensor, xi: Tensor) -> Tensor:
    """Left-multiply poses ``[N, 4, 4]`` by the SE(3) exponential of twists ``[N, 6]``."""
    return se3_exp(xi) @ poses
