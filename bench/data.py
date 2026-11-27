"""Load an UltraNeRF-Studio simulated sweep and place every pixel in world coordinates (mm).

Geometry follows UltraNeRF-Studio's linear-probe convention (config_base_nerf.txt and
get_rays_us_linear): 80 mm lateral width, 139 mm depth, probe plane is local z = 0.
This is the same math as experiments/legacy/coverage_study.py.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROBE_WIDTH_MM = 80.0
PROBE_DEPTH_MM = 139.0
ORIGINAL_HW = (512, 256)  # rows (depth) x columns (lateral) of the bundled simulated frames


@dataclass
class Sweep:
    name: str
    images: np.ndarray  # (N, H, W) float32 in [0, 1]
    poses: np.ndarray  # (N, 4, 4) probe-to-world
    world: np.ndarray  # (N, H, W, 3) pixel centres in mm
    hashes: dict[str, str]

    @property
    def n_frames(self) -> int:
        return self.images.shape[0]


def _block_mean(a: np.ndarray, factor: int) -> np.ndarray:
    """Average non-overlapping factor x factor blocks over the last two axes."""
    n, h, w = a.shape
    return a.reshape(n, h // factor, factor, w // factor, factor).mean((2, 4))


def load_sweep(root: str | Path, name: str = "l2", downsample: int = 4) -> Sweep:
    folder = Path(root) / "data" / "synthetic_testing" / name
    raw = np.load(folder / "images.npy")
    poses = np.load(folder / "poses.npy")
    n, h, w = raw.shape
    if (h, w) != ORIGINAL_HW:
        raise ValueError(f"expected frames of {ORIGINAL_HW}, got {(h, w)}")

    images = _block_mean(raw.astype(np.float32), downsample) / 255.0

    # Pixel centres of the original renderer, then averaged over each block.
    lateral = (np.arange(w) - w / 2) * PROBE_WIDTH_MM / w
    depth = np.linspace(0, PROBE_DEPTH_MM, h)
    lateral = lateral.reshape(w // downsample, downsample).mean(1)
    depth = depth.reshape(h // downsample, downsample).mean(1)
    dd, xx = np.meshgrid(depth, lateral, indexing="ij")
    local = np.stack([xx, dd, np.zeros_like(xx)], -1)  # (H', W', 3) in probe frame

    world = np.einsum("nij,hwj->nhwi", poses[:, :3, :3], local) + poses[:, None, None, :3, 3]

    hashes = {f: hashlib.sha256((folder / f).read_bytes()).hexdigest() for f in ("images.npy", "poses.npy")}
    return Sweep(name=name, images=images, poses=poses, world=world, hashes=hashes)


def pose_audit(poses: np.ndarray) -> dict:
    """Sanity checks on the rotation part of the poses (they should be orthonormal)."""
    r = poses[:, :3, :3]
    return {
        "finite": bool(np.isfinite(poses).all()),
        "max_orthogonality_error": float(np.abs(r.transpose(0, 2, 1) @ r - np.eye(3)).max()),
        "determinant_range": [float(np.linalg.det(r).min()), float(np.linalg.det(r).max())],
        "translation_min_mm": poses[:, :3, 3].min(0).tolist(),
        "translation_max_mm": poses[:, :3, 3].max(0).tolist(),
    }
