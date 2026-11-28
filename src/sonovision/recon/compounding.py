"""Known-pose, forward-splatting ultrasound compounding baseline.

Each input pixel contributes to voxel centres on the requested physical grid. Nearest
compounding uses one voxel (half ties towards increasing indices). The other modes use a
sphere of ``kernel_radius_mm`` around each pixel centre: bounded inverse-distance weights,
or a Gaussian truncated at that radius. Distances are Euclidean millimetres, including for
rotated, anisotropic grids. This is a simplified conventional baseline; it does not reproduce
UltraGauss, Ultra-NeRF or a validated clinical compounding package.
"""

from __future__ import annotations

from itertools import product
from typing import Any, Literal

import numpy as np
from scipy.ndimage import convolve

from sonovision.data.types import Sweep, Volume, VolumeGrid
from sonovision.geometry.transforms import frame_pixel_centers_world, grid_from_sweep
from sonovision.recon.base import IntegrationStatus, MethodInfo, ReconstructionResult, Reconstructor

CompoundingMethod = Literal["nearest", "distance_weighted", "gaussian"]


class CompoundingReconstructor(Reconstructor):
    """Normalize accumulated pixel intensities by their explicit kernel weights.

    Unobserved voxels are zero unless optional local hole filling is enabled. Filling uses
    an unweighted mean over available neighbours in a spherical *voxel-index* neighbourhood;
    each pass uses the previous pass's support. It can extrapolate the observed boundary by
    at most ``hole_fill_radius_vox * hole_fill_passes`` index units. Filled samples never gain
    observational weight. Disable filling for quantitative observed-support experiments.

    Work is processed one frame at a time and one offset/chunk at a time; no dense
    pixels-by-neighbours array is allocated. Inputs and final poses are not modified.
    """

    info = MethodInfo(
        name="compounding",
        status=IntegrationStatus.SIMPLIFIED,
        reference="Conventional known-pose forward-splatting compounding baseline",
        notes="Pixel-centre kernels with optional local hole filling; no paper reproduction or clinical validation.",
    )
    CACHE_REVISION = 1

    def __init__(
        self,
        grid_spacing_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0),
        grid_margin_mm: float = 2.0,
        method: CompoundingMethod = "distance_weighted",
        kernel_radius_mm: float = 1.5,
        hole_fill_radius_vox: int = 2,
        hole_fill_passes: int = 1,
        gaussian_sigma_mm: float | None = None,
        distance_epsilon_mm: float = 1e-3,
        chunk_size: int = 65536,
        grid_spacing_cap_mm: float | None = None,
    ) -> None:
        """``grid_spacing_cap_mm`` (bench rule): grid = ``min(cap, pixel spacing)`` of each sweep, isotropic,
        instead of the fixed ``grid_spacing_xyz``; the benchmark used 1 mm so 0.48 mm SegThy frames got a
        0.48 mm grid and the 1.09 x 1.25 mm simulated frames kept 1 mm."""
        super().__init__(grid_spacing_xyz=grid_spacing_xyz, grid_margin_mm=grid_margin_mm)
        if grid_spacing_cap_mm is not None and (not np.isfinite(grid_spacing_cap_mm) or grid_spacing_cap_mm <= 0):
            raise ValueError("grid_spacing_cap_mm must be positive finite or null")
        self.grid_spacing_cap_mm = None if grid_spacing_cap_mm is None else float(grid_spacing_cap_mm)
        if method not in ("nearest", "distance_weighted", "gaussian"):
            raise ValueError(f"unknown compounding method {method!r}")
        if not np.isfinite(kernel_radius_mm) or kernel_radius_mm <= 0:
            raise ValueError("kernel_radius_mm must be positive finite")
        sigma = kernel_radius_mm / 3.0 if gaussian_sigma_mm is None else gaussian_sigma_mm
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("gaussian_sigma_mm must be positive finite")
        if not np.isfinite(distance_epsilon_mm) or distance_epsilon_mm <= 0:
            raise ValueError("distance_epsilon_mm must be positive finite")
        for name, value in (
            ("hole_fill_radius_vox", hole_fill_radius_vox),
            ("hole_fill_passes", hole_fill_passes),
            ("chunk_size", chunk_size),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < (1 if name == "chunk_size" else 0):
                raise ValueError(f"{name} must be {'positive' if name == 'chunk_size' else 'non-negative'} integer")
        self.method = method
        self.kernel_radius_mm = float(kernel_radius_mm)
        self.gaussian_sigma_mm = float(sigma)
        self.distance_epsilon_mm = float(distance_epsilon_mm)
        self.hole_fill_radius_vox = hole_fill_radius_vox
        self.hole_fill_passes = hole_fill_passes
        self.chunk_size = chunk_size

    def cache_params(self) -> dict[str, Any]:
        # Every constructor parameter: chunk_size changes the float accumulation order (ULPs), so it
        # must be part of the key even though the result is the same to tolerance.
        return {
            "grid_spacing_xyz": list(self.grid_spacing_xyz),
            "grid_spacing_cap_mm": self.grid_spacing_cap_mm,
            "grid_margin_mm": self.grid_margin_mm,
            "method": self.method,
            "kernel_radius_mm": self.kernel_radius_mm,
            "gaussian_sigma_mm": self.gaussian_sigma_mm,
            "distance_epsilon_mm": self.distance_epsilon_mm,
            "hole_fill_radius_vox": self.hole_fill_radius_vox,
            "hole_fill_passes": self.hole_fill_passes,
            "chunk_size": self.chunk_size,
        }

    def _offsets(self, grid: VolumeGrid) -> list[tuple[int, int, int]]:
        if self.method == "nearest":
            return [(0, 0, 0)]
        # Centres are rounded first; at most half a voxel separates that centre from a pixel.
        radii = np.ceil(self.kernel_radius_mm / np.asarray(grid.spacing_xyz) + 0.5).astype(int)
        return [(x, y, z) for x, y, z in product(*(range(-int(r), int(r) + 1) for r in radii))]

    def _accumulate(
        self,
        points_ijk: np.ndarray,
        intensities: np.ndarray,
        grid: VolumeGrid,
        offsets: list[tuple[int, int, int]],
        sums: np.ndarray,
        weights: np.ndarray,
    ) -> None:
        shape_xyz = np.asarray(grid.shape_xyz)
        # Exclude distant points before integer conversion, including extremely large poses.
        padding = 0.5 if self.method == "nearest" else self.kernel_radius_mm / np.asarray(grid.spacing_xyz)
        relevant = np.all((points_ijk >= -padding) & (points_ijk <= shape_xyz - 1 + padding), axis=1)
        points_ijk = points_ijk[relevant]
        intensities = intensities[relevant]
        if len(points_ijk) == 0:
            return
        centres = np.floor(points_ijk + 0.5).astype(np.int64)
        for offset in offsets:
            indices = centres + offset
            inside = np.all((indices >= 0) & (indices < shape_xyz), axis=1)
            if not inside.any():
                continue
            selected = indices[inside]
            values = intensities[inside]
            if self.method == "nearest":
                kernel = np.ones(len(selected), dtype=np.float64)
            else:
                delta_mm = (selected - points_ijk[inside]) * np.asarray(grid.spacing_xyz)
                distance = np.linalg.norm(delta_mm, axis=1)
                within = distance <= self.kernel_radius_mm + 1e-10
                selected, values, distance = selected[within], values[within], distance[within]
                if self.method == "distance_weighted":
                    kernel = 1.0 / np.maximum(distance, self.distance_epsilon_mm)
                else:
                    kernel = np.exp(-0.5 * (distance / self.gaussian_sigma_mm) ** 2)
            flat = (selected[:, 2] * grid.shape_xyz[1] + selected[:, 1]) * grid.shape_xyz[0] + selected[:, 0]
            # add.at handles multiple pixels mapping to the same voxel without dropping repeats.
            np.add.at(sums, flat, kernel * values)
            np.add.at(weights, flat, kernel)

    def _fill_holes(self, values: np.ndarray, coverage: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        support = coverage.copy()
        radius = self.hole_fill_radius_vox
        if radius == 0 or self.hole_fill_passes == 0:
            return values, support & ~coverage
        axis = np.arange(-radius, radius + 1)
        z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
        kernel = ((x * x + y * y + z * z) <= radius * radius).astype(np.float64)
        for _ in range(self.hole_fill_passes):
            counts = convolve(support.astype(np.float64), kernel, mode="constant", cval=0.0)
            fill = ~support & (counts > 0)
            if not fill.any():
                break
            totals = convolve(values, kernel, mode="constant", cval=0.0)
            values[fill] = totals[fill] / counts[fill]
            support[fill] = True
        return values, support & ~coverage

    def default_grid(self, sweep: Sweep) -> VolumeGrid:
        if self.grid_spacing_cap_mm is None:
            return super().default_grid(sweep)
        spacing = min(self.grid_spacing_cap_mm, float(min(sweep.spacing_rc)))
        return grid_from_sweep(sweep, (spacing, spacing, spacing), margin_mm=self.grid_margin_mm)

    def _fit(self, sweep: Sweep, grid: VolumeGrid) -> ReconstructionResult:
        sums = np.zeros(grid.n_voxels, dtype=np.float64)
        weights = np.zeros_like(sums)
        offsets = self._offsets(grid)
        for image, pose in zip(sweep.images, sweep.poses, strict=True):
            points = frame_pixel_centers_world(pose, sweep.frame_shape_hw, sweep.spacing_rc).reshape(-1, 3)
            values = image.reshape(-1)
            for start in range(0, len(points), self.chunk_size):
                stop = start + self.chunk_size
                ijk = grid.world_to_index(points[start:stop])
                self._accumulate(ijk, values[start:stop], grid, offsets, sums, weights)
        weights = weights.reshape(grid.shape_zyx)
        coverage = weights > 0
        values = np.divide(sums.reshape(grid.shape_zyx), weights, out=np.zeros(grid.shape_zyx), where=coverage)
        values, filled = self._fill_holes(values, coverage)
        final_coverage = coverage | filled
        params = {
            "method": self.method,
            "kernel_radius_mm": self.kernel_radius_mm,
            "gaussian_sigma_mm": self.gaussian_sigma_mm,
            "distance_epsilon_mm": self.distance_epsilon_mm,
            "hole_fill_radius_vox": self.hole_fill_radius_vox,
            "hole_fill_passes": self.hole_fill_passes,
        }
        return ReconstructionResult(
            volume=Volume(
                array=np.clip(values, 0.0, 1.0).astype(np.float32),
                grid=grid,
                metadata={"synthetic": bool(sweep.metadata.get("synthetic", False)), "compounding": params},
            ),
            method=self.info,
            fit_seconds=0.0,
            poses=sweep.poses.copy(),
            pose_source=sweep.pose_source,
            extras={
                **params,
                "weights": weights.astype(np.float32),
                "coverage_mask": coverage,
                "filled_mask": filled,
                "filled_coverage_mask": final_coverage,
                "coverage_fraction": float(coverage.mean()),
                "filled_fraction": float(filled.mean()),
                "filled_coverage_fraction": float(final_coverage.mean()),
                "n_frames": len(sweep),
                "synthetic": bool(sweep.metadata.get("synthetic", False)),
                "weight_units": "inverse_mm" if self.method == "distance_weighted" else "dimensionless",
            },
        )
