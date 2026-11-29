"""Spatial baseline: inverse-squared-distance weighting over the k nearest training pixels.

Ported numerically unchanged from Tanish's benchmark (``bench/methods/idw.py``; defaults from the ``idw`` and
``nearest`` entries of ``bench/run.py``). Every pixel centre of every fitting frame is a training point in world
millimetres. A query point takes the inverse-squared-distance weighted mean of the intensities of its ``k``
nearest training points (distances floored at 1e-6 mm); ``k=1`` is the nearest-neighbour baseline.

Planes are rendered by querying the pixel centres directly, exactly as the benchmark harness did, so
withheld-plane scores match it. The volume is the same estimator evaluated at the voxel centres of the grid.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree

from sonovision.data.types import Sweep, Volume, VolumeGrid
from sonovision.geometry.transforms import frame_pixel_centers_world
from sonovision.recon.base import IntegrationStatus, MethodInfo, ReconstructionResult, Reconstructor

DISTANCE_FLOOR_MM = 1e-6
"""Floor applied to neighbour distances before inverse-squared weighting (benchmark value)."""


def positive_int(name: str, value: object, minimum: int = 1) -> int:
    """Validate an integer hyperparameter (``bool`` is rejected) and return it."""
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def query_workers(name: str, value: object) -> int:
    """Validate a cKDTree ``workers`` setting (a positive integer, or -1 for every core) and return it."""
    if not isinstance(value, int) or isinstance(value, bool) or (value < 1 and value != -1):
        raise ValueError(f"{name} must be a positive integer or -1 (every core), got {value!r}")
    return value


def training_points(sweep: Sweep) -> tuple[np.ndarray, np.ndarray]:
    """World-mm pixel centres ``[N, 3]`` and intensities ``[N]`` of every pixel of every frame of ``sweep``.

    Frame-major, row-major within a frame: the layout of ``bench.problem.Problem.train_xyz`` / ``train_val``.
    Intensities keep the sweep's dtype (float32), as the benchmark did.
    """
    xyz = np.stack([frame_pixel_centers_world(pose, sweep.frame_shape_hw, sweep.spacing_rc) for pose in sweep.poses])
    return xyz.reshape(-1, 3), sweep.images.reshape(-1)


def predict(
    tree: cKDTree, train_val: np.ndarray, query_xyz: np.ndarray, k: int = 4, workers: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """``(predictions, distance to the nearest training sample in mm)`` for each query point.

    ``bench.methods.idw.predict`` with the KD-tree built once by the caller instead of per call.
    """
    d, ix = tree.query(query_xyz, k=k, workers=workers)
    if k == 1:  # cKDTree returns 1-D arrays for k=1
        d, ix = d[:, None], ix[:, None]
    w = 1.0 / np.maximum(d, DISTANCE_FLOOR_MM) ** 2
    pred = (train_val[ix] * w).sum(1) / w.sum(1)
    return pred, d[:, 0]


class IDWReconstructor(Reconstructor):
    """k-nearest-neighbour inverse-squared-distance interpolation of training pixel centres.

    ``k=1`` reproduces the benchmark's ``nearest`` method; the instance then reports its
    :attr:`info` name as ``"nearest"`` so result tables match the published rows.
    """

    info = MethodInfo(
        name="idw",
        status=IntegrationStatus.SIMPLIFIED,
        reference="Spatial baseline: inverse-squared-distance weighting over the k nearest training pixels "
        "(Tanish's benchmark, bench/methods/idw.py)",
        notes="cKDTree over every training pixel centre; weights 1/max(d, 1e-6 mm)^2 over the k nearest "
        "neighbours; k=1 is the 'nearest' baseline. No support limit and no physics: unobserved regions "
        "extrapolate from the closest frames.",
    )

    def __init__(
        self,
        grid_spacing_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0),
        grid_margin_mm: float = 2.0,
        k: int = 4,
        workers: int = 4,
    ) -> None:
        super().__init__(grid_spacing_xyz=grid_spacing_xyz, grid_margin_mm=grid_margin_mm)
        self.k = positive_int("k", k)
        self.workers = query_workers("workers", workers)
        if self.k == 1:
            self.info = replace(self.info, name="nearest")

    def _fit(self, sweep: Sweep, grid: VolumeGrid) -> ReconstructionResult:
        train_xyz, train_val = training_points(sweep)
        if self.k > len(train_xyz):
            raise ValueError(f"k={self.k} exceeds the {len(train_xyz)} training points")
        k, workers = self.k, self.workers
        start = time.perf_counter()
        tree = cKDTree(train_xyz)
        build_seconds = time.perf_counter() - start

        def evaluate(points_xyz: np.ndarray) -> np.ndarray:
            return predict(tree, train_val, points_xyz.reshape(-1, 3), k, workers)[0]

        def render(pose: np.ndarray, shape_hw: tuple[int, int], spacing_rc: tuple[float, float]) -> np.ndarray:
            return evaluate(frame_pixel_centers_world(pose, shape_hw, spacing_rc)).reshape(shape_hw).astype(np.float32)

        def nearest_distance_mm(points_xyz: np.ndarray) -> np.ndarray:
            """Distance (mm) from each query point to its nearest training pixel centre."""
            return tree.query(np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3), k=1, workers=workers)[0]

        nearest: Callable[[np.ndarray], np.ndarray] = nearest_distance_mm
        values = evaluate(grid.voxel_centers_world()).reshape(grid.shape_zyx)
        clipped = int(((values < 0) | (values > 1)).sum())
        params = {"k": k, "workers": workers, "distance_floor_mm": DISTANCE_FLOOR_MM}
        synthetic = bool(sweep.metadata.get("synthetic", False))
        return ReconstructionResult(
            volume=Volume(
                array=np.clip(values, 0.0, 1.0).astype(np.float32),
                grid=grid,
                metadata={"method": self.info.to_dict(), "synthetic": synthetic, "hyperparameters": params},
            ),
            method=self.info,
            fit_seconds=0.0,
            poses=sweep.poses.copy(),
            pose_source=sweep.pose_source,
            plane_renderer=render,
            extras={
                **params,
                "device": "cpu",
                "n_training_points": len(train_xyz),
                "kd_tree_points": int(tree.n),
                "n_frames": len(sweep),
                "optimisation_seconds": build_seconds,
                "nearest_distance_mm": nearest,
                "volume_clipped_voxels": clipped,
                "synthetic": synthetic,
            },
        )
