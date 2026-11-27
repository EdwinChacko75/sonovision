"""The team's compounding baseline (EdwinChacko75/sonovision, recon/compounding.py), used unchanged.

Edwin's frames put pixel (row, col) at plane point (col * sc, row * sr, 0). UltraNeRF-Studio's
downsampled frames put it at (x0 + col * sc, y0 + row * sr, 0). The two differ by a fixed shift,
so we fold that shift into each pose. The world position of every pixel is then identical,
and `check_alignment` asserts this before anything runs.

Volume -> test planes uses Edwin's `render_plane` (trilinear resampling, 0 outside the grid).
"""
from __future__ import annotations

import numpy as np

from bench.data import PROBE_DEPTH_MM, PROBE_WIDTH_MM, ORIGINAL_HW


def plane_geometry(downsample: int):
    """Pixel spacing (row, col) in mm and the plane offset (x0, y0) of pixel (0, 0)."""
    h, w = ORIGINAL_HW
    sc = PROBE_WIDTH_MM / w * downsample
    sr = PROBE_DEPTH_MM / (h - 1) * downsample
    x0 = ((downsample - 1) / 2 - w / 2) * PROBE_WIDTH_MM / w
    y0 = (downsample - 1) / 2 * PROBE_DEPTH_MM / (h - 1)
    return (sr, sc), (x0, y0)


def shifted_poses(poses: np.ndarray, downsample: int) -> np.ndarray:
    _, (x0, y0) = plane_geometry(downsample)
    t = np.eye(4)
    t[0, 3], t[1, 3] = x0, y0
    return poses @ t


def check_alignment(problem) -> None:
    from sonovision.geometry.transforms import frame_pixel_centers_world

    theirs = frame_pixel_centers_world(problem.team_train_poses[0], problem.shape_hw, problem.spacing_rc)
    err = np.abs(theirs - problem.train_world[0]).max()
    if err > 1e-6:
        raise RuntimeError(f"pixel geometry mismatch with team convention: {err} mm")


RIGID_ATOL = 0.02  # team default is 1e-4; UltraNeRF-Studio l2 rotations deviate by up to 0.010


def _relax_rigidity_check() -> None:
    """The team Sweep rejects poses whose rotations are not orthonormal within 1e-4.
    UltraNeRF-Studio's l2 poses deviate by up to 0.010, so we loosen only that tolerance
    instead of re-orthonormalising (which would move pixels by up to ~1 mm and make the
    comparison with the other methods unfair). Recorded in every result row."""
    import functools

    import sonovision.data.types as team_types

    if not getattr(team_types.validate_sweep, "_relaxed", False):
        relaxed = functools.partial(team_types.validate_sweep, rigid_atol=RIGID_ATOL)
        relaxed._relaxed = True
        team_types.validate_sweep = relaxed


def fit_predict(problem, seed: int = 0, kernel: str = "gaussian", kernel_radius_mm: float = 1.5,
                grid_spacing_mm: float | None = None, **_):
    # Default grid: 1 mm, or the pixel size if finer (SegThy 0.48 mm). UltraNeRF stays at 1 mm as in E1.
    if grid_spacing_mm is None:
        grid_spacing_mm = min(1.0, float(min(problem.spacing_rc)))
    _relax_rigidity_check()
    from sonovision.data.types import Sweep as TeamSweep
    from sonovision.recon.compounding import CompoundingReconstructor

    check_alignment(problem)
    spacing = problem.spacing_rc
    sweep = TeamSweep(
        images=problem.train_images.astype(np.float32),
        poses=problem.team_train_poses,
        spacing_rc=spacing,
        subject_id="bench_problem",
        pose_source="simulated",
        metadata={"synthetic": True},
    )
    recon = CompoundingReconstructor(
        grid_spacing_xyz=(grid_spacing_mm,) * 3, method=kernel, kernel_radius_mm=kernel_radius_mm,
    )
    result = recon.fit(sweep)
    pred = np.stack([result.render_plane(p, problem.shape_hw, spacing) for p in problem.team_test_poses])
    return pred, {
        "fit_seconds": result.fit_seconds,
        "kernel": kernel, "kernel_radius_mm": kernel_radius_mm, "grid_spacing_mm": grid_spacing_mm,
        "team_rigid_atol_used": RIGID_ATOL,
        "coverage_fraction": result.extras["coverage_fraction"],
        "filled_fraction": result.extras["filled_fraction"],
    }
