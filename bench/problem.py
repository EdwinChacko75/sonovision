"""One reconstruction problem: training frames in, test planes to predict.

Every method receives the same Problem, so comparisons are fair: same frames, same poses,
same query pixels. Methods never see the test images (or test masks).

Poses are kept in two conventions:
  *_world      pixel centres in world mm (used by point-based methods)
  team_*_poses poses in the team repo convention, pixel (r, c) at plane (c*sc, r*sr, 0),
               used by the team's compounding. `spacing_rc` goes with them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bench.data import Sweep


@dataclass
class Problem:
    train_images: np.ndarray  # (n_train, H, W) in [0, 1]
    train_world: np.ndarray  # (n_train, H, W, 3) mm
    test_world: np.ndarray  # (n_test, H, W, 3) mm
    team_train_poses: np.ndarray  # (n_train, 4, 4)
    team_test_poses: np.ndarray  # (n_test, 4, 4)
    spacing_rc: tuple[float, float]
    train_masks: np.ndarray | None = None  # (n_train, H, W) int labels, if the dataset has them

    @property
    def shape_hw(self) -> tuple[int, int]:
        return self.train_images.shape[1:]

    @property
    def n_test(self) -> int:
        return self.test_world.shape[0]

    @property
    def train_xyz(self) -> np.ndarray:
        return self.train_world.reshape(-1, 3)

    @property
    def train_val(self) -> np.ndarray:
        return self.train_images.ravel()

    @property
    def query_xyz(self) -> np.ndarray:
        return self.test_world.reshape(-1, 3)


def make_problem(train: Sweep, train_idx, test: Sweep, test_idx, downsample: int) -> Problem:
    """UltraNeRF-Studio sweeps (bench.data.Sweep)."""
    from bench.methods.team_compounding import plane_geometry, shifted_poses

    spacing, _ = plane_geometry(downsample)
    return Problem(
        train_images=train.images[train_idx],
        train_world=train.world[train_idx],
        test_world=test.world[test_idx],
        team_train_poses=shifted_poses(train.poses[train_idx], downsample),
        team_test_poses=shifted_poses(test.poses[test_idx], downsample),
        spacing_rc=spacing,
    )


def make_team_problem(sweep, train_idx, test_idx) -> Problem:
    """Any dataset already in the team format (sonovision.data.types.Sweep), e.g. SegThy."""
    from sonovision.geometry.transforms import frame_pixel_centers_world

    def world(idx):
        return np.stack([frame_pixel_centers_world(sweep.poses[i], sweep.frame_shape_hw, sweep.spacing_rc) for i in idx])

    return Problem(
        train_images=sweep.images[train_idx],
        train_world=world(train_idx),
        test_world=world(test_idx),
        team_train_poses=sweep.poses[train_idx],
        team_test_poses=sweep.poses[test_idx],
        spacing_rc=tuple(sweep.spacing_rc),
        train_masks=None if sweep.masks is None else sweep.masks[train_idx],
    )
