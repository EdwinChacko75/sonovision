"""One reconstruction problem: training frames in, test planes to predict.

Every method receives the same Problem, so comparisons are fair: same frames, same poses,
same query pixels. Methods never see the test images.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bench.data import Sweep


@dataclass
class Problem:
    train_images: np.ndarray  # (n_train, H, W) in [0, 1]
    train_poses: np.ndarray  # (n_train, 4, 4)
    train_world: np.ndarray  # (n_train, H, W, 3) mm
    test_poses: np.ndarray  # (n_test, 4, 4)
    test_world: np.ndarray  # (n_test, H, W, 3) mm
    downsample: int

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
    return Problem(
        train_images=train.images[train_idx],
        train_poses=train.poses[train_idx],
        train_world=train.world[train_idx],
        test_poses=test.poses[test_idx],
        test_world=test.world[test_idx],
        downsample=downsample,
    )
