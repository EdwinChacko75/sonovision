"""Physical boundaries remain sampled after floating-point world/index roundtrips."""

import numpy as np
import pytest

from sonovision.data.types import Volume, VolumeGrid
from sonovision.geometry.transforms import (
    make_pose,
    resample_plane,
    rotation_matrix,
    sample_volume_at_world_points,
)


@pytest.mark.parametrize("axis", ["x", "y", "z"])
@pytest.mark.parametrize("kind", ["intensity", "label"])
def test_sampling_every_voxel_centre_preserves_rotated_grid_boundaries(axis, kind):
    grid = VolumeGrid((4, 5, 6), (1.3, 2.4, 3.2), (4.1, -3.8, 20.3), rotation_matrix(axis, 0.71))
    array = np.linspace(0.2, 1, grid.n_voxels, dtype=np.float32).reshape(grid.shape_zyx)
    if kind == "label":
        array = (1 + np.arange(grid.n_voxels).reshape(grid.shape_zyx) % 3).astype(np.uint8)
    volume = Volume(array, grid, kind)
    sampled = sample_volume_at_world_points(volume, grid.voxel_centers_world())
    assert np.allclose(sampled, array, atol=1e-7)


def test_boundary_tolerance_does_not_clamp_physically_outside_samples():
    grid = VolumeGrid((3, 4, 5), (1.3, 2.4, 3.2), (4.1, -3.8, 20.3), rotation_matrix("z", 0.71))
    volume = Volume(np.ones(grid.shape_zyx, np.float32), grid)
    ijk = np.array([[-1e-5, 1, 1], [4 + 1e-5, 1, 1], [1, -1e-5, 1], [1, 1, 2 + 1e-5]])
    sampled = sample_volume_at_world_points(volume, grid.index_to_world(ijk), fill_value=-1)
    assert np.array_equal(sampled, [-1, -1, -1, -1])


def test_resampling_frame_on_rotated_volume_boundary_retains_full_plane():
    grid = VolumeGrid((3, 4, 5), (1.3, 2.4, 3.2), (4.1, -3.8, 20.3), rotation_matrix("y", 0.71))
    array = np.linspace(0.2, 1, grid.n_voxels, dtype=np.float32).reshape(grid.shape_zyx)
    volume = Volume(array, grid)
    pose = make_pose(grid.direction, grid.index_to_world(np.array([0, 0, 2])))
    image = resample_plane(volume, pose, (4, 5), (2.4, 1.3))
    assert np.allclose(image, array[2], atol=1e-7)
