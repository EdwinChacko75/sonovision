"""Display comparisons: foreground errors like the scored Dice, nothing drawn where no reference exists."""

import base64

import numpy as np
import pytest

from sonovision.data.types import Volume, VolumeGrid
from sonovision.geometry.transforms import frame_pixel_centers_world, make_pose, resample_plane, rotation_matrix
from sonovision.viz.compare import (
    FALSE_NEGATIVE,
    FALSE_POSITIVE,
    OUTSIDE_REFERENCE,
    colorize,
    compare_intensity,
    compare_labels,
    draw_outline,
    frame_grid,
    grid_slice,
    outside_grid_voxels,
    panel_image,
    predicted_outline,
    reference_labels_on_grid,
    slice_spacing,
    upscale,
)


def _grid(shape=(6, 8, 10), origin=(0.0, 0.0, 0.0)):
    return VolumeGrid(shape, (1.0, 1.0, 1.0), origin)


def test_difference_is_signed_and_undefined_outside_the_reference():
    display = _grid()
    reference_grid = _grid(origin=(3.0, 0.0, 0.0))  # covers x >= 3 only
    reference = Volume(np.full(reference_grid.shape_zyx, 0.25, np.float32), reference_grid)
    reconstruction = Volume(np.full(display.shape_zyx, 0.75, np.float32), display)
    comparison = compare_intensity(reconstruction, reference)
    diff = comparison.difference(reconstruction)
    assert comparison.support[..., 3:].all() and not comparison.support[..., :3].any()
    np.testing.assert_allclose(diff[..., 3:], 0.5)
    assert np.isnan(diff[..., :3]).all()
    with pytest.raises(ValueError, match="display grid"):
        comparison.difference(Volume(np.zeros((2, 2, 2), np.float32), _grid((2, 2, 2))))


def test_label_errors_use_the_foreground_union_and_count_unshowable_expert_voxels():
    display = _grid()
    reference_grid = _grid((6, 8, 14), origin=(0.0, 0.0, 0.0))  # extends 4 voxels beyond display in x
    expert = np.zeros(reference_grid.shape_zyx, np.uint8)
    expert[1:5, 2:6, 2:6] = 1
    expert[2:4, 3:5, 3:5] = 2  # a second class inside the first: still foreground
    expert[1:3, 1:3, 11:13] = 3  # outside the display grid
    reference = Volume(expert, reference_grid, "label", {1: "organ", 2: "vessel", 3: "cyst"})
    predicted = np.zeros(display.shape_zyx, np.uint8)
    predicted[1:5, 2:6, 3:7] = 1  # shifted one voxel in +x
    comparison = compare_labels(Volume(predicted, display, "label", {1: "organ"}), reference)
    assert not (comparison.errors == 3).any()
    assert comparison.false_positive.sum() == 16 and comparison.false_negative.sum() == 16
    assert comparison.false_positive[1:5, 2:6, 6].all() and comparison.false_negative[1:5, 2:6, 2].all()
    # 48 shared voxels; 64 predicted, 64 expert on the grid, plus 8 expert voxels the grid cannot reach.
    assert comparison.dice == pytest.approx(2 * 48 / (64 + 64 + 8))
    assert comparison.outside_grid_reference_voxels == 8 == outside_grid_voxels(reference, display)
    assert comparison.outside_grid_reference_mm3 == pytest.approx(8.0)
    on_grid, support = reference_labels_on_grid(reference, display)
    assert support.all() and set(np.unique(on_grid.array)) == {0, 1, 2}


def test_expert_voxels_beyond_the_outermost_centres_count_as_unreachable():
    display = _grid()  # x centres 0 .. 9
    fine = VolumeGrid((1, 1, 2), (0.5, 0.5, 0.5), (8.75, 3.0, 3.0))  # x centres 8.75 and 9.25
    reference = Volume(np.ones(fine.shape_zyx, np.uint8), fine, "label", {1: "organ"})
    # 9.25 lies inside the outer voxel extent (9.5) but beyond the last centre (9), where the
    # scored Dice's resampling of the prediction is zero.
    assert outside_grid_voxels(reference, display) == 1
    predicted = Volume(np.zeros(display.shape_zyx, np.uint8), display, "label", {1: "organ"})
    assert compare_labels(predicted, reference, outside_voxels=7).outside_grid_reference_voxels == 7


def test_voxels_without_reference_support_are_marked_not_scored():
    display = _grid()
    reference_grid = _grid(origin=(5.0, 0.0, 0.0))
    reference = Volume(np.ones(reference_grid.shape_zyx, np.uint8), reference_grid, "label", {1: "organ"})
    predicted = Volume(np.ones(display.shape_zyx, np.uint8), display, "label", {1: "organ"})
    comparison = compare_labels(predicted, reference)
    assert (comparison.errors[..., :5] == OUTSIDE_REFERENCE).all()
    assert not (comparison.errors[..., 5:] == FALSE_POSITIVE).any()
    # Inside the overlap the prediction is exact; the expert's 240 voxels beyond the grid are missed,
    # as they are in the scored Dice.
    assert comparison.outside_grid_reference_voxels == 240
    assert comparison.dice == pytest.approx(2 * 240 / (240 + 240 + 240)) and FALSE_NEGATIVE == 2


def test_frame_grid_places_pixels_where_the_pose_says():
    pose = make_pose(rotation_matrix("z", 0.3) @ rotation_matrix("x", -0.4), (5.0, -2.0, 7.0))
    shape, spacing = (5, 7), (0.6, 0.8)
    grid = frame_grid(pose, shape, spacing)
    rows, cols = np.meshgrid(np.arange(5), np.arange(7), indexing="ij")
    ijk = np.stack([cols, rows, np.zeros_like(rows)], axis=-1).reshape(-1, 3)
    expected = frame_pixel_centers_world(pose, shape, spacing).reshape(-1, 3)
    np.testing.assert_allclose(grid.index_to_world(ijk), expected, atol=1e-9)


def test_predicted_outline_is_the_nearest_reslice():
    grid = _grid()
    labels = np.zeros(grid.shape_zyx, np.uint8)
    labels[:, 2:6, 3:8] = 1
    segmentation = Volume(labels, grid, "label", {1: "organ"})
    pose = make_pose(np.eye(3), (0.0, 0.0, 2.0))
    outline = predicted_outline(segmentation, pose, (8, 10), (1.0, 1.0))
    np.testing.assert_array_equal(outline, resample_plane(segmentation, pose, (8, 10), (1.0, 1.0), mode="nearest") > 0)
    assert outline.sum() == 20


def test_slices_follow_the_documented_axes():
    grid = VolumeGrid((4, 5, 6), (0.5, 1.0, 2.0))
    array = np.arange(4 * 5 * 6).reshape(4, 5, 6)
    assert grid_slice(array, 0, 1).shape == (4, 5) and slice_spacing(grid, 0) == (2.0, 1.0)
    assert grid_slice(array, 1, 1).shape == (4, 6) and slice_spacing(grid, 1) == (2.0, 0.5)
    assert grid_slice(array, 2, 1).shape == (5, 6) and slice_spacing(grid, 2) == (1.0, 0.5)
    np.testing.assert_array_equal(grid_slice(array, 2, 3), array[3])
    with pytest.raises(ValueError):
        grid_slice(array, 3, 0)


def test_images_colour_outline_and_encode():
    gray = colorize(np.array([[0.0, 1.0, np.nan]]), 0.0, 1.0)
    assert gray[0, 0].tolist() == [0, 0, 0] and gray[0, 1].tolist() == [255, 255, 255]
    assert gray[0, 2].tolist() == [48, 48, 48]
    assert colorize(np.array([[0.0]]), -1.0, 1.0, "diverging")[0, 0].tolist() == [236, 236, 236]
    with pytest.raises(ValueError):
        colorize(np.zeros((1, 1)), 1.0, 1.0)
    mask = np.zeros((5, 5), bool)
    mask[1:4, 1:4] = True
    outlined = draw_outline(np.zeros((5, 5, 3), np.uint8), mask, (255, 0, 0))
    assert outlined[2, 2].tolist() == [0, 0, 0] and outlined[1, 1].tolist() == [255, 0, 0]
    assert upscale(np.zeros((3, 4, 3), np.uint8), (2.0, 1.0), scale=2).shape == (12, 8, 3)
    iio = pytest.importorskip("imageio.v3")
    url = panel_image(np.zeros((3, 4)), vmin=0, vmax=1, outlines=[(np.ones((3, 4), bool), (0, 255, 0))])
    assert url.startswith("data:image/png;base64,")
    decoded = iio.imread(base64.b64decode(url.split(",", 1)[1]), extension=".png")
    assert decoded.shape == (6, 8, 3) and decoded[0, 0].tolist() == [0, 255, 0]


def test_frames_with_nearly_rigid_poses_are_placed_within_their_tolerance():
    pose = make_pose(rotation_matrix("z", 0.3), (5.0, -2.0, 7.0))
    pose[:3, :3] *= 1.004  # rigid only to ~0.01, as the UltraNeRF l2 sweep is admitted
    shape, spacing = (5, 7), (0.6, 0.8)
    grid = frame_grid(pose, shape, spacing)
    assert np.allclose(grid.direction.T @ grid.direction, np.eye(3))
    rows, cols = np.meshgrid(np.arange(5), np.arange(7), indexing="ij")
    ijk = np.stack([cols, rows, np.zeros_like(rows)], axis=-1).reshape(-1, 3)
    expected = frame_pixel_centers_world(pose, shape, spacing).reshape(-1, 3)
    reach = np.linalg.norm(expected - pose[:3, 3], axis=1).max()
    assert np.abs(grid.index_to_world(ijk) - expected).max() <= 0.01 * reach
