"""2.5D neighbours: within one sweep, in the given order, edges replicated, gaps as at inference."""

from dataclasses import replace

import numpy as np
import pytest

from conftest import VIEWER_SUBJECT  # noqa: F401 - conftest puts tests/ on the path
from sonovision.data.datasets.synthetic import SyntheticSweepDataset
from sonovision.seg.frame_models.neighbours import (
    gapped_neighbours,
    neighbour_indices,
    stack_neighbours,
    sweep_groups,
    sweep_neighbour_stack,
)


def test_neighbours_never_cross_a_sweep_and_replicate_edges():
    sweep_ids = ["a", "a", "a", "b", "b", "a"]  # the last frame continues sweep a
    groups = sweep_groups(sweep_ids, 6)
    assert [g.tolist() for g in groups] == [[0, 1, 2, 5], [3, 4]]
    indices = neighbour_indices(sweep_ids, 6)
    assert indices.tolist() == [[0, 0, 1], [0, 1, 2], [1, 2, 5], [3, 3, 4], [3, 4, 4], [2, 5, 5]]
    images = np.arange(6, dtype=np.float32)[:, None, None] * np.ones((1, 2, 3), np.float32)
    stack = stack_neighbours(images, sweep_ids)
    assert stack.shape == (6, 3, 2, 3)
    assert stack[2, :, 0, 0].tolist() == [1.0, 2.0, 5.0] and stack[3, :, 0, 0].tolist() == [3.0, 3.0, 4.0]
    assert neighbour_indices(None, 3).tolist() == [[0, 0, 1], [0, 1, 2], [1, 2, 2]]
    with pytest.raises(ValueError):
        sweep_groups(["a"], 2)


def test_withheld_frames_leave_gaps_that_the_given_sweep_decides():
    # Inference stacks the frames it is given: with frame 2 withheld, frame 1's next neighbour is frame 3.
    sweep_ids = ["a"] * 5
    kept = [0, 1, 3, 4]
    images = np.arange(5, dtype=np.float32)[:, None, None] * np.ones((1, 2, 2), np.float32)
    stack = stack_neighbours(images[kept], [sweep_ids[i] for i in kept])
    assert stack[1, :, 0, 0].tolist() == [0.0, 1.0, 3.0]


def test_gapped_neighbours_follow_the_drop_rate_and_stay_in_the_sweep():
    rng = np.random.default_rng(0)
    draws = [gapped_neighbours(50, 100, rng, 0.1) for _ in range(4000)]
    before = np.array([50 - b for b, _ in draws])
    assert before.min() >= 1 and 0.87 < np.mean(before == 1) < 0.93 and 0.06 < np.mean(before == 2) < 0.12
    assert gapped_neighbours(0, 4, rng, 0.1)[0] == 0 and gapped_neighbours(3, 4, rng, 0.1)[1] == 3
    assert gapped_neighbours(2, 5, rng, 0.0) == (1, 3)
    with pytest.raises(ValueError):
        gapped_neighbours(5, 5, rng, 0.1)


def test_sweep_stack_takes_images_only():
    case = SyntheticSweepDataset(
        n_subjects=1,
        base_seed=1,
        phantom={"shape_zyx": (16, 16, 16), "organ_radii_mm": (5, 5, 5)},
        frames={"shape_hw": (18, 14), "spacing_rc": (1, 1), "probe_offset_mm": 2},
        sweeps=[{"n_frames": 4, "extent_mm": 10}, {"n_frames": 3, "extent_mm": 10, "azimuth_deg": 90.0}],
    ).load("synthetic_000001")
    with pytest.raises(ValueError, match="C3"):
        sweep_neighbour_stack(case.sweep)
    sweep = replace(case.sweep, masks=None, labels=None, metadata={})
    stack = sweep_neighbour_stack(sweep)
    assert stack.shape == (7, 3, 18, 14)
    np.testing.assert_array_equal(stack[:, 1], sweep.images)
    np.testing.assert_array_equal(stack[3, 2], sweep.images[3])  # last frame of the first sweep replicates
    np.testing.assert_array_equal(stack[4, 0], sweep.images[4])  # first frame of the second sweep replicates
