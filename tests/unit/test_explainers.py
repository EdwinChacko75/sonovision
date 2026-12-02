"""Explainer figures: their numbers must come from, and agree with, the evaluation code."""

import numpy as np
import pytest

from sonovision.data.types import Sweep
from sonovision.eval.metrics import dice, surface_distances
from sonovision.geometry.transforms import make_pose
from sonovision.viz import explainers


@pytest.fixture(scope="module")
def coarse_kidney():
    return explainers.toy_kidney(spacing_mm=1.5)


def test_toy_kidney_is_kidney_sized_with_a_notch(coarse_kidney):
    ref, grid = coarse_kidney.reference, coarse_kidney.grid
    z, _, x = np.nonzero(ref)
    s = grid.spacing_xyz[0]
    assert 100 < (z.max() - z.min() + 1) * s < 120  # long axis
    assert 50 < (x.max() - x.min() + 1) * s < 70
    # The medial notch: the centre row is empty at the notch but filled on the lateral side.
    zc = round(-grid.origin_xyz[2] / s)
    yc = round(-grid.origin_xyz[1] / s)
    row = ref[zc, yc]
    assert row[round((-20 - grid.origin_xyz[0]) / s)]
    assert not row[round((25 - grid.origin_xyz[0]) / s)]
    assert np.all((coarse_kidney.signed_distance_mm > 0) == ref)


def test_surface_breakdown_reproduces_metric_definitions(coarse_kidney):
    prediction = explainers.plausible_prediction(coarse_kidney, seed=3)
    breakdown = explainers.surface_breakdown(prediction, coarse_kidney.reference, coarse_kidney.grid)
    official = {m.name: m.value for m in surface_distances(prediction, coarse_kidney.reference, coarse_kidney.grid)}
    assert breakdown.mssd_mm == pytest.approx(official["mssd_mm"])
    assert breakdown.hd95_mm == pytest.approx(official["hd95_mm"])
    assert breakdown.prediction_to_reference.size == int(breakdown.prediction_surface.sum())


def test_score_masks_counts_add_up_to_dice(coarse_kidney):
    prediction = explainers.plausible_prediction(coarse_kidney)
    scores = explainers.score_masks(prediction, coarse_kidney.reference, coarse_kidney.grid)
    expected = 2 * scores.true_positive / (2 * scores.true_positive + scores.false_negative + scores.false_positive)
    assert scores.dice == pytest.approx(expected)
    assert scores.dice == pytest.approx(dice(prediction, coarse_kidney.reference).value)


def test_same_dice_cases_share_dice_but_not_hd95(coarse_kidney):
    cases = explainers.same_dice_cases(coarse_kidney)
    scores = {k: explainers.score_masks(m, coarse_kidney.reference, coarse_kidney.grid) for k, m in cases.items()}
    dices = [s.dice for s in scores.values()]
    assert max(dices) - min(dices) < 0.03
    assert scores["blob"].hd95_mm > 5 * scores["inset"].hd95_mm


def _frames(z_positions, shape=(6, 5), spacing=(0.5, 0.5), sweep="0"):
    poses = np.stack([make_pose(np.eye(3), np.array([0.0, 0.0, z])) for z in z_positions])
    return Sweep(np.zeros((len(poses), *shape), np.float32), poses, spacing, "s", sweep_ids=[sweep] * len(poses))


def test_distance_to_inputs_between_parallel_planes():
    fitting = _frames([0.0, 2.0])
    middle = _frames([1.0, 0.0])
    distance = explainers.distance_to_inputs_mm(fitting, middle)
    assert distance.shape == (2, 6, 5)
    assert np.allclose(distance[0], 1.0)
    assert np.allclose(distance[1], 0.0)


def test_block_holdout_is_contiguous_per_sweep_and_keeps_inputs():
    ids = ["a"] * 40 + ["b"] * 20
    chosen = explainers.block_holdout_indices(ids, sizes=(3, 5), centres=(0.25, 0.75))
    a, b = chosen[chosen < 40], chosen[chosen >= 40] - 40
    assert len(a) == 8 and len(b) == 8
    for block in (a, b):
        runs = np.split(block, np.flatnonzero(np.diff(block) != 1) + 1)
        assert sorted(len(r) for r in runs) == [3, 5]
    with pytest.raises(ValueError, match="does not fit"):
        explainers.block_holdout_indices(["a"] * 4, sizes=(5,), centres=(0.5,))


def test_protocol_is_read_from_the_locked_configs():
    protocol = explainers.load_protocol()
    assert [s.kind for s in protocol.sweeps] == ["linear", "linear", "fan"]
    assert protocol.frame.shape_hw == (160, 128)
    assert protocol.frame.spacing_rc == (0.6, 0.6)
    assert protocol.withheld_fraction == pytest.approx(0.1)
    assert protocol.compounding["grid_spacing_xyz"] == (1.0, 1.0, 1.0)


def test_metric_figures_render(tmp_path, coarse_kidney):
    pytest.importorskip("matplotlib")
    prediction = explainers.plausible_prediction(coarse_kidney)
    record = explainers.figure_dice(coarse_kidney, prediction, tmp_path)
    assert (tmp_path / "m1_dice.png").stat().st_size > 10_000
    assert 0 < record["dice"] < 1
    gain = explainers.figure_empty_pixels(tmp_path)["gain_db_at"]
    assert gain["0.5"] == pytest.approx(10 * np.log10(2))


def test_hd95_ignores_a_sparse_outlier_but_the_maximum_does_not(coarse_kidney):
    reference = coarse_kidney.reference
    stray = reference.copy()
    stray[0, 0, 0] = True  # one voxel far from the kidney
    assert not reference[0, 0, 0]
    breakdown = explainers.surface_breakdown(stray, reference, coarse_kidney.grid)
    assert breakdown.hd95_mm == pytest.approx(0.0)
    assert breakdown.max_mm > 20.0
    assert 0 < explainers.island_boundary_share(stray, breakdown) < 0.05


def test_same_dice_island_is_large_enough_for_hd95(coarse_kidney):
    blob = explainers.same_dice_cases(coarse_kidney)["blob"]
    breakdown = explainers.surface_breakdown(blob, coarse_kidney.reference, coarse_kidney.grid)
    assert explainers.island_boundary_share(blob, breakdown) > 0.05
    assert breakdown.max_mm > breakdown.hd95_mm


def test_rendered_reach_is_the_farthest_nonzero_pixel():
    from types import SimpleNamespace

    distance = np.array([[[0.5, 2.0, 4.4, 6.0]]])
    nonzero = np.array([[[True, True, True, False]]])
    study = SimpleNamespace(conditions={"a": SimpleNamespace(distance_mm=distance, rendered_nonzero=nonzero)})
    assert explainers.rendered_reach_mm(study) == pytest.approx(4.4)
