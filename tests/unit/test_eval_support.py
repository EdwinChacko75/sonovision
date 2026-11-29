"""One observation footprint for every method: 3D common support and inside/beyond withheld frames."""

from dataclasses import replace

import numpy as np
import pytest

from sonovision.eval.metrics import psnr
from sonovision.eval.protocols import evaluate_withheld, split_withheld
from sonovision.eval.support import frame_support_fractions, observed_support, reusable_support
from sonovision.recon.compounding import CompoundingReconstructor
from sonovision.recon.idw import IDWReconstructor


def _fitting(case):
    fitting, withheld = split_withheld(case.sweep, 0.2, seed=3)
    model = replace(fitting, masks=None, labels=None, metadata={"synthetic": True})
    return model, withheld


def test_support_is_the_compounding_baseline_coverage_on_the_same_grid(tiny_case):
    model, _ = _fitting(tiny_case)
    baseline = CompoundingReconstructor(method="distance_weighted", kernel_radius_mm=1.5, grid_spacing_xyz=(1.6,) * 3)
    result = baseline.fit(model)
    support = observed_support(model, result.volume.grid, 1.5)
    assert support.dtype == bool and support.shape == result.volume.grid.shape_zyx
    assert np.array_equal(support, result.extras["coverage_mask"])
    assert 0 < support.mean() < 1
    # Reused only when it is the baseline footprint by construction.
    assert np.array_equal(reusable_support(baseline, result, 1.5), support)
    assert reusable_support(baseline, result, 2.0) is None
    nearest = CompoundingReconstructor(method="nearest", grid_spacing_xyz=(1.6,) * 3)
    assert reusable_support(nearest, nearest.fit(model), 1.5) is None
    idw = IDWReconstructor(grid_spacing_xyz=(1.6,) * 3)
    assert reusable_support(idw, idw.fit(model), 1.5) is None
    with pytest.raises(ValueError, match="kernel_radius_mm"):
        observed_support(model, result.volume.grid, 0.0)


def test_frame_support_fractions_split_fitted_from_unreached_and_empty_frames(tiny_case):
    model, _ = _fitting(tiny_case)
    grid = CompoundingReconstructor(grid_spacing_xyz=(1.6,) * 3).default_grid(model)
    support = observed_support(model, grid)
    frames = model.subset(np.arange(3))
    far = frames.poses.copy()
    far[1, :3, 3] += 500.0  # off the grid entirely
    images = frames.images.copy()
    images[2] = 0.0  # no field of view
    probe = replace(frames, poses=far, images=images)
    fractions = frame_support_fractions(probe, support, grid)
    assert fractions[0] == pytest.approx(1.0) and fractions[1] == 0.0 and np.isnan(fractions[2])
    with pytest.raises(ValueError, match="grid shape"):
        frame_support_fractions(probe, support[:-1], grid)


def test_withheld_scores_split_inside_and_beyond_and_add_in_organ_psnr(tiny_case):
    model, withheld = _fitting(tiny_case)
    result = CompoundingReconstructor(grid_spacing_xyz=(1.6,) * 3).fit(model)
    n = withheld.n_frames
    fractions = np.full(n, 1.0)
    fractions[0] = 0.5
    fractions[1] = np.nan
    metrics = {m.name: m for m in evaluate_withheld(result, withheld, None, support_fractions=fractions)}
    per_frame = [metrics[f"withheld/{i:04d}_{fid}/psnr"].value for i, fid in enumerate(withheld.frame_ids)]
    assert metrics["withheld_inside_count"].value == n - 2 and metrics["withheld_beyond_count"].value == 1
    assert metrics["withheld_beyond_psnr"].value == pytest.approx(per_frame[0])
    assert metrics["withheld_inside_psnr"].value == pytest.approx(np.mean(per_frame[2:]))
    assert f"withheld/0001_{withheld.frame_ids[1]}/support_fraction" not in metrics
    first = withheld.frame_ids[0]
    rendered = result.render_plane(withheld.poses[0], withheld.frame_shape_hw, withheld.spacing_rc)
    mask = withheld.masks[0] > 0
    if mask.any():
        expected = psnr(rendered, withheld.images[0], mask=mask).value
        assert metrics[f"withheld/0000_{first}/organ_psnr"].value == pytest.approx(expected)
    assert metrics["withheld_organ_psnr"].unit == "dB"
    with pytest.raises(ValueError, match="one value per withheld frame"):
        evaluate_withheld(result, withheld, None, support_fractions=fractions[:-1])
    # A subject with no withheld frames reports the same names, undefined.
    empty = {m.name for m in evaluate_withheld(result, None, None, support_fractions=np.empty(0))}
    assert {"withheld_organ_psnr", "withheld_inside_psnr", "withheld_beyond_ssim", "withheld_inside_count"} <= empty


def test_organ_psnr_is_undefined_on_a_frame_without_organ(tiny_case):
    model, withheld = _fitting(tiny_case)
    result = CompoundingReconstructor(grid_spacing_xyz=(1.6,) * 3).fit(model)
    masks = withheld.masks.copy()
    masks[0] = 0
    blank = replace(withheld, masks=masks)
    metrics = {m.name: m for m in evaluate_withheld(result, blank, None)}
    assert not metrics[f"withheld/0000_{withheld.frame_ids[0]}/organ_psnr"].defined


def test_organ_psnr_is_reported_undefined_when_frames_carry_no_masks(tiny_case):
    model, withheld = _fitting(tiny_case)
    result = CompoundingReconstructor(grid_spacing_xyz=(1.6,) * 3).fit(model)
    metrics = {m.name: m for m in evaluate_withheld(result, replace(withheld, masks=None), None, mask_metrics=False)}
    assert not metrics["withheld_organ_psnr"].defined and metrics["withheld_organ_psnr"].unit == "dB"


def test_footprint_lives_on_the_baseline_grid_and_is_resampled_to_other_grids(tiny_case):
    from sonovision.eval.support import resample_support, support_grid

    model, _ = _fitting(tiny_case)
    base_grid = support_grid(model, 1.0, 2.0)
    base = observed_support(model, base_grid)
    assert np.array_equal(resample_support(base, base_grid, base_grid), base)
    coarse = support_grid(model, 2.0, 2.0)
    resampled = resample_support(base, base_grid, coarse)
    assert resampled.shape == coarse.shape_zyx
    assert abs(resampled.mean() - base.mean()) < 0.1  # the same region, at another resolution
    compounding = CompoundingReconstructor(method="distance_weighted", kernel_radius_mm=1.5)
    result = compounding.fit(model, base_grid)
    assert reusable_support(compounding, result, 1.5, base_grid) is not None
    other = compounding.fit(model, coarse)
    assert reusable_support(compounding, other, 1.5, base_grid) is None  # not on the baseline grid
    with pytest.raises(ValueError, match="source grid shape"):
        resample_support(base[:-1], base_grid, coarse)
