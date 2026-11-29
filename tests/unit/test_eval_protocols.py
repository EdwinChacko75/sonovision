import numpy as np
import pytest

from sonovision.data.types import Sweep, Volume, VolumeGrid
from sonovision.eval.protocols import evaluate_withheld, split_withheld
from sonovision.eval.types import MetricReport
from sonovision.geometry.resample import resample_reference, resample_volume
from sonovision.geometry.transforms import rotation_matrix
from sonovision.pipeline import aggregate_reports
from sonovision.recon.base import IntegrationStatus, MethodInfo, ReconstructionResult


def _sweep():
    return Sweep(
        images=np.stack([np.full((7, 7), i / 10, dtype=np.float32) for i in range(7)]),
        poses=np.repeat(np.eye(4)[None], 7, axis=0),
        spacing_rc=(1, 1),
        subject_id="example",
        sweep_ids=["a"] * 3 + ["b"] * 3 + ["single"],
        masks=np.ones((7, 7, 7), np.uint8),
    )


def test_withholding_deterministic_disjoint_and_keeps_acquisition_groups():
    sweep = _sweep()
    fit, held = split_withheld(sweep, 0.8, seed=17)
    repeat, again = split_withheld(sweep, 0.8, seed=17)
    assert held is not None and again is not None
    assert fit.frame_ids == repeat.frame_ids and held.frame_ids == again.frame_ids
    assert not set(fit.frame_ids) & set(held.frame_ids)
    assert set(fit.sweep_ids) == set(sweep.sweep_ids)
    assert len(fit) + len(held) == len(sweep)
    assert len(held) == 4
    assert len(sweep) == 7 and "evaluation_role" not in sweep.metadata
    for frame_id in fit.frame_ids:
        assert np.array_equal(fit.images[fit.frame_ids.index(frame_id)], sweep.images[sweep.frame_ids.index(frame_id)])


def test_explicit_withholding_errors_and_zero_fraction():
    sweep = _sweep()
    fit, held = split_withheld(sweep, fraction=0)
    assert held is None and fit.frame_ids == sweep.frame_ids
    fit, held = split_withheld(sweep, indices=[0, 4])
    assert held.frame_ids == ["0000", "0004"]
    assert fit.frame_ids == ["0001", "0002", "0003", "0005", "0006"]
    for indices in ([0, 1, 2], [6], [0, 0], [-1], [7], [1.5]):
        with pytest.raises(ValueError):
            split_withheld(sweep, indices=indices)
    with pytest.raises(ValueError, match="fraction"):
        split_withheld(sweep, fraction=1)


def test_reference_resampling_rotated_anisotropic_same_grid_is_exact():
    grid = VolumeGrid((4, 5, 6), (1.3, 2.4, 3.2), (4.1, -3.8, 20.3), rotation_matrix("z", 0.71))
    values = np.arange(grid.n_voxels, dtype=np.float32).reshape(grid.shape_zyx) / grid.n_voxels
    intensity = Volume(values, grid)
    output, support = resample_reference(intensity, grid)
    assert support.all()
    assert np.allclose(output.array, values, atol=1e-7)
    assert np.allclose(output.grid.direction, grid.direction)
    label = Volume((values > 0.5).astype(np.uint8), grid, kind="label", labels={1: "organ"})
    assert np.array_equal(resample_volume(label, grid).array, label.array)


def test_resampling_uses_world_coordinates_and_explicit_support():
    source_grid = VolumeGrid((3, 3, 5), (2, 3, 4), (9, 4, 7), rotation_matrix("z", 0.3))
    source = Volume(np.broadcast_to(np.arange(5, dtype=np.float32), source_grid.shape_zyx).copy(), source_grid)
    origin = source_grid.index_to_world(np.array([0.5, 0, 0]))
    target = VolumeGrid(source_grid.shape_zyx, source_grid.spacing_xyz, tuple(origin), source_grid.direction)
    output, support = resample_reference(source, target)
    assert np.allclose(output.array[:, :, :4], np.arange(4) + 0.5)
    assert support[:, :, :4].all() and not support[:, :, 4].any()
    assert (output.array[:, :, 4] == 0).all()
    label = Volume((source.array >= 2).astype(np.uint8), source_grid, "label", {1: "organ"})
    resampled = resample_volume(label, target)
    assert set(np.unique(resampled.array)) <= {0, 1}


def test_withheld_renderer_receives_only_selected_poses_and_reports_metrics():
    sweep = _sweep()
    for index in range(len(sweep)):
        sweep.poses[index, 2, 3] = index
    fit, held = split_withheld(sweep, indices=[0, 4])
    seen = []

    def renderer(pose, shape_hw, spacing_rc):
        seen.append(int(pose[2, 3]))
        return np.full(shape_hw, pose[2, 3] / 10, np.float32)

    grid = VolumeGrid((7, 7, 7), (1, 1, 1))
    result = ReconstructionResult(
        Volume(np.zeros(grid.shape_zyx, np.float32), grid),
        MethodInfo("test", IntegrationStatus.SIMPLIFIED, "analytic fixture"),
        0,
        fit.poses,
        fit.pose_source,
        plane_renderer=renderer,
    )
    segmentation = Volume(np.ones(grid.shape_zyx, np.uint8), grid, "label", {1: "organ"})
    metrics = evaluate_withheld(result, held, segmentation)
    assert seen == [0, 4]
    assert set(seen).isdisjoint(set(int(p[2, 3]) for p in result.poses))
    assert next(m for m in metrics if m.name == "withheld_ssim").value == pytest.approx(1)
    assert next(m for m in metrics if m.name == "withheld_dice").value == 1
    assert next(m for m in metrics if m.name == "withheld_psnr_undefined_count").value == 2


def test_whole_sweep_withholding_requires_explicit_permission_and_names_role():
    sweep = _sweep()
    whole_b = [3, 4, 5]
    with pytest.raises(ValueError, match="at least one fitting frame per acquisition sweep"):
        split_withheld(sweep, 0.0, indices=whole_b)
    fit, held = split_withheld(sweep, 0.0, indices=whole_b, allow_empty_sweeps=True)
    assert held is not None and held.sweep_ids == ["b"] * 3 and "b" not in fit.sweep_ids
    with pytest.raises(ValueError, match="at least one fitting frame"):
        split_withheld(sweep, 0.0, indices=list(range(7)), allow_empty_sweeps=True)
    result = ReconstructionResult(
        Volume(np.zeros((4, 8, 8), np.float32), VolumeGrid((4, 8, 8), (1, 1, 1))),
        MethodInfo("m", IntegrationStatus.SIMPLIFIED, "ref"),
        0.0,
        sweep.poses,
        "simulated",
    )
    names = {m.name for m in evaluate_withheld(result, held, None, mask_metrics=False, role="fitting")}
    assert {"fitting_psnr", "fitting_ssim", "fitting_psnr_defined_count"} <= names
    assert not any(n.startswith("withheld") for n in names)


def test_summary_mixes_subjects_with_and_without_withheld_frames_and_omits_per_frame_scores():
    sweep = _sweep()
    fit, held = split_withheld(sweep, indices=[1, 4])
    result = ReconstructionResult(
        Volume(np.zeros((4, 8, 8), np.float32), VolumeGrid((4, 8, 8), (1, 1, 1))),
        MethodInfo("m", IntegrationStatus.SIMPLIFIED, "ref"),
        0.0,
        fit.poses,
        "simulated",
    )
    scored = evaluate_withheld(result, held, None)
    scored += evaluate_withheld(result, fit, None, mask_metrics=False, role="fitting")
    empty = evaluate_withheld(result, None, None)  # a subject whose sweeps cannot spare a frame
    family = {m.name: m.unit for m in scored if m.name.startswith("withheld_")}
    assert {m.name: m.unit for m in empty} == family and family["withheld_psnr"] == "dB"
    assert not next(m for m in empty if m.name == "withheld_psnr").defined
    assert next(m for m in empty if m.name == "withheld_psnr_undefined_count").value == 0

    summary = aggregate_reports([MetricReport("scored", "m", scored), MetricReport("empty", "m", empty)])["metrics"]
    psnr = summary["withheld_psnr"]
    assert (psnr["unit"], psnr["defined_count"], psnr["undefined_count"], psnr["missing_count"]) == ("dB", 1, 1, 0)
    assert summary["fitting_psnr"]["defined_count"] == 1 and summary["fitting_psnr"]["missing_count"] == 1
    # Per-frame scores of both roles stay in each subject's metrics.json.
    assert sum(m.name.startswith("fitting/") for m in scored) == 2 * len(fit)
    assert not [name for name in summary if name.startswith(("withheld/", "fitting/"))]
