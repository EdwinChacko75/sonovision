"""Executable pipeline contracts: withheld/reference separation and physical artifacts."""

import json
from dataclasses import replace

import numpy as np
import pytest

from sonovision.data.datasets.base import SweepCase
from sonovision.data.io import load_sweep, load_volume
from sonovision.data.types import Sweep, Volume, VolumeGrid
from sonovision.eval.protocols import split_withheld
from sonovision.geometry.transforms import grid_from_sweep, rotation_matrix
from sonovision.pipeline import run_case
from sonovision.recon.cache import ReconstructionCache
from sonovision.recon.compounding import CompoundingReconstructor
from sonovision.seg.frames import IntensityFrameSegmenter
from sonovision.seg.fusion import FrameRouteSegmenter
from sonovision.seg.threshold import ThresholdSegmenter


def _case():
    images = np.broadcast_to(np.linspace(0, 1, 25, dtype=np.float32).reshape(5, 5), (4, 5, 5)).copy()
    poses = np.repeat(np.eye(4)[None], 4, axis=0)
    poses[:, 2, 3] = [0, 1, 2, 1000]  # deterministic held frame must not expand the fitted grid
    sweep = Sweep(
        images,
        poses,
        (1, 1),
        "independent",
        masks=np.ones_like(images, dtype=np.uint8),
        labels={1: "parenchyma", 2: "vessel"},
        pose_source="simulated",
        metadata={"dataset": "analytic_fixture", "synthetic": True, "config": {"oracle": "must_not_reach_model"}},
    )
    grid = VolumeGrid((5, 5, 5), (1, 1, 1))
    labels = np.zeros(grid.shape_zyx, np.uint8)
    labels[1:4, 1:4, 1:4] = 1
    labels[2, 2, 2] = 2
    return SweepCase(
        sweep,
        Volume(labels, grid, "label", {1: "parenchyma", 2: "vessel"}),
        Volume(np.ones(grid.shape_zyx, np.float32) * 0.5, grid),
        metadata={"reference": "must_not_reach_model"},
    )


class SpyCompounding(CompoundingReconstructor):
    def default_grid(self, sweep):
        self.grid_input = sweep
        return super().default_grid(sweep)

    def _fit(self, sweep, grid):
        self.fit_input = sweep
        return super()._fit(sweep, grid)


def _reconstructor():
    return SpyCompounding(method="nearest", grid_margin_mm=1, hole_fill_passes=0)


def _segmenter():
    return ThresholdSegmenter(smoothing_sigma_vox=0, min_component_voxels=0, keep_largest=False, fill_holes=False)


def _strict_json(path):
    def reject_constant(value):
        raise AssertionError(f"Nonfinite JSON constant: {value}")

    return json.loads(path.read_text(), parse_constant=reject_constant)


def test_pipeline_withholds_before_grid_and_strips_labels_and_oracle_metadata(tmp_path):
    case = _case()
    recon = _reconstructor()
    result = run_case(case, recon, _segmenter(), tmp_path, withheld_fraction=0.25, seed=0)
    expected_fit, expected_held = split_withheld(case.sweep, 0.25, seed=0)
    assert expected_held.frame_ids == ["0003"]
    for model_input in (recon.grid_input, recon.fit_input):
        assert model_input.frame_ids == expected_fit.frame_ids
        assert model_input.masks is None and model_input.labels is None
        assert model_input.metadata == {"dataset": "analytic_fixture", "synthetic": True}
        assert np.array_equal(model_input.images, expected_fit.images)
        assert np.array_equal(model_input.poses, expected_fit.poses)
    expected_grid = grid_from_sweep(expected_fit, recon.grid_spacing_xyz, recon.grid_margin_mm)
    assert result.reconstruction.volume.grid.same_geometry(expected_grid)
    assert result.reconstruction.volume.grid.shape_zyx[0] < 10
    assert case.sweep.masks is not None and "config" in case.sweep.metadata
    assert result.report.metadata["grid_source"] == "fitting frames only"
    assert result.report.metadata["withheld_frame_ids"] == ["0003"]


def test_changed_evaluation_references_cannot_change_reconstruction_or_otsu_threshold(tmp_path):
    case = _case()
    original = run_case(case, _reconstructor(), _segmenter(), tmp_path / "original", withheld_fraction=0.25, seed=0)
    altered_grid = VolumeGrid((7, 8, 9), (2, 3, 4), (50, -200, 300), rotation_matrix("x", 0.6))
    altered = replace(
        case,
        reference_label_volume=Volume(np.ones(altered_grid.shape_zyx, np.uint8), altered_grid, "label", {1: "organ"}),
        reference_intensity_volume=Volume(np.zeros(altered_grid.shape_zyx, np.float32), altered_grid),
    )
    changed = run_case(altered, _reconstructor(), _segmenter(), tmp_path / "changed", withheld_fraction=0.25, seed=0)
    assert changed.reconstruction.volume.grid.same_geometry(original.reconstruction.volume.grid)
    assert np.array_equal(changed.reconstruction.volume.array, original.reconstruction.volume.array)
    assert np.array_equal(changed.segmentation.labels.array, original.segmentation.labels.array)
    assert changed.segmentation.extras["threshold"] == original.segmentation.extras["threshold"]
    assert changed.report.get("whole_organ_dice").value == 0
    assert original.report.get("whole_organ_dice").value > 0
    assert not changed.report.get("reference/ssim").defined


def test_pipeline_artifacts_roundtrip_physical_geometry_masks_and_finite_reports(tmp_path, tiny_case):
    case = SweepCase(tiny_case.sweep, tiny_case.label_volume, tiny_case.intensity_volume)
    recon = CompoundingReconstructor(
        method="distance_weighted", grid_spacing_xyz=(1.6, 1.6, 1.6), kernel_radius_mm=2.4, hole_fill_passes=1
    )
    segmenter = ThresholdSegmenter(min_component_voxels=20)
    result = run_case(case, recon, segmenter, tmp_path, seed=7, withheld_fraction=0.2)
    reconstruction = load_volume(tmp_path / "reconstruction.nii.gz")
    segmentation = load_volume(tmp_path / "segmentation.nii.gz")
    assert reconstruction.grid.same_geometry(result.reconstruction.volume.grid)
    assert segmentation.grid.same_geometry(reconstruction.grid)
    assert np.array_equal(reconstruction.array, result.reconstruction.volume.array)
    assert np.array_equal(segmentation.array, result.segmentation.labels.array)
    assert segmentation.kind == "label" and segmentation.labels == {1: "organ"}
    fit, held = load_sweep(tmp_path / "fitting.npz"), load_sweep(tmp_path / "withheld.npz")
    rendered = np.load(tmp_path / "withheld_rendered.npz")["images"]
    assert rendered.shape == held.images.shape and rendered.dtype == np.float32 and np.isfinite(rendered).all()
    assert not set(fit.frame_ids) & set(held.frame_ids)
    assert fit.masks is None and held.masks is not None
    assert len(fit) + len(held) == len(case.sweep)
    for key in ("weights", "coverage_mask", "filled_mask", "filled_coverage_mask"):
        artifact = load_volume(tmp_path / f"{key}.nii.gz")
        assert artifact.grid.same_geometry(reconstruction.grid)
        assert np.array_equal(artifact.array, result.reconstruction.extras[key].astype(np.float32))
    report = _strict_json(tmp_path / "metrics.json")
    metadata = _strict_json(tmp_path / "metadata.json")
    assert metadata == report["metadata"]
    assert metadata["synthetic"] and "Never for diagnosis" in metadata["disclaimer"]
    assert metadata["reconstruction"]["method"]["status"] == "simplified_baseline"
    assert metadata["segmentation_evaluation_grid"] == tiny_case.label_volume.grid.to_dict()
    assert result.report.get("whole_organ_dice").defined
    for label in tiny_case.label_volume.labels:
        assert not result.report.get(f"dice_class_{label}").defined
    assert result.report.get("reconstruction_fit_seconds").value >= 0
    assert result.report.get("segmentation_inference_seconds").value >= 0


def test_idw_backfilled_voxels_are_reported_and_saved_as_their_own_coverage_class(tmp_path, tiny_case):
    from sonovision.recon.compounding_idwfill import BackfilledCompoundingReconstructor

    case = SweepCase(tiny_case.sweep, tiny_case.label_volume, tiny_case.intensity_volume)
    params = {"method": "distance_weighted", "grid_spacing_xyz": (1.6, 1.6, 1.6), "kernel_radius_mm": 1.0}
    hybrid = run_case(case, BackfilledCompoundingReconstructor(**params), ThresholdSegmenter(), tmp_path / "h", seed=7)
    plain = run_case(case, CompoundingReconstructor(**params), ThresholdSegmenter(), tmp_path / "p", seed=7)
    extras = hybrid.reconstruction.extras
    imputed = extras["idw_filled_mask"]
    assert imputed.any() and not (imputed & extras["filled_coverage_mask"]).any()
    # observed / filled / total keep the compounder's meaning, identical to plain compounding on the same frames
    for name in ("observed_coverage", "filled_coverage", "total_coverage"):
        assert hybrid.report.get(name).value == plain.report.get(name).value
    assert hybrid.report.get("idw_filled_coverage").value == pytest.approx(float(imputed.mean()))
    assert hybrid.report.get("total_coverage").value + hybrid.report.get("idw_filled_coverage").value == pytest.approx(
        1
    )
    saved = load_volume(tmp_path / "h" / "idw_filled_mask.nii.gz")
    assert saved.grid.same_geometry(hybrid.reconstruction.volume.grid)
    assert np.array_equal(saved.array, imputed.astype(np.float32))
    assert "idw_filled_coverage" not in {m.name for m in plain.report.metrics}
    assert not (tmp_path / "p" / "idw_filled_mask.nii.gz").exists()


def test_evaluation_switches_disable_requested_scores(tmp_path):
    result = run_case(
        _case(),
        _reconstructor(),
        _segmenter(),
        tmp_path,
        evaluation={
            "reconstruction": {"image_similarity": False, "geometric_accuracy": False, "consistency": False},
        },
    )
    names = {m.name for m in result.report.metrics}
    assert not any(name.startswith(("withheld", "reference", "dice")) for name in names)
    assert "whole_organ_dice" not in names
    assert "reconstruction_fit_seconds" in names


def test_unsupported_surface_convention_fails_before_fit(tmp_path):
    recon = _reconstructor()
    with pytest.raises(ValueError, match="HD95"):
        run_case(
            _case(),
            recon,
            _segmenter(),
            tmp_path,
            evaluation={
                "reconstruction": {"surface_distance_percentile": 90},
            },
        )
    assert not hasattr(recon, "fit_input")


def _values(report, *, runtime=False):
    return {m.name: m.value for m in report.metrics if (m.category == "runtime") == runtime}


def test_run_case_cache_hit_skips_fit_and_reproduces_metrics(tmp_path):
    case = _case()
    cache = ReconstructionCache(tmp_path / "cache", provenance={"experiment_name": "t"})
    first_recon = _reconstructor()
    first = run_case(case, first_recon, _segmenter(), tmp_path / "first", withheld_fraction=0.25, seed=0, cache=cache)
    assert first.report.get("reconstruction_cache_hit").value == 0
    assert first.report.metadata["reconstruction_cache"]["hit"] is False
    assert first.report.metadata["reconstruction_cache"]["created_by"]["experiment_name"] == "t"
    second_recon = _reconstructor()
    second = run_case(
        case, second_recon, _segmenter(), tmp_path / "second", withheld_fraction=0.25, seed=0, cache=cache
    )
    assert not hasattr(second_recon, "fit_input")  # _fit never ran
    assert second.report.get("reconstruction_cache_hit").value == 1
    assert second.report.metadata["reconstruction_cache"]["hit"] is True
    assert second.report.metadata["reconstruction_cache"]["key"] == first.report.metadata["reconstruction_cache"]["key"]
    assert _values(second.report) == _values(first.report)
    assert second.report.get("reconstruction_fit_seconds").value == first.report.get("reconstruction_fit_seconds").value
    assert second.report.metadata["reconstruction"]["render_mode"] == "volume"
    assert np.array_equal(
        load_volume(tmp_path / "second" / "reconstruction.nii.gz").array,
        load_volume(tmp_path / "first" / "reconstruction.nii.gz").array,
    )
    assert np.array_equal(
        load_volume(tmp_path / "second" / "coverage_mask.nii.gz").array,
        load_volume(tmp_path / "first" / "coverage_mask.nii.gz").array,
    )
    # A different withholding policy is a different modelling sweep: no hit.
    third_recon = _reconstructor()
    third = run_case(case, third_recon, _segmenter(), tmp_path / "third", withheld_fraction=0.5, seed=0, cache=cache)
    assert third_recon.fit_input is not None
    assert third.report.get("reconstruction_cache_hit").value == 0


def test_run_case_without_cache_records_nothing(tmp_path):
    result = run_case(_case(), _reconstructor(), _segmenter(), tmp_path, withheld_fraction=0.25, seed=0)
    assert result.report.metadata["reconstruction_cache"] is None
    assert result.report.get("reconstruction_cache_hit").value == 0


def test_every_method_is_scored_on_the_same_footprint(tmp_path, tiny_case):
    """Audit F-03/F-11: the 3D common support and the inside/beyond split do not depend on the method."""
    from sonovision.recon.idw import IDWReconstructor

    case = SweepCase(tiny_case.sweep, tiny_case.label_volume, tiny_case.intensity_volume)
    spacing = {"grid_spacing_xyz": (1.0, 1.0, 1.0)}  # the baseline grid, where the identity below holds
    compounding = run_case(
        case, CompoundingReconstructor(method="distance_weighted", **spacing), None, tmp_path / "c", seed=7
    )
    idw = run_case(case, IDWReconstructor(**spacing), None, tmp_path / "i", seed=7)
    for name in ("common_support_fraction", "withheld_inside_count", "withheld_beyond_count"):
        assert compounding.report.get(name).value == idw.report.get(name).value, name
    withheld = len(compounding.report.metadata["withheld_frame_ids"])
    counts = (
        compounding.report.get("withheld_inside_count").value + compounding.report.get("withheld_beyond_count").value
    )
    assert counts == withheld
    # For the baseline itself the common support is its own observed footprint.
    for key in ("psnr", "ssim"):
        assert compounding.report.get(f"reference_common/{key}").value == pytest.approx(
            compounding.report.get(f"reference_observed/{key}").value
        )
        assert idw.report.get(f"reference_unobserved/{key}") is not None
    assert compounding.report.get("withheld_organ_psnr").unit == "dB"


def test_common_support_never_reads_the_reference(tmp_path, tiny_case):
    reference = tiny_case.intensity_volume
    changed = Volume(np.clip(reference.array * 0.3 + 0.2, 0, 1).astype(np.float32), reference.grid)
    spacing = {"grid_spacing_xyz": (1.6, 1.6, 1.6)}
    runs = [
        run_case(
            SweepCase(tiny_case.sweep, tiny_case.label_volume, volume),
            CompoundingReconstructor(**spacing),
            None,
            tmp_path / name,
            seed=7,
        )
        for name, volume in (("a", reference), ("b", changed))
    ]
    assert runs[0].report.get("common_support_fraction").value == runs[1].report.get("common_support_fraction").value
    assert runs[0].report.get("reference_common/psnr").value != runs[1].report.get("reference_common/psnr").value


def test_common_support_can_be_switched_off(tmp_path, tiny_case):
    case = SweepCase(tiny_case.sweep, tiny_case.label_volume, tiny_case.intensity_volume)
    result = run_case(
        case,
        CompoundingReconstructor(grid_spacing_xyz=(1.6, 1.6, 1.6)),
        None,
        tmp_path / "off",
        seed=7,
        evaluation={"reconstruction": {"common_support": False}},
    )
    names = {m.name for m in result.report.metrics}
    assert "common_support_fraction" not in names and not any(n.startswith("reference_common/") for n in names)
    assert "withheld_inside_psnr" not in names


def test_methods_on_different_grids_share_the_baseline_footprint(tmp_path, tiny_case):
    """The footprint is defined once on the baseline grid, so the inside/beyond split never depends on the method."""
    from sonovision.recon.idw import IDWReconstructor

    case = SweepCase(tiny_case.sweep, tiny_case.label_volume, tiny_case.intensity_volume)
    fine = run_case(case, CompoundingReconstructor(grid_spacing_xyz=(1.0, 1.0, 1.0)), None, tmp_path / "f", seed=7)
    coarse = run_case(case, IDWReconstructor(grid_spacing_xyz=(2.0, 2.0, 2.0)), None, tmp_path / "c", seed=7)
    for name in ("withheld_inside_count", "withheld_beyond_count"):
        assert fine.report.get(name).value == coarse.report.get(name).value, name
    per_frame = [m for m in fine.report.metrics if m.name.endswith("/support_fraction")]
    assert per_frame and all(coarse.report.get(m.name).value == m.value for m in per_frame)
    assert (
        abs(fine.report.get("common_support_fraction").value - coarse.report.get("common_support_fraction").value) < 0.1
    )


class SpyFrames(IntensityFrameSegmenter):
    """Records every sweep the frames route hands to the 2D segmenter."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def predict_frames(self, sweep):
        self.seen.append(sweep)
        return super().predict_frames(sweep)


def _frames_route(spy=None):
    return FrameRouteSegmenter(
        spy or SpyFrames(), fusion=CompoundingReconstructor(method="nearest", grid_margin_mm=1, hole_fill_passes=0)
    )


def test_frames_route_sees_only_fitting_images(tmp_path):
    case = _case()
    spy = SpyFrames()
    recon = _reconstructor()
    result = run_case(case, recon, _frames_route(spy), tmp_path, withheld_fraction=0.25, seed=0)
    expected_fit, expected_held = split_withheld(case.sweep, 0.25, seed=0)
    fused, scored = spy.seen  # fusion first; then the withheld frames, for scoring only
    assert fused.frame_ids == expected_fit.frame_ids == result.report.metadata["fitting_frame_ids"]
    assert fused is recon.fit_input  # the very object the reconstructor saw
    for sweep in (fused, scored):
        assert sweep.masks is None and sweep.labels is None
        assert "config" not in sweep.metadata
    assert scored.frame_ids == expected_held.frame_ids
    route = result.report.metadata["frame_segmentation"]
    assert route["n_frames_segmented"] == len(expected_fit)
    assert route["frame_inputs"] == "fitting frames, images only"
    assert result.report.metadata["segmentation_route"] == "frames"
    assert result.report.metadata["frame_segmentation_poses"] == "input"
    assert result.segmentation.labels.grid.same_geometry(result.reconstruction.volume.grid)


def test_frames_route_labels_ignore_reference_and_mask_changes(tmp_path):
    case = _case()
    original = run_case(case, _reconstructor(), _frames_route(), tmp_path / "a", withheld_fraction=0.25, seed=0)
    altered_grid = VolumeGrid((7, 8, 9), (2, 3, 4), (50, -200, 300), rotation_matrix("x", 0.6))
    altered = replace(
        case,
        sweep=replace(case.sweep, masks=1 - case.sweep.masks),
        reference_label_volume=Volume(np.ones(altered_grid.shape_zyx, np.uint8), altered_grid, "label", {1: "organ"}),
        reference_intensity_volume=Volume(np.zeros(altered_grid.shape_zyx, np.float32), altered_grid),
    )
    changed = run_case(altered, _reconstructor(), _frames_route(), tmp_path / "b", withheld_fraction=0.25, seed=0)
    assert np.array_equal(
        load_volume(tmp_path / "a" / "segmentation.nii.gz").array,
        load_volume(tmp_path / "b" / "segmentation.nii.gz").array,
    )
    np.testing.assert_array_equal(
        original.segmentation.extras["foreground_probability"], changed.segmentation.extras["foreground_probability"]
    )


def test_frames_route_end_to_end_artifacts_and_metrics(tmp_path, tiny_case):
    case = SweepCase(tiny_case.sweep, tiny_case.label_volume, tiny_case.intensity_volume)
    recon = CompoundingReconstructor(grid_spacing_xyz=(1.6, 1.6, 1.6), kernel_radius_mm=2.4)
    route = FrameRouteSegmenter(IntensityFrameSegmenter(), fusion=CompoundingReconstructor(grid_spacing_xyz=(3.0,) * 3))
    cache = ReconstructionCache(tmp_path / "cache")
    result = run_case(case, recon, route, tmp_path / "run", seed=7, withheld_fraction=0.2, cache=cache)
    run = tmp_path / "run"
    segmentation = load_volume(run / "segmentation.nii.gz")
    assert segmentation.grid.same_geometry(result.reconstruction.volume.grid)  # the run grid, not the fusion's own
    for key in ("foreground_probability", "label_coverage_mask"):
        artifact = load_volume(run / f"{key}.nii.gz")
        assert artifact.grid.same_geometry(segmentation.grid)
    metadata = _strict_json(run / "metadata.json")
    assert metadata["segmentation_route"] == "frames"
    assert metadata["segmentation"]["method"]["name"] == "frame_intensity+compounding_fusion"
    assert metadata["frame_segmentation"]["fusion_cache"]["hit"] is False
    report = result.report
    for name in (
        "whole_organ_dice",
        "false_positive_volume_ml",
        "label_support_reference_fraction",
        "frame_segmentation/withheld_dice_pooled",
    ):
        assert report.get(name).defined, name
    assert report.get("frame_segmentation/withheld_frames_scored").value + report.get(
        "frame_segmentation/withheld_frames_empty"
    ).value == len(load_sweep(run / "withheld.npz"))
    again = run_case(case, recon, route, tmp_path / "again", seed=7, withheld_fraction=0.2, cache=cache)
    assert again.report.metadata["frame_segmentation"]["fusion_cache"]["hit"] is True
    assert again.report.get("whole_organ_dice").value == report.get("whole_organ_dice").value


def test_volume_route_records_its_route_and_saves_no_frame_artifacts(tmp_path):
    result = run_case(_case(), _reconstructor(), _segmenter(), tmp_path, withheld_fraction=0.25, seed=0)
    assert result.report.metadata["segmentation_route"] == "volume"
    assert result.report.metadata["frame_segmentation"] is None
    assert not (tmp_path / "label_coverage_mask.nii.gz").exists()
    assert result.report.get("frame_segmentation/withheld_dice") is None


def test_frames_route_keeps_rigid_tolerance_for_withheld_scoring(tmp_path):
    case = _case()
    poses = case.sweep.poses.copy()
    poses[:, :3, :3] *= 1.005  # slightly non-orthonormal, admitted by the adapter's tolerance
    sweep = replace(case.sweep, poses=poses, metadata={**case.sweep.metadata, "rigid_atol": 0.02})
    result = run_case(replace(case, sweep=sweep), _reconstructor(), _frames_route(), tmp_path, withheld_fraction=0.25)
    assert result.report.get("frame_segmentation/withheld_dice_pooled").defined


def test_frames_route_reports_undefined_frame_scores_without_withheld_masks(tmp_path):
    case = _case()
    case = replace(case, sweep=replace(case.sweep, masks=None, labels=None))
    result = run_case(case, _reconstructor(), _frames_route(), tmp_path, withheld_fraction=0.25)
    for suffix in ("dice", "dice_pooled", "frames_scored", "frames_empty"):
        metric = result.report.get(f"frame_segmentation/withheld_{suffix}")
        assert metric is not None and not metric.defined


class RefiningCompounding(SpyCompounding):
    """Pretends to refine poses: shifts every final pose by 1 mm along x."""

    def _fit(self, sweep, grid):
        result = super()._fit(sweep, grid)
        poses = result.poses.copy()
        poses[:, 0, 3] += 1.0
        return replace(result, poses=poses, pose_source="estimated")


def test_frames_route_fuses_with_refined_poses(tmp_path):
    spy = SpyFrames()
    result = run_case(
        _case(),
        RefiningCompounding(method="nearest", grid_margin_mm=1, hole_fill_passes=0),
        _frames_route(spy),
        tmp_path,
        withheld_fraction=0.25,
    )
    fused = spy.seen[0]
    np.testing.assert_array_equal(fused.poses, result.reconstruction.poses)
    assert fused.pose_source == "estimated"
    assert result.report.metadata["frame_segmentation_poses"] == "reconstruction (refined)"
