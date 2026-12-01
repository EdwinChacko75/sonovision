import json

import numpy as np
import pytest

from sonovision.data.types import Volume, VolumeGrid
from sonovision.eval.metrics import (
    coverage_metrics,
    dice,
    label_error_metrics,
    per_class_dice,
    psnr,
    ssim,
    surface_distances,
)
from sonovision.eval.report import aggregate_reports
from sonovision.eval.segmentation import score_labels
from sonovision.eval.types import MetricReport, MetricValue
from sonovision.geometry.transforms import rotation_matrix


def test_dice_declares_empty_and_explicit_tissue_semantics():
    empty = np.zeros((3, 3, 3), dtype=np.uint8)
    labels = empty.copy()
    labels[1, 1, :] = [1, 2, 3]
    whole = (labels > 0).astype(np.uint8)
    assert dice(whole > 0, labels > 0).value == 1
    classes = per_class_dice(whole, labels, {1: "organ", 2: "vessel", 3: "cyst", 4: "absent"})
    assert classes[0].value == 0.5
    assert classes[1].value == classes[2].value == 0
    assert not classes[3].defined
    assert not dice(empty, empty).defined
    assert dice(empty, labels).value == 0


def test_surface_distance_single_voxels_uses_physical_spacing_and_rotation():
    grid = VolumeGrid((5, 5, 5), (2, 3, 5), direction=rotation_matrix("y", 0.7))
    pred, ref = np.zeros(grid.shape_zyx, bool), np.zeros(grid.shape_zyx, bool)
    pred[1, 1, 1] = True
    ref[2, 1, 2] = True
    scores = surface_distances(pred, ref, grid)
    assert all(s.value == pytest.approx(np.sqrt(29)) for s in scores)
    assert all(s.unit == "mm" for s in scores)
    assert all(s.value == 0 for s in surface_distances(pred, pred, grid))


def test_surface_distance_directed_mean_and_max_directed_hd95_convention():
    grid = VolumeGrid((1, 1, 3), (2, 3, 5))
    pred = np.array([[[1, 0, 0]]], bool)
    ref = np.ones((1, 1, 3), bool)
    mssd, hd95 = surface_distances(pred, ref, grid)
    assert mssd.value == pytest.approx(1)
    assert hd95.value == pytest.approx(3.8)  # max(p95([0]), p95([0,2,4])), not pooled 3.7
    assert all(not s.defined for s in surface_distances(np.zeros_like(pred), ref, grid))
    with pytest.raises(ValueError, match="grid"):
        surface_distances(pred, ref, VolumeGrid((2, 2, 2), (1, 1, 1)))


def test_image_similarity_constants_small_images_and_declared_range():
    zeros = np.zeros((9, 9))
    assert ssim(zeros, zeros).value == pytest.approx(1)
    exact = psnr(zeros, zeros)
    assert not exact.defined and "infinity" in exact.reason
    assert psnr(zeros, np.full_like(zeros, 0.1)).value == pytest.approx(20)
    assert psnr(zeros, np.full_like(zeros, 0.1), data_range=2).value == pytest.approx(26.0206, abs=1e-4)
    assert not ssim(zeros[:2, :2], zeros[:2, :2]).defined
    assert not ssim(zeros, zeros, mask=np.zeros_like(zeros, bool)).defined
    assert not psnr(zeros, zeros, mask=np.zeros_like(zeros, bool)).defined
    with pytest.raises(ValueError, match="window_size"):
        ssim(zeros, zeros, window_size=4)
    with pytest.raises(ValueError, match="data_range"):
        psnr(zeros, zeros, data_range=0)


def test_image_support_excludes_reference_outside_samples():
    pred = np.zeros((9, 9))
    ref = np.ones((9, 9))
    support = np.zeros((9, 9), bool)
    support[2:7, 2:7] = True
    ref[support] = 0.1
    assert psnr(pred, ref, mask=support).value == pytest.approx(20)
    assert ssim(pred, ref, window_size=3, mask=support).defined


@pytest.mark.parametrize("metric", [dice, psnr, ssim])
def test_metric_nonfinite_and_shape_errors_are_not_silently_scored(metric):
    with pytest.raises(ValueError, match="finite"):
        metric(np.full((3, 3), np.nan), np.zeros((3, 3)))
    with pytest.raises(ValueError, match="shapes"):
        metric(np.zeros((3, 3)), np.zeros((4, 4)))


def test_coverage_preserves_observation_vs_imputation():
    observed = np.array([1, 0, 0, 0], bool)
    filled = np.array([0, 1, 0, 0], bool)
    metrics = coverage_metrics(observed, filled)
    assert [m.value for m in metrics] == [0.25, 0.25, 0.5]
    with pytest.raises(ValueError, match="exclude observed"):
        coverage_metrics(observed, observed)


def test_json_report_and_summary_preserve_undefined_counts(tmp_path):
    first = MetricReport("a", "baseline", [MetricValue("dice", 0.5), MetricValue.undefined("hd95", "empty", "mm")])
    second = MetricReport("b", "baseline", [MetricValue.undefined("dice", "absent")])
    path = first.save(tmp_path / "report.json")
    assert json.loads(path.read_text())["metrics"][1]["value"] is None
    assert MetricReport.load(path).to_dict() == first.to_dict()
    summary = aggregate_reports([first, second])
    assert summary["dice"]["mean"] == 0.5
    assert summary["dice"]["defined_count"] == summary["dice"]["undefined_count"] == 1
    assert summary["hd95"]["mean"] is None
    assert summary["hd95"]["missing_count"] == 1
    with pytest.raises(ValueError, match="finite"):
        MetricValue("invalid", float("inf"))


def _values(metrics):
    return {m.name: m.value for m in metrics}


def test_label_errors_measure_millilitres_leaks_and_components():
    grid = VolumeGrid((40, 10, 10), (2.0, 2.0, 2.0))  # 8 mm^3 voxels
    ref = np.zeros(grid.shape_zyx, bool)
    ref[0:10, 2:8, 2:8] = True  # 360 voxels
    pred = ref.copy()
    pred[0:10, 2:8, 2] = False  # 60 false negatives
    pred[10, 2:8, 2:8] = True  # 36 boundary false positives, 2 mm from the organ
    pred[30, 4, 4] = True  # one leak, 40 mm away, its own component
    values = _values(label_error_metrics(pred, ref, grid))
    assert values["reference_volume_ml"] == pytest.approx(360 * 8e-3)
    assert values["predicted_volume_ml"] == pytest.approx((360 - 60 + 36 + 1) * 8e-3)
    assert values["false_negative_volume_ml"] == pytest.approx(60 * 8e-3)
    assert values["false_positive_volume_ml"] == pytest.approx(37 * 8e-3)
    assert values["false_positive_beyond_10mm_fraction"] == pytest.approx(1 / 37)
    assert values["false_positive_within_3mm_fraction"] == pytest.approx(36 / 37)  # the loose boundary
    assert values["predicted_components"] == 2


def test_label_errors_declare_undefined_leak_share():
    grid = VolumeGrid((4, 4, 4), (1.0, 1.0, 1.0))
    ref = np.zeros(grid.shape_zyx, bool)
    ref[1:3, 1:3, 1:3] = True
    exact = {m.name: m for m in label_error_metrics(ref, ref, grid)}
    assert not exact["false_positive_beyond_10mm_fraction"].defined
    assert not exact["false_positive_within_3mm_fraction"].defined
    assert exact["false_positive_volume_ml"].value == 0
    no_reference = {m.name: m for m in label_error_metrics(ref, np.zeros_like(ref), grid)}
    assert not no_reference["false_positive_beyond_10mm_fraction"].defined
    with pytest.raises(ValueError, match="grid shape"):
        label_error_metrics(ref[:3], ref[:3], grid)


def test_score_labels_resamples_onto_the_reference_lattice_and_honours_switches():
    reference_grid = VolumeGrid((8, 8, 8), (1.0, 1.0, 1.0))
    reference = np.zeros(reference_grid.shape_zyx, np.uint8)
    reference[2:6, 2:6, 2:6] = 1
    reference_volume = Volume(reference, reference_grid, "label", {1: "organ"})
    # The prediction lives on a coarser grid covering only part of the reference lattice.
    coarse = VolumeGrid((2, 4, 4), (2.0, 2.0, 2.0))
    predicted = np.zeros(coarse.shape_zyx, np.uint8)
    predicted[1, 1:3, 1:3] = 1
    labels = Volume(predicted, coarse, "label", {1: "organ"})
    metrics = score_labels(labels, reference_volume, class_names={1: "organ"})
    names = [m.name for m in metrics]
    assert names[:3] == ["whole_organ_dice", "mssd_mm", "hd95_mm"]
    assert not {m.name: m for m in metrics}["dice_class_1"].defined  # binary method, tissue classes undefined
    assert "false_positive_volume_ml" in names
    values = _values(metrics)
    on_reference = _resampled(labels, reference_grid)
    assert on_reference.shape == reference.shape and on_reference.any()
    assert values["whole_organ_dice"] == pytest.approx(dice(on_reference, reference > 0).value)
    assert 0 < values["whole_organ_dice"] < 1  # the uncovered part of the reference counts against it
    off = score_labels(
        labels,
        reference_volume,
        class_names={1: "organ"},
        options={"surface_distances": False, "per_class_dice": False, "label_errors": False},
    )
    assert [m.name for m in off] == ["whole_organ_dice"]


def _resampled(labels, grid):
    from sonovision.geometry.resample import resample_volume

    return resample_volume(labels, grid).array > 0


def test_frame_dice_excludes_and_counts_frames_empty_in_both():
    from sonovision.eval.segmentation import frame_dice_metrics

    masks = np.zeros((3, 4, 4), np.uint8)
    masks[0, :2] = 1  # 8 pixels
    masks[1, 0, 0] = 1
    predicted = np.zeros_like(masks, dtype=bool)
    predicted[0, :1] = True  # 4 of 8: Dice 2*4/12
    values = {m.name: m.value for m in frame_dice_metrics(predicted, masks, "f")}
    assert values["f_dice"] == pytest.approx(np.mean([8 / 12, 0.0]))  # frame 2 is empty in both
    assert values["f_dice_pooled"] == pytest.approx(2 * 4 / (4 + 9))
    assert values["f_frames_scored"] == 2 and values["f_frames_empty"] == 1
    empty = {m.name: m for m in frame_dice_metrics(np.zeros_like(predicted), np.zeros_like(masks), "f")}
    assert not empty["f_dice"].defined and not empty["f_dice_pooled"].defined
    with pytest.raises(ValueError):
        frame_dice_metrics(predicted[0], masks[0], "f")


def test_label_support_fraction_is_measured_on_the_reference_lattice():
    from sonovision.eval.segmentation import reference_fraction_inside

    grid = VolumeGrid((4, 4, 4), (1.0, 1.0, 1.0))
    reference = np.zeros(grid.shape_zyx, np.uint8)
    reference[:, 1:3, 1:3] = 1  # 16 voxels, 4 per slice
    support = np.zeros(grid.shape_zyx, np.uint8)
    support[:3] = 1  # three of four slices observed
    value = reference_fraction_inside(Volume(support, grid, "label"), Volume(reference, grid, "label"))
    assert value.name == "label_support_reference_fraction" and value.value == pytest.approx(0.75)
    assert not reference_fraction_inside(Volume(support, grid, "label"), Volume(0 * reference, grid, "label")).defined
