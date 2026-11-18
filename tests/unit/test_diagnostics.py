"""Analytic error semantics, ranking and label availability, without fitted networks."""

import json

import numpy as np
import pytest
from matplotlib.image import imread

from sonovision.data.types import Sweep, Volume, VolumeGrid
from sonovision.eval.types import MetricReport
from sonovision.recon.base import IntegrationStatus, MethodInfo, ReconstructionResult
from sonovision.viz.diagnostics import save_figure, segmentation_errors, segmentation_panel, write_case_diagnostics


def test_error_map_distinguishes_foreground_tissue_and_ignored_voxels():
    target = np.array([0, 1, 1, 1, -1])
    prediction = np.array([1, 0, 2, 1, 2])
    np.testing.assert_array_equal(segmentation_errors(prediction, target), [1, 2, 3, 0, 4])
    with pytest.raises(ValueError, match="shapes"):
        segmentation_errors(prediction[:-1], target)


def test_segmentation_slices_are_fixed_by_target_and_error_counts_exclude_ignore(tmp_path):
    target = np.zeros((8, 10, 12), dtype=np.int64)
    target[1:4, 2:5, 3:6] = 1
    target[-1] = -1
    image = np.zeros_like(target, dtype=np.float32)
    records = []
    for value in (0, 1):
        figure, record = segmentation_panel(image, target, np.full_like(target, value), title="Fixture", num_classes=2)
        pixels = save_figure(figure, tmp_path / f"{value}.png")
        assert pixels.ndim == 3 and pixels.shape[-1] == 3 and pixels.dtype == np.uint8
        assert imread(tmp_path / f"{value}.png").std() > 0.01
        records.append(record)
    assert records[0]["slice_indices_zyx"] == records[1]["slice_indices_zyx"] == [2, 3, 4]
    assert records[0]["error_counts"] == {"correct": 813, "fn": 27, "fp": 0, "wrong_class": 0, "ignored": 120}
    assert records[1]["error_counts"]["fn"] == 0
    assert records[1]["error_counts"]["fp"] == 813


def _reconstruction():
    grid = VolumeGrid((3, 4, 5), (2, 3, 4), (10, -5, 0))
    volume = Volume(np.full(grid.shape_zyx, 0.25, np.float32), grid)
    return ReconstructionResult(
        volume,
        MethodInfo("fixture", IntegrationStatus.SIMPLIFIED, "Analytic test fixture"),
        0.0,
        np.eye(4)[None],
        "simulated",
    )


def _withheld():
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, :3, 3] = [10, -5, 0]
    images = np.stack([np.full((4, 5), v, np.float32) for v in (0.25, 0.5, 1)])
    return Sweep(images, poses, (3, 2), "fixture", frame_ids=["<unsafe>/a", "b", "c"], pose_source="simulated")


def test_withheld_gallery_ranks_actual_errors_without_autoscaling_or_inventing_labels(tmp_path):
    result = _reconstruction()
    report = MetricReport("fixture", "fixture", metadata={"synthetic": True})
    write_case_diagnostics(result, _withheld(), None, None, report, tmp_path, worst_frames=2, representative_frames=2)
    record = json.loads((tmp_path / "report.json").read_text())
    np.testing.assert_allclose([r["mae"] for r in record["frames"]], [0, 0.25, 0.75])
    assert record["worst_indices"] == [2, 1]
    assert record["selected_indices"] == [2, 1, 0]
    assert record["residual_display_max"] == 0.25  # numerical errors above this remain unclipped
    assert record["segmentation"]["available"] is False
    assert not (tmp_path / "segmentation_errors.png").exists()
    assert len(list(tmp_path.glob("frame_*.png"))) == 4  # three frames + score plot
    html = (tmp_path / "index.html").read_text()
    assert "&lt;unsafe&gt;/a" in html and "<unsafe>" not in html
    assert all((tmp_path / f"frame_{i:04d}.png").is_file() for i in range(3))


def test_segmentation_diagnostics_use_full_physical_reference_and_binary_union(tmp_path):
    result = _reconstruction()
    segmentation = Volume(np.ones(result.volume.grid.shape_zyx, np.uint8), result.volume.grid, "label", {1: "organ"})
    grid = VolumeGrid((3, 4, 7), (2, 3, 4), (8, -5, 0))  # extends one voxel each side
    reference = Volume(np.full(grid.shape_zyx, 2, np.uint8), grid, "label", {2: "tissue"})
    report = MetricReport("fixture", "fixture")
    write_case_diagnostics(result, None, segmentation, reference, report, tmp_path)
    record = json.loads((tmp_path / "report.json").read_text())
    assert record["frames"] == [] and record["selected_indices"] == []
    assert record["segmentation"]["semantics"] == "foreground union"
    assert record["segmentation"]["grid"] == grid.to_dict()
    assert record["segmentation"]["error_counts"]["fn"] == 24
    assert record["segmentation"]["error_counts"]["wrong_class"] == 0
    assert (tmp_path / "segmentation_errors.png").is_file()


def test_no_withheld_or_reference_reports_unavailable_without_fabricated_images(tmp_path):
    write_case_diagnostics(_reconstruction(), None, None, None, MetricReport("fixture", "fixture"), tmp_path)
    assert not list(tmp_path.glob("*.png"))
    record = json.loads((tmp_path / "report.json").read_text())
    assert record["frames"] == [] and not record["segmentation"]["available"]


@pytest.mark.parametrize("kwargs", [{"worst_frames": -1}, {"residual_max": float("nan")}, {"residual_max": 0}])
def test_invalid_plot_configuration_fails(tmp_path, kwargs):
    with pytest.raises(ValueError):
        write_case_diagnostics(
            _reconstruction(), None, None, None, MetricReport("fixture", "fixture"), tmp_path, **kwargs
        )
