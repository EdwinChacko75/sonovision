from dataclasses import replace

import numpy as np
import pytest

from sonovision.data.types import Volume, VolumeGrid
from sonovision.geometry.transforms import rotation_matrix
from sonovision.recon.base import IntegrationStatus, MethodInfo, ReconstructionResult, Reconstructor
from sonovision.seg.base import SegmentationResult, Segmenter

INFO = MethodInfo("contract fixture", IntegrationStatus.SIMPLIFIED, "test")


class GridReconstructor(Reconstructor):
    info = INFO

    def __init__(self, output_grid):
        super().__init__()
        self.output_grid = output_grid

    def _fit(self, sweep, grid):
        return ReconstructionResult(
            Volume(np.zeros(self.output_grid.shape_zyx, np.float32), self.output_grid),
            self.info,
            0.0,
            sweep.poses,
            sweep.pose_source,
        )


class GridSegmenter(Segmenter):
    info = INFO
    class_names = {1: "organ"}

    def __init__(self, output_grid):
        self.output_grid = output_grid

    def _segment(self, volume, prompts):
        return SegmentationResult(
            Volume(np.zeros(self.output_grid.shape_zyx, np.uint8), self.output_grid, kind="label"),
            self.info,
            0.0,
            self.class_names,
        )


@pytest.fixture
def physical_grid():
    return VolumeGrid((3, 4, 5), (0.8, 1.7, 2.1), (10.0, -4.0, 3.0), rotation_matrix("z", 0.3))


@pytest.mark.parametrize("field", ["shape", "origin", "spacing", "direction"])
def test_wrappers_reject_different_physical_grid(tiny_case, physical_grid, field):
    changed = {
        "shape": {"shape_zyx": (3, 4, 6)},
        "origin": {"origin_xyz": (10.01, -4.0, 3.0)},
        "spacing": {"spacing_xyz": (0.81, 1.7, 2.1)},
        "direction": {"direction": rotation_matrix("z", 0.31)},
    }
    other = replace(physical_grid, **changed[field])
    volume = Volume(np.zeros(physical_grid.shape_zyx, np.float32), physical_grid)
    with pytest.raises(RuntimeError, match="physical grid"):
        GridReconstructor(other).fit(tiny_case.sweep, physical_grid)
    with pytest.raises(RuntimeError, match="physical grid"):
        GridSegmenter(other).segment(volume)


def test_wrappers_accept_copied_rotated_anisotropic_grid(tiny_case, physical_grid):
    other = VolumeGrid.from_dict(physical_grid.to_dict())
    result = GridReconstructor(other).fit(tiny_case.sweep, physical_grid)
    labels = GridSegmenter(other).segment(result.volume)
    assert labels.labels.grid.same_geometry(physical_grid)
    assert result.fit_seconds >= 0 and labels.inference_seconds >= 0


def test_grid_matching_uses_absolute_mm_tolerance(physical_grid):
    far = replace(physical_grid, origin_xyz=(1000000.0, 0, 0))
    assert not far.same_geometry(replace(far, origin_xyz=(1000000.1, 0, 0)))
