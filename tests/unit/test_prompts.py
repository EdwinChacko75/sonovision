"""Oracle and manual box prompts for promptable segmenters."""

import numpy as np
import pytest

from sonovision.data.types import Volume, VolumeGrid
from sonovision.pipeline import run_case
from sonovision.recon.base import IntegrationStatus, MethodInfo
from sonovision.recon.compounding import CompoundingReconstructor
from sonovision.seg.base import BoxPrompt, SegmentationResult, Segmenter
from sonovision.seg.prompts import ORACLE_NOTE, describe_prompts, oracle_box_prompts, prompts_from_options


def _labels():
    grid = VolumeGrid((10, 12, 14), (1.0, 1.0, 1.0))
    arr = np.zeros((10, 12, 14), np.uint8)
    arr[2:7, 3:9, 4:11] = 1  # largest slices k=2..6 tie; argmax picks the first (k=2)
    arr[8, 1:3, 1:3] = 2
    return Volume(arr, grid, kind="label", labels={1: "organ", 2: "cyst"})


def test_oracle_box_is_padded_bounding_box_on_largest_slice():
    labels = _labels()
    prompts = oracle_box_prompts(labels, labels.grid, margin_vox=1)
    assert [p.label for p in prompts] == [1, 2]
    organ = prompts[0]
    assert organ.key_slice_k == 2
    assert (organ.x0, organ.y0, organ.x1, organ.y1) == (3, 2, 12, 10)
    cyst = prompts[1]
    assert cyst.key_slice_k == 8 and (cyst.x0, cyst.y0, cyst.x1, cyst.y1) == (0, 0, 4, 4)
    only = oracle_box_prompts(labels, labels.grid, margin_vox=0, labels=[2, 9])
    assert [p.label for p in only] == [2]
    with pytest.raises(ValueError):
        oracle_box_prompts(labels, labels.grid, margin_vox=-1)


def test_oracle_box_follows_the_reconstruction_grid():
    labels = _labels()
    coarse = VolumeGrid((5, 6, 7), (2.0, 2.0, 2.0))
    prompts = oracle_box_prompts(labels, coarse, margin_vox=0)
    assert prompts[0].key_slice_k in (1, 2, 3) and prompts[0].x1 <= 7 and prompts[0].y1 <= 6


def test_prompt_option_sources():
    labels = _labels()
    assert prompts_from_options({"source": "none"}, labels, labels.grid) == []
    assert prompts_from_options({"source": "reference_oracle"}, None, labels.grid) == []
    manual = prompts_from_options(
        {"source": "manual", "boxes": [{"label": 1, "key_slice_k": 4, "x0": 1, "y0": 1, "x1": 5, "y1": 6}]},
        None,
        labels.grid,
    )
    assert manual == [BoxPrompt(1, 4, 1, 1, 5, 6)]
    with pytest.raises(ValueError, match="unknown prompt source"):
        prompts_from_options({"source": "magic"}, labels, labels.grid)
    described = describe_prompts({"source": "reference_oracle"}, manual)
    assert described["note"] == ORACLE_NOTE and described["boxes"][0]["label"] == 1
    assert describe_prompts({"source": "manual"}, manual)["note"] is None


class _BoxFill(Segmenter):
    """Promptable stand-in: fills every prompt box on its key slice and the two neighbours."""

    info = MethodInfo("box fill", IntegrationStatus.SIMPLIFIED, "test double")
    class_names = {1: "organ"}

    @property
    def requires_prompts(self) -> bool:
        return True

    def _segment(self, volume, prompts):
        out = np.zeros(volume.shape_zyx, np.uint8)
        for p in prompts:
            for k in range(max(0, p.key_slice_k - 1), min(volume.shape_zyx[0], p.key_slice_k + 2)):
                out[k, p.y0 : p.y1, p.x0 : p.x1] = 1
        return SegmentationResult(Volume(out, volume.grid, "label", self.class_names), self.info, 0.0, self.class_names)


def test_pipeline_feeds_oracle_prompts_only_when_enabled(tiny_case, tmp_path):
    from sonovision.data.datasets.base import SweepCase

    case = SweepCase(tiny_case.sweep, tiny_case.label_volume, tiny_case.intensity_volume, {"synthetic": True})
    recon = CompoundingReconstructor(method="nearest", grid_spacing_xyz=(3.2, 3.2, 3.2))
    with pytest.raises(ValueError, match="requires at least one BoxPrompt"):
        run_case(case, recon, _BoxFill(), tmp_path / "none", withheld_fraction=0.2)
    result = run_case(
        case,
        recon,
        _BoxFill(),
        tmp_path / "oracle",
        withheld_fraction=0.2,
        evaluation={"segmentation": {"prompts": {"source": "reference_oracle", "margin_vox": 1}}},
    )
    recorded = result.report.metadata["segmentation_prompts"]
    assert recorded["source"] == "reference_oracle" and recorded["note"] == ORACLE_NOTE
    assert recorded["boxes"] and result.segmentation.labels.array.any()
