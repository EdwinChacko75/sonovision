"""Frames-route interfaces: images only by construction (C3), validated outputs and grids."""

from dataclasses import replace

import numpy as np
import pytest

from sonovision.data.types import Volume
from sonovision.recon.base import IntegrationStatus, MethodInfo
from sonovision.seg.base import SegmentationResult, SweepSegmenter, require_images_only
from sonovision.seg.frames import FrameSegmenter, IntensityFrameSegmenter

INFO = MethodInfo("stub", IntegrationStatus.SIMPLIFIED, "test stub")


def _images_only(case):
    return replace(case.sweep, masks=None, labels=None, metadata={"dataset": "tiny", "synthetic": True})


class Returns(FrameSegmenter):
    info = INFO

    def __init__(self, output):
        self.output = output

    @property
    def fingerprint(self):
        return "stub"

    def _predict(self, images, spacing_rc):
        return self.output(images)


class WrongGrid(SweepSegmenter):
    info = INFO
    class_names = {1: "organ"}

    def _segment_sweep(self, sweep, grid, cache):
        other = replace(grid, origin_xyz=(grid.origin_xyz[0] + 1.0, *grid.origin_xyz[1:]))
        labels = Volume(np.zeros(other.shape_zyx, np.uint8), other, "label", {1: "organ"})
        return SegmentationResult(labels, self.info, 0.0, {1: "organ"})


def test_sweep_with_masks_or_labels_is_refused(tiny_case):
    assert tiny_case.sweep.masks is not None
    with pytest.raises(ValueError, match="C3"):
        IntensityFrameSegmenter().predict_frames(tiny_case.sweep)
    with pytest.raises(ValueError, match="C3"):
        require_images_only(replace(tiny_case.sweep, masks=None), "x")  # label names alone are reference data
    sweep = _images_only(tiny_case)
    with pytest.raises(ValueError, match="C3"):
        WrongGrid().segment_sweep(tiny_case.sweep, None)
    probabilities = IntensityFrameSegmenter().predict_frames(sweep)
    assert probabilities.shape == sweep.images.shape and probabilities.dtype == np.float32
    assert probabilities.min() >= 0 and probabilities.max() <= 1


def test_frame_outputs_are_validated(tiny_case):
    sweep = _images_only(tiny_case)
    with pytest.raises(RuntimeError, match="shape"):
        Returns(lambda images: images[:, :-1]).predict_frames(sweep)
    with pytest.raises(RuntimeError, match=r"\[0, 1\]"):
        Returns(lambda images: images + 2).predict_frames(sweep)
    with pytest.raises(RuntimeError, match=r"\[0, 1\]"):
        Returns(lambda images: np.full_like(images, np.nan)).predict_frames(sweep)


def test_sweep_segmenter_rejects_labels_on_another_grid(tiny_case):
    from sonovision.recon.compounding import CompoundingReconstructor

    sweep = _images_only(tiny_case)
    grid = CompoundingReconstructor(grid_spacing_xyz=(3.0, 3.0, 3.0)).default_grid(sweep)
    with pytest.raises(RuntimeError, match="different physical grid"):
        WrongGrid().segment_sweep(sweep, grid)
    assert WrongGrid().requires_prompts is False
    assert WrongGrid().frame_masks(sweep) is None


def test_intensity_baseline_is_deterministic_and_fingerprinted(tiny_case):
    sweep = _images_only(tiny_case)
    a, b = IntensityFrameSegmenter(), IntensityFrameSegmenter()
    np.testing.assert_array_equal(a.predict_frames(sweep), b.predict_frames(sweep))
    assert a.fingerprint == b.fingerprint != IntensityFrameSegmenter(low=0.1).fingerprint
    assert a.describe()["fingerprint"] == a.fingerprint
    with pytest.raises(ValueError):
        IntensityFrameSegmenter(low=0.5, high=0.5)
