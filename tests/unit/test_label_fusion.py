"""Frames route fusion: per-frame probabilities compounded onto the run grid, scoped in the cache."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sonovision.eval.segmentation import score_labels
from sonovision.geometry.transforms import grid_from_sweep, rotation_matrix
from sonovision.recon.cache import ReconstructionCache, cache_key, reconstruct
from sonovision.recon.compounding import CompoundingReconstructor
from sonovision.seg.frames import FrameSegmenter, IntensityFrameSegmenter
from sonovision.seg.fusion import PROBABILITY_CHANNEL, FrameRouteSegmenter, fuse_frame_probabilities


def _images_only(case):
    return replace(case.sweep, masks=None, labels=None, metadata={"dataset": "tiny", "synthetic": True})


def _fusion():
    return CompoundingReconstructor(grid_spacing_xyz=(2.0, 2.0, 2.0))


class ExpertMasks(FrameSegmenter):
    """Test double standing in for a perfect 2D segmenter: returns the masks it was built with."""

    info = IntensityFrameSegmenter.info

    def __init__(self, masks):
        self.masks = (np.asarray(masks) > 0).astype(np.float32)

    @property
    def fingerprint(self):
        return "expert-masks-test-double"

    def _predict(self, images, spacing_rc):
        return self.masks


def test_all_ones_fill_the_support_and_nothing_else(tiny_case):
    sweep = _images_only(tiny_case)
    fusion = _fusion()
    grid = fusion.default_grid(sweep)
    fused, record = fuse_frame_probabilities(
        sweep, np.ones_like(sweep.images), grid, fusion, fingerprint="ones", cache=None
    )
    assert record is None
    support = np.asarray(fused.extras["filled_coverage_mask"], dtype=bool)
    assert support.any() and not support.all()
    np.testing.assert_allclose(fused.volume.array[support], 1.0, atol=1e-6)
    assert np.all(fused.volume.array[~support] == 0)


def test_fusion_lands_on_the_given_grid_including_a_rotated_one(tiny_case):
    sweep = _images_only(tiny_case)
    rotated = grid_from_sweep(sweep, (2.5, 2.5, 2.5), margin_mm=1.0)
    rotated = replace(rotated, direction=rotation_matrix("z", 0.3))
    fused, _ = fuse_frame_probabilities(sweep, np.full_like(sweep.images, 0.5), rotated, _fusion(), fingerprint="x")
    assert fused.volume.grid.same_geometry(rotated)


def test_fusion_refuses_masks_bad_shapes_and_out_of_range_values(tiny_case):
    sweep = _images_only(tiny_case)
    grid = _fusion().default_grid(sweep)
    with pytest.raises(ValueError, match="C3"):
        fuse_frame_probabilities(tiny_case.sweep, tiny_case.sweep.images, grid, _fusion(), fingerprint="x")
    with pytest.raises(ValueError, match="match"):
        fuse_frame_probabilities(sweep, sweep.images[:-1], grid, _fusion(), fingerprint="x")
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        fuse_frame_probabilities(sweep, sweep.images * 2 + 0.1, grid, _fusion(), fingerprint="x")


def test_expert_masks_fused_recover_the_reference_organ(tiny_case):
    """The Step 0 ceiling in miniature: a perfect 2D segmenter fused on the run grid."""
    sweep = _images_only(tiny_case)
    route = FrameRouteSegmenter(ExpertMasks(tiny_case.sweep.masks), fusion=_fusion())
    grid = route.fusion.default_grid(sweep)
    result = route.segment_sweep(sweep, grid)
    scores = {m.name: m.value for m in score_labels(result.labels, tiny_case.label_volume, class_names={1: "organ"})}
    assert scores["whole_organ_dice"] > 0.85
    assert result.extras["frame_route"]["n_frames_segmented"] == len(sweep)
    assert result.extras["foreground_probability"].shape == grid.shape_zyx
    assert result.labels.metadata["segmentation_route"] == "frames"


def test_threshold_largest_component_and_hard_fusion(tiny_case):
    sweep = _images_only(tiny_case)
    masks = tiny_case.sweep.masks > 0
    grid = _fusion().default_grid(sweep)
    loose = FrameRouteSegmenter(ExpertMasks(masks), fusion=_fusion(), threshold=0.1).segment_sweep(sweep, grid)
    strict = FrameRouteSegmenter(ExpertMasks(masks), fusion=_fusion(), threshold=0.9).segment_sweep(sweep, grid)
    assert loose.labels.array.sum() >= strict.labels.array.sum()
    # A lone bright pixel blob on one frame becomes a separate component that LCC removes.
    noisy = masks.astype(np.float32)
    noisy[0, :3, :3] = 1.0
    kept = FrameRouteSegmenter(ExpertMasks(noisy), fusion=_fusion(), keep_largest_component=False)
    pruned = FrameRouteSegmenter(ExpertMasks(noisy), fusion=_fusion(), keep_largest_component=True)
    assert pruned.segment_sweep(sweep, grid).labels.array.sum() <= kept.segment_sweep(sweep, grid).labels.array.sum()
    soft = np.clip(masks * 0.6 + 0.1, 0, 1)
    hard = FrameRouteSegmenter(ExpertMasks(soft), fusion=_fusion(), fusion_input="hard").segment_sweep(sweep, grid)
    probability = hard.extras["foreground_probability"]
    support = hard.extras["label_coverage_mask"]
    assert probability[support].max() <= 1.0 and probability.min() >= 0.0
    assert hard.extras["frame_route"]["fusion_input"] == "hard"


def test_route_validates_settings():
    frames = IntensityFrameSegmenter()
    with pytest.raises(TypeError):
        FrameRouteSegmenter(object())
    with pytest.raises(TypeError):
        FrameRouteSegmenter(frames, fusion=object())
    from sonovision.recon.compounding_idwfill import BackfilledCompoundingReconstructor

    with pytest.raises(TypeError, match="itself"):  # would label voxels no frame observed
        FrameRouteSegmenter(frames, fusion=BackfilledCompoundingReconstructor())
    with pytest.raises(ValueError):
        FrameRouteSegmenter(frames, threshold=1.0)
    with pytest.raises(ValueError):
        FrameRouteSegmenter(frames, fusion_input="mean")
    with pytest.raises(ValueError):
        FrameRouteSegmenter(frames, class_names={1: "a", 2: "b"})
    assert FrameRouteSegmenter(frames).info.name == "frame_intensity+compounding_fusion"


def test_fused_labels_are_cached_apart_from_intensity_and_per_model(tiny_case, tmp_path):
    sweep = _images_only(tiny_case)
    fusion = _fusion()
    grid = fusion.default_grid(sweep)
    cache = ReconstructionCache(tmp_path / "cache")
    route = FrameRouteSegmenter(IntensityFrameSegmenter(), fusion=fusion)
    first = route.segment_sweep(sweep, grid, cache=cache)
    record = first.extras["frame_route"]["fusion_cache"]
    assert record["hit"] is False
    assert Path(record["path"]).parent.name == f"compounding.{PROBABILITY_CHANNEL}"
    second = route.segment_sweep(sweep, grid, cache=cache)
    assert second.extras["frame_route"]["fusion_cache"]["hit"] is True
    # A hit reports the original fusion time, so the runtime does not depend on which run fused first.
    assert second.extras["frame_route"]["fusion_fit_seconds"] == first.extras["frame_route"]["fusion_fit_seconds"]
    for result in (first, second):
        route_info = result.extras["frame_route"]
        assert result.inference_seconds == pytest.approx(
            route_info["frame_inference_seconds"] + route_info["fusion_fit_seconds"]
        )
    np.testing.assert_array_equal(first.labels.array, second.labels.array)
    other = FrameRouteSegmenter(IntensityFrameSegmenter(low=0.3), fusion=fusion).segment_sweep(sweep, grid, cache=cache)
    assert other.extras["frame_route"]["fusion_cache"]["hit"] is False
    # The intensity reconstruction of the same sweep never reads a label entry.
    _, intensity = reconstruct(fusion, sweep, grid, cache=cache)
    assert intensity is not None and not intensity.hit
    assert cache_key(fusion, sweep, grid).key != record["key"]
