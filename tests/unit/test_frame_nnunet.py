"""nnU-Net 2D frame segmenter: images only, lattice-shaped probabilities, provenance (stub predictor, no nnunetv2)."""

import json
from dataclasses import replace

import numpy as np
import pytest

from sonovision.data.datasets.synthetic import SyntheticSweepDataset
from sonovision.recon.compounding import CompoundingReconstructor
from sonovision.seg.frame_nnunet import NnUNetFrameSegmenter
from sonovision.seg.fusion import FrameRouteSegmenter


class StubModel:
    """The NnUNetModel interface with a deterministic "network": per-case z-score, then a sigmoid."""

    is_2d, num_classes = True, 2
    training_subjects = frozenset({"k1", "k2"})

    def __init__(self, model_dir, sha="a" * 64):
        self.model_dir, self.sha, self.calls = model_dir, sha, []

    def describe(self):
        return {
            "model_dir": str(self.model_dir),
            "trainer": "nnUNetTrainer_250epochs_lateralMirror",
            "plans": "nnUNetResEncUNetMPlans",
            "configuration": "2d",
            "folds": ["0"],
            "checkpoints_sha256": {f"{self.model_dir}/fold_0/checkpoint_final.pth": self.sha},
            "test_time_mirroring": True,
            "mirror_axes": [1],
            "tile_step_size": 0.5,
        }

    def predict_frame_stack(self, frames, spacing_rc):
        self.calls.append((frames.shape, tuple(spacing_rc)))
        # Per frame, like NnUNetModel: every frame is its own case with its own z-score.
        mean = frames.mean(axis=(1, 2), keepdims=True)
        foreground = 1.0 / (1.0 + np.exp(-(frames - mean) / (frames.std(axis=(1, 2), keepdims=True) + 1e-6)))
        return np.stack([1.0 - foreground, foreground]).astype(np.float32)


def _case():
    return SyntheticSweepDataset(
        n_subjects=1,
        base_seed=1,
        phantom={"shape_zyx": (16, 16, 16), "organ_radii_mm": (5, 5, 5)},
        frames={"shape_hw": (18, 14), "spacing_rc": (1, 1), "probe_offset_mm": 2},
        sweeps=[{"n_frames": 5, "extent_mm": 10}],
    ).load("synthetic_000001")


def test_frames_are_predicted_one_case_each_on_the_lattice_and_masks_are_refused(tmp_path):
    (tmp_path / "plans.json").write_text(json.dumps({"plans_name": "nnUNetResEncUNetMPlans"}))
    model = StubModel(tmp_path)
    segmenter = NnUNetFrameSegmenter(predictor=model, checkpoint="checkpoint_best.pth")
    case = _case()
    with pytest.raises(ValueError, match="C3"):
        segmenter.predict_frames(case.sweep)
    assert not model.calls
    sweep = replace(case.sweep, masks=None, labels=None, metadata={})
    probabilities = segmenter.predict_frames(sweep)
    assert probabilities.shape == sweep.images.shape and probabilities.dtype == np.float32
    assert probabilities.min() >= 0 and probabilities.max() <= 1
    # The whole stack goes to the model once, with the sweep's pixel size; it predicts frame by frame.
    assert model.calls == [((len(sweep), 18, 14), (1.0, 1.0))]
    expected = model.predict_frame_stack(sweep.images[2:3], sweep.spacing_rc)[1, 0]
    np.testing.assert_array_equal(probabilities[2], expected)
    described = segmenter.describe()
    for key in ("trainer", "plans", "configuration", "folds", "checkpoints_sha256", "plans_sha256", "nnunetv2"):
        assert key in described
    # A file name, not a path: tools must not look for a training run beside it.
    assert described["checkpoint_name"] == "checkpoint_best.pth" and "checkpoint" not in described
    assert described["mirror_axes"] == [1]
    assert len(described["plans_sha256"]) == 64 and described["fingerprint"] == segmenter.fingerprint
    json.dumps(described)  # recorded in run metadata
    # Another checkpoint is another model: fused volumes are never reused across them.
    assert NnUNetFrameSegmenter(predictor=StubModel(tmp_path, "b" * 64)).fingerprint != segmenter.fingerprint


def test_route_exposes_training_subjects_and_refuses_unfit_models(tmp_path):
    route = FrameRouteSegmenter(NnUNetFrameSegmenter(predictor=StubModel(tmp_path)))
    assert route.training_subjects == frozenset({"k1", "k2"})
    assert route.info.name == "frame_nnunet2d+compounding_fusion"
    case = _case()
    sweep = replace(case.sweep, masks=None, labels=None, metadata={})
    grid = CompoundingReconstructor(grid_spacing_xyz=(1.6, 1.6, 1.6), kernel_radius_mm=2.4).fit(sweep).volume.grid
    result = route.segment_sweep(sweep, grid)
    assert result.labels.array.shape == grid.shape_zyx
    volume_model = StubModel(tmp_path)
    volume_model.is_2d = False
    with pytest.raises(ValueError, match="2d nnU-Net model"):
        NnUNetFrameSegmenter(predictor=volume_model)
    with pytest.raises(ValueError, match="model_dir"):
        NnUNetFrameSegmenter()
