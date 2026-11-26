"""MedSAM2 integration: pure helpers and orchestration with a stand-in predictor; real model behind markers."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from sonovision.data.types import Volume, VolumeGrid
from sonovision.seg.base import BoxPrompt
from sonovision.seg.medsam2 import (
    IMAGE_SIZE,
    MedSAM2Segmenter,
    bundled_config_path,
    largest_component,
    preprocess_frames,
    propagate_box,
)


def test_preprocess_matches_official_rgb_resize_and_normalisation():
    vol = np.linspace(0, 1, 5 * 6 * 7, dtype=np.float32).reshape(5, 6, 7)
    frames, uint8 = preprocess_frames(vol)
    assert frames.shape == (5, 3, IMAGE_SIZE, IMAGE_SIZE) and frames.dtype == torch.float32
    assert uint8.dtype == np.uint8 and uint8.max() == 255 and uint8.min() == 0
    # Grey input -> identical channels before normalisation; after normalisation they differ by ImageNet stats.
    raw = frames * torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) + torch.tensor([0.485, 0.456, 0.406]).view(
        1, 3, 1, 1
    )
    assert torch.allclose(raw[:, 0], raw[:, 1], atol=1e-6) and torch.allclose(raw[:, 1], raw[:, 2], atol=1e-6)
    assert torch.allclose(raw[0, 0, 0, 0], torch.tensor(0.0), atol=1e-6)
    with pytest.raises(ValueError):
        preprocess_frames(np.zeros((4, 4)))


def test_largest_component_keeps_one_blob():
    mask = np.zeros((6, 6, 6), bool)
    mask[0:3, 0:3, 0:3] = True
    mask[5, 5, 5] = True
    kept = largest_component(mask)
    assert kept.sum() == 27 and not kept[5, 5, 5]
    assert largest_component(np.zeros((2, 2, 2), bool)).sum() == 0


class FakePredictor:
    """Propagates a box as a cylinder that shrinks by one voxel per slice away from the key slice."""

    def __init__(self):
        self.calls = []

    def init_state(self, images, video_height, video_width, **kwargs):
        self.calls.append(("init", tuple(images.shape), video_height, video_width, kwargs))
        return {"n": images.shape[0], "h": video_height, "w": video_width, "box": None, "key": None}

    def reset_state(self, state):
        self.calls.append(("reset",))
        state["box"], state["key"] = None, None

    def add_new_points_or_box(self, inference_state, frame_idx, obj_id, box):
        self.calls.append(("box", frame_idx, obj_id, tuple(float(v) for v in box)))
        inference_state["box"], inference_state["key"] = box, frame_idx

    def propagate_in_video(self, state, reverse=False):
        key, n = state["key"], state["n"]
        frames = range(key, -1, -1) if reverse else range(key, n)
        for f in frames:
            shrink = abs(f - key)
            x0, y0, x1, y1 = state["box"]
            logits = torch.full((1, 1, state["h"], state["w"]), -1.0)
            if x1 - shrink > x0 + shrink and y1 - shrink > y0 + shrink:
                logits[0, 0, int(y0 + shrink) : int(y1 - shrink), int(x0 + shrink) : int(x1 - shrink)] = 1.0
            yield f, [1], logits


def test_propagate_box_unions_forward_and_backward_passes():
    fake = FakePredictor()
    state = fake.init_state(torch.zeros(7, 3, 8, 8), 10, 12)
    mask = propagate_box(fake, state, BoxPrompt(1, 3, 2, 1, 10, 9), (7, 10, 12))
    assert mask[3].sum() == 8 * 8 and mask[0].sum() == 2 * 2 and mask[6].sum() == 2 * 2
    kinds = [c[0] for c in fake.calls]
    assert kinds.count("reset") == 2 and kinds.count("box") == 2


def test_segmenter_orchestration_with_stand_in_predictor():
    grid = VolumeGrid((7, 10, 12), (1.0, 1.0, 1.0))
    volume = Volume(np.random.default_rng(0).random((7, 10, 12), dtype=np.float32), grid)
    fake = FakePredictor()
    seg = MedSAM2Segmenter(predictor=fake, device="cpu", class_names={1: "kidney", 2: "cyst"})
    assert seg.requires_prompts and seg.info.status.value == "faithful_integration"
    with pytest.raises(ValueError, match="requires at least one BoxPrompt"):
        seg.segment(volume)
    result = seg.segment(volume, [BoxPrompt(1, 3, 2, 1, 10, 9), BoxPrompt(2, 3, 4, 3, 8, 7)])
    labels = result.labels.array
    assert labels.dtype == np.uint8 and set(np.unique(labels)) == {0, 1}, "earlier prompt keeps precedence on overlap"
    assert result.labels.grid.same_geometry(grid) and result.extras["voxels_per_prompt_label"][2] == 0
    assert fake.calls[0][1] == (7, 3, IMAGE_SIZE, IMAGE_SIZE) and fake.calls[0][2:4] == (10, 12)
    with pytest.raises(ValueError, match="not in class_names"):
        seg.segment(volume, [BoxPrompt(5, 3, 2, 1, 10, 9)])
    with pytest.raises(ValueError, match="outside"):
        seg.segment(volume, [BoxPrompt(1, 9, 2, 1, 10, 9)])


def test_bundled_config_and_checkpoint_requirements():
    assert bundled_config_path().is_file()
    with pytest.raises(ValueError, match="checkpoint_path"):
        MedSAM2Segmenter()
    with pytest.raises(FileNotFoundError):
        MedSAM2Segmenter(checkpoint_path="/nonexistent/MedSAM2.pt")


@pytest.mark.gpu
@pytest.mark.external
def test_real_medsam2_segments_a_bright_blob():
    """Needs SONOVISION_MEDSAM2_CHECKPOINT and a CUDA device; verifies the official model loads and tracks."""
    path = os.environ.get("SONOVISION_MEDSAM2_CHECKPOINT")
    if not path or not Path(path).is_file() or not torch.cuda.is_available():
        pytest.skip("MedSAM2 checkpoint or CUDA unavailable")
    grid = VolumeGrid((12, 96, 96), (1.0, 1.0, 1.0))
    rng = np.random.default_rng(1)
    vol = rng.random((12, 96, 96), dtype=np.float32) * 0.2
    zz, yy, xx = np.mgrid[:12, :96, :96]
    blob = ((zz - 6) / 5.0) ** 2 + ((yy - 48) / 25.0) ** 2 + ((xx - 48) / 25.0) ** 2 <= 1.0
    vol[blob] += 0.6
    seg = MedSAM2Segmenter(checkpoint_path=path, device="cuda")
    result = seg.segment(Volume(vol, grid), [BoxPrompt(1, 6, 18, 18, 78, 78)])
    pred = result.labels.array > 0
    dice = 2 * (pred & blob).sum() / (pred.sum() + blob.sum())
    assert dice > 0.7, dice
