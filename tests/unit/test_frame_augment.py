"""Frame augmentation: depth is never flipped, zero-fill stays zero, targets stay labels, draws are seeded."""

import numpy as np
import pytest
import torch

from sonovision.training.frame_augment import FrameAugment

V2 = {
    "lateral_flip": 0.5,
    "gain": [0.75, 1.33],
    "gamma": [0.7, 1.5],
    "tgc_ramp": 0.2,
    "blur_sigma_px": 1.0,
    "blur_probability": 0.2,
    "speckle_sigma": 0.05,
    "speckle_probability": 0.3,
    "rotation_deg": 15.0,
    "scale": [0.9, 1.1],
    "translation_px": 8.0,
}


def _frame(channels=1):
    generator = torch.Generator().manual_seed(0)
    image = 0.2 + 0.6 * torch.rand((channels, 40, 32), generator=generator)
    image[:, :, :4] = 0.0  # zero-fill outside the scanned volume
    target = torch.zeros((1, 40, 32), dtype=torch.uint8)
    target[0, 10:30, 8:24] = 1
    return image, target


def _rng(index=0):
    return np.random.default_rng(np.random.SeedSequence([7, 0, index]))


def test_default_is_the_parity_recipe_and_its_first_draw_is_the_flip():
    image, target = _frame()
    augment = FrameAugment()
    assert augment == FrameAugment.from_config({"lateral_flip": 0.5}) and FrameAugment.from_config(None) is None
    flipped = 0
    for index in range(40):
        out, out_target = augment(image, target, _rng(index))
        expect_flip = _rng(index).random() < 0.5  # exactly the parity run's draw
        flipped += expect_flip
        torch.testing.assert_close(out, torch.flip(image, (-1,)) if expect_flip else image, rtol=0, atol=0)
        assert torch.equal(out_target, torch.flip(target, (-1,)) if expect_flip else target)
    assert 5 < flipped < 35


def test_full_recipe_is_seeded_keeps_zero_fill_and_binary_targets():
    image, target = _frame(channels=3)
    augment = FrameAugment.from_config(V2)
    changed = 0
    for index in range(30):
        out, out_target = augment(image, target, _rng(index))
        again, again_target = augment(image, target, _rng(index))
        torch.testing.assert_close(out, again, rtol=0, atol=0)
        assert torch.equal(out_target, again_target)
        assert out.shape == image.shape and out.dtype == image.dtype and out_target.dtype == target.dtype
        assert out.min() >= 0 and out.max() <= 1 and torch.isfinite(out).all()
        assert set(out_target.unique().tolist()) <= {0, 1}
        changed += not torch.equal(out, image)
    assert changed == 30
    # Intensity transforms alone never light up zero-fill (blur included).
    intensity = FrameAugment(
        lateral_flip=0.0,
        gain=(0.75, 1.33),
        gamma=(0.7, 1.5),
        tgc_ramp=0.2,
        blur_sigma_px=1.0,
        blur_probability=1.0,
        speckle_sigma=0.05,
        speckle_probability=1.0,
    )
    for index in range(10):
        out, out_target = intensity(image, target, _rng(index))
        assert torch.count_nonzero(out[:, :, :4]) == 0 and torch.equal(out_target, target)
        assert not torch.equal(out, image)


def test_depth_is_never_flipped_and_rotation_stays_inside_its_bound():
    augment = FrameAugment.from_config(V2)
    angles = [augment.draw_affine(_rng(index))[0] for index in range(500)]
    assert max(abs(a) for a in angles) <= 15.0 and max(angles) > 10 and min(angles) < -10
    # A frame brighter at the top stays brighter at the top under every draw (no depth flip, |rotation| < 90).
    image = torch.linspace(1.0, 0.1, 40).view(1, 40, 1).repeat(1, 1, 32)
    target = torch.zeros((1, 40, 32), dtype=torch.uint8)
    geometric = FrameAugment(rotation_deg=15.0, scale=(0.9, 1.1), translation_px=8.0)
    for index in range(50):
        out, _ = geometric(image, target, _rng(index))
        assert out[0, 8:16, 12:20].mean() > out[0, 24:32, 12:20].mean()
    with pytest.raises(ValueError, match="invert depth"):
        FrameAugment(rotation_deg=90.0)
    # null turns a setting off, for scalars as for ranges.
    off = FrameAugment.from_config({"lateral_flip": None, "tgc_ramp": None, "rotation_deg": None, "gain": None})
    assert off.lateral_flip == 0.0 and off.tgc_ramp == 0.0 and not off.geometric
    with pytest.raises(ValueError, match="must be a number or null"):
        FrameAugment.from_config({"tgc_ramp": "strong"})
    with pytest.raises(ValueError, match="unknown augmentation"):
        FrameAugment.from_config({"depth_flip": 0.5})
    with pytest.raises(ValueError):
        FrameAugment(gain=(1.2, 0.8))


def test_affine_moves_image_and_target_together():
    image = torch.zeros((1, 40, 32))
    image[0, 10:30, 8:24] = 1.0
    target = (image > 0).to(torch.uint8)
    shift = FrameAugment(lateral_flip=0.0, translation_px=6.0)
    for index in range(10):
        out, out_target = shift(image, target, _rng(index))
        agreement = ((out > 0.5) == (out_target > 0)).float().mean()
        assert agreement > 0.97  # bilinear edges only
