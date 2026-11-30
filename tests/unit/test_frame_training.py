"""2D frame model for the frames route: shared loss, data boundaries (train/val only), training, inference."""

import pytest
import torch
from torch.nn import functional as F

from sonovision.training.seg_module import masked_dice_ce


def _reference_loss(logits, target, num_classes, loss="dice_ce", dice_weight=1.0, ce_weight=1.0):
    """The 3D module's loss as it was before the extraction (per-sample Dice)."""
    valid = target >= 0
    if not valid.any():
        return logits.sum() * 0.0
    result = logits.sum() * 0.0
    if loss in {"ce", "dice_ce"}:
        result = result + F.cross_entropy(logits, target[:, 0], ignore_index=-1) * (
            ce_weight if loss == "dice_ce" else 1.0
        )
    if loss in {"dice", "dice_ce"}:
        probabilities = torch.softmax(logits, dim=1) * valid
        one_hot = F.one_hot(target[:, 0].clamp(min=0), num_classes).movedim(-1, 1) * valid
        dims = tuple(range(2, logits.ndim))
        dice = (2 * (probabilities * one_hot).sum(dims) + 1e-5) / (probabilities.sum(dims) + one_hot.sum(dims) + 1e-5)
        result = result + (1 - dice[:, 1:].mean()) * (dice_weight if loss == "dice_ce" else 1.0)
    return result


@pytest.mark.parametrize("shape", [(3, 2, 5, 6, 7), (4, 2, 9, 8)])
@pytest.mark.parametrize("loss", ["dice_ce", "dice", "ce"])
def test_shared_loss_matches_the_3d_module_loss_in_2d_and_3d(shape, loss):
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(shape, generator=generator)
    target = torch.randint(-1, 2, (shape[0], 1, *shape[2:]), generator=generator)
    expected = _reference_loss(logits, target, 2, loss, 0.7, 1.3)
    actual = masked_dice_ce(logits, target, num_classes=2, loss=loss, dice_weight=0.7, ce_weight=1.3)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_batch_dice_pools_over_the_batch():
    logits = torch.full((2, 2, 4, 4), -4.0)
    logits[:, 1] = 4.0  # predicts foreground everywhere
    target = torch.zeros((2, 1, 4, 4), dtype=torch.long)
    target[0, 0, :2] = 1  # sample 0 half foreground, sample 1 empty
    per_sample = masked_dice_ce(logits, target, num_classes=2, loss="dice")
    pooled = masked_dice_ce(logits, target, num_classes=2, loss="dice", batch_dice=True)
    probability = torch.sigmoid(torch.tensor(8.0))  # softmax foreground of a logit gap of 8
    expected_pooled = 1 - (2 * 8 * probability + 1e-5) / (32 * probability + 8 + 1e-5)
    torch.testing.assert_close(pooled, expected_pooled)
    assert per_sample > pooled  # the empty sample's own Dice is ~0 per sample
    assert masked_dice_ce(logits, torch.full_like(target, -1), num_classes=2) == 0
