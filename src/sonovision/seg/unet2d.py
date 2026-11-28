"""Small 2D U-Net for per-frame thyroid segmentation, with the Otsu baseline (E8).

Ported from Tanish's benchmark harness, ``bench/segment2d.py``, layer for layer: the model, the
BCE + soft-Dice loss, batched thresholded prediction, the frame padding and the per-frame Otsu
threshold that ``scripts/segthy_segment2d.py`` trains and tests on SegThy. The script owns the
training loop and the report so that the pieces here stay reusable.

His harness also switched cuDNN off at import time because the DGX container lacked the training
kernels for convolutions; that is a ``--no-cudnn`` flag of the script now, not a module side effect.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sonovision.eval.volumetry import dice

__all__ = ["SIZE", "UNet", "conv_block", "dice", "loss_fn", "otsu", "pad_frames", "predict"]

#: Every frame is zero-padded to SIZE x SIZE pixels (about 61 x 61 mm at the 4x-downsampled 0.48 mm pixel).
SIZE = 128


def pad_frames(frames: np.ndarray, size: int = SIZE) -> np.ndarray:
    """Zero-pad a stack of frames ``[n, h, w]`` to ``[n, size, size]``, top-left aligned.

    Frames larger than ``size`` are rejected rather than cropped, so a different downsampling
    cannot silently drop thyroid pixels from the labels and the volumes derived from them.
    """
    if size % 8:
        raise ValueError("size must be a multiple of 8 (four pooling levels)")
    h, w = frames.shape[1], frames.shape[2]
    if h > size or w > size:
        raise ValueError(f"frames of {h} x {w} px exceed the {size} px window; pass a larger --size")
    out = np.zeros((len(frames), size, size), dtype=frames.dtype)
    out[:, :h, :w] = frames
    return out


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    """Two 3x3 convolutions with batch norm and ReLU."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Standard U-Net (Ronneberger et al. 2015), 4 levels, ``base`` channels at the top, one logit map out."""

    def __init__(self, base: int = 16) -> None:
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.down1, self.down2, self.down3 = conv_block(1, c[0]), conv_block(c[0], c[1]), conv_block(c[1], c[2])
        self.middle = conv_block(c[2], c[3])
        self.up3, self.dec3 = nn.ConvTranspose2d(c[3], c[2], 2, stride=2), conv_block(c[3], c[2])
        self.up2, self.dec2 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2), conv_block(c[2], c[1])
        self.up1, self.dec1 = nn.ConvTranspose2d(c[1], c[0], 2, stride=2), conv_block(c[1], c[0])
        self.head = nn.Conv2d(c[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d1 = self.down1(x)
        d2 = self.down2(F.max_pool2d(d1, 2))
        d3 = self.down3(F.max_pool2d(d2, 2))
        m = self.middle(F.max_pool2d(d3, 2))
        u3 = self.dec3(torch.cat([self.up3(m), d3], 1))
        u2 = self.dec2(torch.cat([self.up2(u3), d2], 1))
        u1 = self.dec1(torch.cat([self.up1(u2), d1], 1))
        return self.head(u1)  # logits


def loss_fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy + soft Dice (the usual pair for small structures)."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    soft_dice = (2 * inter + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    return bce + (1 - soft_dice.mean())


def predict(model: nn.Module, images: np.ndarray, device: str | torch.device = "cpu", batch: int = 64) -> np.ndarray:
    """Thresholded (0.5) sigmoid predictions ``[n, h, w]`` uint8 for a stack of frames ``[n, h, w]``."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            x = torch.tensor(images[i : i + batch, None], device=device)
            out.append((torch.sigmoid(model(x)) > 0.5).cpu().numpy()[:, 0])
    return np.concatenate(out).astype(np.uint8)


def otsu(images: np.ndarray) -> np.ndarray:
    """Otsu threshold on the scanned (non-zero) pixels of each frame (classic, no learning)."""
    out = np.zeros(images.shape, np.uint8)
    for i, img in enumerate(images):
        vals = img[img > 0]
        if len(vals) < 10:
            continue
        hist, edges = np.histogram(vals, bins=64)
        p = hist / hist.sum()
        w = np.cumsum(p)
        mu = np.cumsum(p * edges[:-1])
        between = (mu[-1] * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-12)
        out[i] = img > edges[np.argmax(between)]
    return out
