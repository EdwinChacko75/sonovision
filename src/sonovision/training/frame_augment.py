"""Training augmentation for 2D ultrasound frames ``[rows = depth, cols = lateral]``.

The default is the parity recipe: a lateral flip with probability 0.5 and nothing else. The other
transforms are off until configured (``training.aug`` in the Hydra config) and follow nnU-Net's
intensity family so the Lightning models and the nnU-Net 2D model differ by model, not augmentation:
gain, gamma, a depth gain ramp (time-gain compensation), Gaussian blur, multiplicative speckle, and
one rotation/scale/translation.

Rules that hold for every setting:

- Depth is never flipped (attenuation and shadowing are ordered along depth), and the rotation bound
  must stay below 90 degrees.
- Zero-fill stays zero: a pixel that is exactly 0 after the geometric step (outside the scanned
  volume, or moved in from outside the frame) is 0 in the output.
- Targets are resampled with nearest neighbour, so they keep their label values.
- Every draw comes from the generator passed in, so a ``(seed, epoch, index)`` generator reproduces
  the sample. The flip is the first draw, which keeps the flip-only recipe identical to the parity run.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F


def _range(value: Any, name: str, *, positive: bool = True) -> tuple[float, float] | None:
    if value is None:
        return None
    try:
        low, high = (float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be null or [low, high]") from exc
    if not (np.isfinite(low) and np.isfinite(high)) or low > high or (positive and low <= 0):
        raise ValueError(f"{name} must be a finite range low <= high" + (" of positive values" if positive else ""))
    return (low, high)


_SCALARS = (
    "lateral_flip",
    "tgc_ramp",
    "blur_sigma_px",
    "blur_probability",
    "speckle_sigma",
    "speckle_probability",
    "rotation_deg",
    "translation_px",
)


@dataclass(frozen=True)
class FrameAugment:
    """One seeded augmentation of a frame ``[C, H, W]`` in ``[0, 1]`` and its target ``[1, H, W]``."""

    lateral_flip: float = 0.5
    gain: tuple[float, float] | None = None
    gamma: tuple[float, float] | None = None
    tgc_ramp: float = 0.0
    blur_sigma_px: float = 0.0
    blur_probability: float = 0.0
    speckle_sigma: float = 0.0
    speckle_probability: float = 0.0
    rotation_deg: float = 0.0
    scale: tuple[float, float] | None = None
    translation_px: float = 0.0

    def __post_init__(self) -> None:
        for name in _SCALARS:  # null in the config means off, as it does for the ranges
            value = getattr(self, name)
            if value is None:
                object.__setattr__(self, name, 0.0)
            elif isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number or null")
        object.__setattr__(self, "gain", _range(self.gain, "gain"))
        object.__setattr__(self, "gamma", _range(self.gamma, "gamma"))
        object.__setattr__(self, "scale", _range(self.scale, "scale"))
        for name in ("lateral_flip", "blur_probability", "speckle_probability"):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be a probability in [0, 1]")
        for name in ("blur_sigma_px", "speckle_sigma", "translation_px"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be non-negative and finite")
        if not np.isfinite(self.tgc_ramp) or not 0.0 <= self.tgc_ramp < 1.0:
            raise ValueError("tgc_ramp must be in [0, 1)")
        if not np.isfinite(self.rotation_deg) or not 0.0 <= self.rotation_deg < 90.0:
            raise ValueError("rotation_deg must be in [0, 90): a larger rotation can invert depth")

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | FrameAugment | None) -> FrameAugment | None:
        """``None`` (no augmentation), an instance, or a mapping of the fields (unknown keys are an error)."""
        if config is None or isinstance(config, FrameAugment):
            return config
        known = {f.name for f in fields(cls)}
        unknown = set(config) - known
        if unknown:
            raise ValueError(f"unknown augmentation settings {sorted(unknown)}; known: {sorted(known)}")
        return cls(**{str(key): value for key, value in config.items()})

    def describe(self) -> dict[str, Any]:
        return {key: list(value) if isinstance(value, tuple) else value for key, value in asdict(self).items()}

    @property
    def geometric(self) -> bool:
        return self.rotation_deg > 0 or self.scale is not None or self.translation_px > 0

    def draw_affine(self, rng: np.random.Generator) -> tuple[float, float, float, float]:
        """Rotation (degrees), scale and translation (columns, rows in pixels) of one sample."""
        angle = float(rng.uniform(-self.rotation_deg, self.rotation_deg)) if self.rotation_deg > 0 else 0.0
        scale = float(rng.uniform(*self.scale)) if self.scale is not None else 1.0
        shift = self.translation_px
        tx, ty = (float(v) for v in rng.uniform(-shift, shift, size=2)) if shift > 0 else (0.0, 0.0)
        return angle, scale, tx, ty

    def __call__(
        self, image: torch.Tensor, target: torch.Tensor, rng: np.random.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if image.ndim != 3 or target.ndim != 3 or image.shape[1:] != target.shape[1:]:
            raise ValueError("expected image [C, H, W] and target [1, H, W] on one lattice")
        # First draw: the lateral (column) flip. Depth is never flipped.
        if self.lateral_flip > 0 and rng.random() < self.lateral_flip:
            image, target = torch.flip(image, (-1,)), torch.flip(target, (-1,))
        if self.geometric:
            image, target = _affine(image, target, *self.draw_affine(rng))
        if not self._intensity:
            return image, target
        fill = image == 0
        image = image.clone()
        if self.gamma is not None:
            image = image.clamp(0.0, 1.0) ** float(rng.uniform(*self.gamma))
        if self.gain is not None:
            image = image * float(rng.uniform(*self.gain))
        if self.tgc_ramp > 0:
            slope = float(rng.uniform(-self.tgc_ramp, self.tgc_ramp))
            ramp = 1.0 + slope * torch.linspace(-1.0, 1.0, image.shape[1], dtype=image.dtype)
            image = image * ramp[None, :, None]
        if self.blur_probability > 0 and self.blur_sigma_px > 0 and rng.random() < self.blur_probability:
            image = _gaussian_blur(image, float(rng.uniform(0.0, self.blur_sigma_px)))
        if self.speckle_probability > 0 and self.speckle_sigma > 0 and rng.random() < self.speckle_probability:
            noise = rng.standard_normal(tuple(image.shape), dtype=np.float32)
            image = image * (1.0 + self.speckle_sigma * torch.from_numpy(noise).to(image.dtype))
        image = image.clamp(0.0, 1.0)
        return torch.where(fill, torch.zeros_like(image), image), target

    @property
    def _intensity(self) -> bool:
        return (
            self.gain is not None
            or self.gamma is not None
            or self.tgc_ramp > 0
            or (self.blur_probability > 0 and self.blur_sigma_px > 0)
            or (self.speckle_probability > 0 and self.speckle_sigma > 0)
        )


def _affine(
    image: torch.Tensor, target: torch.Tensor, angle_deg: float, scale: float, tx: float, ty: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate about the frame centre, scale and shift; bilinear image, nearest target, zeros outside."""
    height, width = image.shape[-2:]
    cos, sin = math.cos(math.radians(angle_deg)) / scale, math.sin(math.radians(angle_deg)) / scale
    # Output pixel -> input pixel, in normalised [-1, 1] coordinates of a non-square frame.
    theta = torch.tensor(
        [
            [cos, sin * height / width, -(2.0 / width) * (cos * tx + sin * ty)],
            [-sin * width / height, cos, -(2.0 / height) * (-sin * tx + cos * ty)],
        ],
        dtype=torch.float32,
    )[None]
    grid = F.affine_grid(theta, [1, 1, height, width], align_corners=False)
    moved = F.grid_sample(image[None].float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
    labels = F.grid_sample(target[None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)[0]
    return moved.to(image.dtype), labels.round().to(target.dtype)


def _gaussian_blur(image: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma < 0.1:
        return image
    radius = max(1, math.ceil(3.0 * sigma))
    offsets = torch.arange(-radius, radius + 1, dtype=image.dtype)
    kernel = torch.exp(-0.5 * (offsets / sigma) ** 2)
    kernel = kernel / kernel.sum()
    channels = image.shape[0]
    padded = F.pad(image[None], (radius, radius, radius, radius), mode="replicate")
    rows = F.conv2d(padded, kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1), groups=channels)
    return F.conv2d(rows, kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1), groups=channels)[0]
