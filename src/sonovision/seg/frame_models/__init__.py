"""Networks of the 2D frame model (``model.backbone``), built by :func:`build_backbone`.

- ``dynunet2d``: the 2D MONAI DynUNet of the parity run, trained from scratch.
- ``smp_unet``: a U-Net with a pretrained image encoder (segmentation-models-pytorch; ResNet-34 by
  default). Optional extra ``frames-pretrained``.
- ``sam2_unet``: the SAM 2 Hiera encoder with a U-Net decoder, prompt-free. Optional extra ``medsam2``
  (it provides the ``sam2`` package).

Pretrained encoders take three channels. A model with one data channel replicates the frame; a 2.5D
model (three data channels) passes the frame and its two sweep neighbours. Nothing here downloads
weights: encoders are built untrained and :mod:`sonovision.seg.frame_models.weights` loads local files.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from torch import nn

BACKBONES = ("dynunet2d", "smp_unet", "sam2_unet")


@dataclass(frozen=True)
class Backbone:
    """A frame network: ``[B, network_channels, H, W]`` to logits ``[B, num_classes, H, W]``."""

    network: nn.Module
    #: Channels the network takes; 3 for pretrained RGB encoders (a single frame is replicated).
    network_channels: int
    #: Input sides must be multiples of this.
    divisor: int
    #: The pretrained part (its parameters can take their own learning rate); ``None``: trained from scratch.
    encoder: nn.Module | None = None
    #: Turns a loaded weight file into the encoder's state dict (module-level, so the model stays picklable).
    encoder_state: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None


def _dynunet2d(in_channels: int, num_classes: int, filters: Sequence[int], strides: Sequence[int]) -> Backbone:
    try:
        from monai.networks.nets import DynUNet
    except ImportError as exc:
        raise ImportError("MONAI is required for DynUNet; install sonovision[monai]") from exc
    network = DynUNet(
        spatial_dims=2,
        in_channels=in_channels,
        out_channels=num_classes,
        kernel_size=[3] * len(strides),
        strides=[int(s) for s in strides],
        upsample_kernel_size=[int(s) for s in strides[1:]],
        filters=list(filters),
        norm_name=("INSTANCE", {"affine": True}),
        deep_supervision=False,
        res_block=True,
    )
    return Backbone(network, in_channels, int(np.prod([int(s) for s in strides])))


def build_backbone(
    name: str,
    *,
    in_channels: int,
    num_classes: int,
    filters: Sequence[int] = (32, 64, 128, 256, 320),
    strides: Sequence[int] = (1, 2, 2, 2, 2),
    encoder: str | None = None,
    options: Mapping[str, Any] | None = None,
) -> Backbone:
    """Build ``name`` untrained. ``filters`` and ``strides`` belong to ``dynunet2d``; ``encoder`` and
    ``options`` (decoder width, a smaller Hiera for tests) to the pretrained-encoder networks."""
    options = dict(options or {})
    if name == "dynunet2d":
        if encoder is not None or options:
            raise ValueError("dynunet2d takes filters and strides, not encoder or backbone_options")
        return _dynunet2d(in_channels, num_classes, filters, strides)
    if name == "smp_unet":
        from sonovision.seg.frame_models.smp_unet import build_smp_unet

        return build_smp_unet(encoder or "resnet34", num_classes, **options)
    if name == "sam2_unet":
        from sonovision.seg.frame_models.sam2_unet import build_sam2_unet

        if encoder not in (None, "hiera_tiny"):
            raise ValueError("sam2_unet has one encoder, hiera_tiny; change its size through backbone_options")
        return build_sam2_unet(num_classes, **options)
    raise ValueError(f"backbone must be one of {BACKBONES}")
