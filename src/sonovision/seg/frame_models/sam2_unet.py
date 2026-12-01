"""SAM 2 Hiera encoder with a U-Net decoder, prompt-free (``backbone: sam2_unet``).

In the style of SAM2-UNet (Xiong et al., arXiv 2408.08870): the Hiera trunk of SAM 2 gives four
feature maps (strides 4, 8, 16 and 32) and a U-Net decoder turns them into logits at the input size.
Simplified against the paper: the encoder is fine-tuned whole (no adapters), the skip connections use
1x1 convolutions (no receptive-field blocks) and there is no deep supervision. No prompt, memory or
mask decoder of SAM 2 is used, so the model sees images only.

The trunk is built untrained here. Its weights come from a local SAM 2.1 or MedSAM2 checkpoint
(``image_encoder.trunk.*``) through :func:`sonovision.seg.frame_models.weights.load_pretrained_encoder`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from sonovision.seg.frame_models import Backbone

#: Hiera-Tiny as configured in SAM 2.1 (``sam2.1_hiera_t.yaml``); MedSAM2 uses the same trunk.
HIERA_TINY: dict[str, Any] = {
    "embed_dim": 96,
    "num_heads": 1,
    "stages": (1, 2, 7, 2),
    "global_att_blocks": (5, 7, 9),
    "window_pos_embed_bkg_spatial_size": (7, 7),
    "window_spec": (8, 4, 14, 7),
}
TRUNK_PREFIX = "image_encoder.trunk."


def _hiera_class() -> Any:
    """SAM 2's Hiera class, imported without leaving global Hydra state behind.

    ``sam2/__init__.py`` initialises the global Hydra with its own config module when nothing has yet.
    Under a SonoVision command Hydra is already ours and stays so; in a test, a script or a notebook the
    import would leave SAM 2's Hydra in place and break the next ``initialize_config_dir``. Only the class
    is needed here, so that state is cleared again when this import created it.
    """
    from hydra.core.global_hydra import GlobalHydra

    ours = GlobalHydra.instance().is_initialized()
    try:
        from sam2.modeling.backbones.hieradet import Hiera
    except ImportError as exc:
        raise ImportError("backbone sam2_unet needs the sam2 package; install sonovision[medsam2]") from exc
    finally:
        if not ours and GlobalHydra.instance().is_initialized():
            GlobalHydra.instance().clear()
    return Hiera


def _block(channels_in: int, channels_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(channels_out, channels_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(inplace=True),
    )


class Sam2UNet(nn.Module):
    """Hiera trunk and a three-step U-Net decoder; logits at the input size."""

    def __init__(self, num_classes: int, hiera: Mapping[str, Any], decoder_channels: int = 64) -> None:
        super().__init__()
        self.trunk = _hiera_class()(**{key: tuple(v) if isinstance(v, list) else v for key, v in hiera.items()})
        # channel_list is deepest first; reverse it to stride order 4, 8, 16, 32.
        channels = list(self.trunk.channel_list)[::-1]
        if len(channels) != 4:
            raise ValueError("the Hiera trunk must have four stages")
        # Three 2x poolings after the stride-4 patch embedding, and the windowed position embedding tiles
        # the stride-4 map in windows of window_spec[0].
        self.divisor = math.lcm(32, 4 * int(self.trunk.window_spec[0]))
        self.lateral = nn.ModuleList(nn.Conv2d(c, decoder_channels, 1) for c in channels)
        self.up = nn.ModuleList(_block(2 * decoder_channels, decoder_channels) for _ in range(3))
        self.head = nn.Conv2d(decoder_channels, num_classes, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features = [lateral(f) for lateral, f in zip(self.lateral, self.trunk(image), strict=True)]
        x = features[3]
        for step, skip in zip(self.up, features[2::-1], strict=True):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = step(torch.cat([x, skip], dim=1))
        return F.interpolate(self.head(x), size=image.shape[-2:], mode="bilinear", align_corners=False)


def trunk_state(state: Mapping[str, Any]) -> dict[str, Any]:
    """The Hiera trunk's weights of a SAM 2 / MedSAM2 checkpoint (``{"model": ...}`` or a bare state dict)."""
    model = state.get("model", state)
    trunk = {key[len(TRUNK_PREFIX) :]: value for key, value in model.items() if key.startswith(TRUNK_PREFIX)}
    if not trunk:
        raise ValueError(f"the checkpoint has no {TRUNK_PREFIX}* weights: not a SAM 2 image-encoder checkpoint")
    return trunk


def build_sam2_unet(
    num_classes: int, *, hiera: Mapping[str, Any] | None = None, decoder_channels: int = 64
) -> Backbone:
    network = Sam2UNet(num_classes, {**HIERA_TINY, **dict(hiera or {})}, int(decoder_channels))
    return Backbone(
        network, network_channels=3, divisor=network.divisor, encoder=network.trunk, encoder_state=trunk_state
    )
