"""U-Net with a pretrained image encoder from segmentation-models-pytorch (``backbone: smp_unet``).

The encoder is built without weights (``encoder_weights=None``), so nothing is downloaded; ImageNet
weights come from a local torchvision state dict through
:func:`sonovision.seg.frame_models.weights.load_pretrained_encoder`. Encoders under a non-commercial
licence (the MiT / SegFormer family) are refused.
"""

from __future__ import annotations

from collections.abc import Sequence

from sonovision.seg.frame_models import Backbone

#: Encoder families whose weights or code are non-commercial; not used in this project.
REFUSED_ENCODER_PREFIXES = ("mit_",)


def build_smp_unet(
    encoder: str, num_classes: int, *, decoder_channels: Sequence[int] = (256, 128, 64, 32, 16)
) -> Backbone:
    if encoder.startswith(REFUSED_ENCODER_PREFIXES):
        raise ValueError(f"encoder {encoder!r} is under a non-commercial licence and is not used here")
    try:
        import segmentation_models_pytorch as smp
    except ImportError as exc:
        raise ImportError(
            "backbone smp_unet needs segmentation-models-pytorch; install sonovision[frames-pretrained]"
        ) from exc
    network = smp.Unet(
        encoder_name=encoder,
        encoder_depth=len(decoder_channels),
        encoder_weights=None,  # never downloaded; see frame_models/weights.py
        decoder_channels=tuple(int(c) for c in decoder_channels),
        in_channels=3,
        classes=num_classes,
    )
    # torchvision classification weights load as they are: smp's encoders drop the classifier head themselves.
    return Backbone(
        network,
        network_channels=3,
        divisor=2 ** len(decoder_channels),
        encoder=network.encoder,
        encoder_state=dict,
    )
