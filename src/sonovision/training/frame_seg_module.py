"""The 2D frame model of the frames route in Lightning: one module, several networks.

``backbone`` picks the network (:mod:`sonovision.seg.frame_models`): the 2D MONAI DynUNet of the parity
run (``dynunet2d``, the default, trained from scratch), a U-Net with a pretrained image encoder
(``smp_unet``) or the SAM 2 Hiera encoder with a U-Net decoder (``sam2_unet``). None of them is official
nnU-Net: architecture, loss and optimisation are explicit settings, with no fingerprinting, planning,
cross-validation, ensembling or post-processing. The official nnU-Net ``2d`` model is trained with
``sonovision-nnunet`` instead.

Whatever the network, the module maps frames ``[B, C, H, W]`` on the frame lattice to logits on the same
lattice. ``C`` is ``in_channels``: 1 (the frame) or 3 (the frame and its two sweep neighbours, 2.5D).
``input_policy`` says how frames reach the network:

- ``native``: zero-pad right and bottom to the network's stride multiple, crop the logits back.
- ``pad_square_resize``: zero-pad to a square, resize to ``input_size``, and resize and crop the logits
  back. The padding is cropped away before the loss, so it is never a target.

The checkpoint records the frame lattice it was trained on (``frame_shape_hw``, ``frame_spacing_rc``);
inference refuses other lattices instead of resampling. Pretrained weights are loaded from a local file
by :meth:`FrameSegmentationModule.load_pretrained` before training, and their provenance is kept in
``hparams["pretrained_weights"]``. Loading a checkpoint never needs that file.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch
from torch.nn import functional as F

from sonovision.recon.base import IntegrationStatus, MethodInfo
from sonovision.seg.frame_models import BACKBONES, build_backbone
from sonovision.seg.frame_models.weights import PretrainedWeights, load_pretrained_encoder
from sonovision.training.seg_module import masked_dice_ce

NORMALISATIONS = ("none", "zscore", "imagenet")
INPUT_POLICIES = ("native", "pad_square_resize")
SCHEDULES = ("none", "cosine")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DYNUNET_INFO = MethodInfo(
    name="frame_dynunet",
    status=IntegrationStatus.ADAPTED,
    reference="MONAI DynUNet, 2D, per-frame ultrasound segmentation",
    official_code="https://github.com/Project-MONAI/MONAI",
    notes="Configurable 2D DynUNet in Lightning; not an official nnU-Net reproduction.",
)


def frame_model_info(
    backbone: str, encoder: str | None = None, pretrained_weights: Mapping[str, Any] | None = None
) -> MethodInfo:
    """Provenance of a frame model: the network family and, if any, the pretrained weights it started from."""
    if backbone == "dynunet2d":
        return DYNUNET_INFO
    weights = "trained from scratch"
    if pretrained_weights:
        research = "; research use only" if pretrained_weights.get("research_only") else ""
        source = f"{pretrained_weights.get('name')} ({pretrained_weights.get('licence')}{research})"
        # "Initialised from" only once the file has been loaded into the encoder (load_pretrained).
        loaded = bool(pretrained_weights.get("loaded"))
        weights = f"encoder initialised from {source}" if loaded else f"configured for {source}, weights not loaded"
    if backbone == "smp_unet":
        name = encoder or "resnet34"
        return MethodInfo(
            name=f"frame_{name.replace('-', '_')}_unet",
            status=IntegrationStatus.ADAPTED,
            reference=f"U-Net (Ronneberger et al., MICCAI 2015) with a {name} image encoder, per-frame ultrasound",
            official_code="https://github.com/qubvel-org/segmentation_models.pytorch",
            notes=f"segmentation-models-pytorch U-Net in Lightning; {weights}.",
        )
    if backbone == "sam2_unet":
        return MethodInfo(
            name="frame_sam2_unet",
            status=IntegrationStatus.ADAPTED,
            reference="SAM2-UNet (Xiong et al., arXiv 2408.08870): SAM 2 Hiera encoder with a U-Net decoder",
            official_code="https://github.com/WZH0120/SAM2-UNet",
            notes=(
                "Prompt-free and simplified against the paper (encoder fine-tuned whole, no adapters, "
                f"receptive-field blocks or deep supervision); {weights}."
            ),
        )
    raise ValueError(f"backbone must be one of {BACKBONES}")


def normalise_frames(images: torch.Tensor, mode: str) -> torch.Tensor:
    """``none`` keeps the [0, 1] frames the compounder sees; ``zscore`` standardises each frame over its
    non-zero (scanned) pixels and keeps zero-fill at zero; ``imagenet`` applies the ImageNet channel mean
    and standard deviation to three-channel input."""
    if mode == "none":
        return images
    if mode == "imagenet":
        if images.shape[-3] != 3:
            raise ValueError("imagenet normalisation needs three channels")
        mean = images.new_tensor(IMAGENET_MEAN).view(3, 1, 1)
        return (images - mean) / images.new_tensor(IMAGENET_STD).view(3, 1, 1)
    if mode != "zscore":
        raise ValueError(f"normalisation must be one of {NORMALISATIONS}")
    scanned = images != 0
    count = scanned.sum(dim=(-2, -1), keepdim=True).clamp(min=1)
    mean = (images * scanned).sum(dim=(-2, -1), keepdim=True) / count
    var = (((images - mean) * scanned) ** 2).sum(dim=(-2, -1), keepdim=True) / count
    return torch.where(scanned, (images - mean) / var.sqrt().clamp(min=1e-6), torch.zeros_like(images))


class FrameSegmentationModule(pl.LightningModule):
    """Train a frame network on ``image [B,C,H,W]`` with class targets ``[B,1,H,W]`` (``-1`` ignored).

    Validation accumulates over the epoch: ``val/dice2d_pooled`` (foreground Dice pooled over every
    validation pixel), ``val/empty_frame_fp_rate`` (share of pixels predicted foreground on frames
    whose mask is empty, the frames past the kidney poles) and ``val/loss``; training logs
    ``train/loss`` and ``train/dice2d_pooled`` on the augmented batches.
    """

    info = DYNUNET_INFO

    def __init__(
        self,
        frame_shape_hw: Sequence[int],
        frame_spacing_rc: Sequence[float],
        num_classes: int = 2,
        filters: Sequence[int] = (32, 64, 128, 256, 320),
        strides: Sequence[int] = (1, 2, 2, 2, 2),
        loss: str = "dice_ce",
        batch_dice: bool = False,
        normalisation: str = "none",
        optimizer: str = "adamw",
        learning_rate: float = 5e-4,
        weight_decay: float = 1e-5,
        dice_weight: float = 1.0,
        ce_weight: float = 1.0,
        class_names: Mapping[int, str] | None = None,
        backbone: str = "dynunet2d",
        in_channels: int = 1,
        encoder: str | None = None,
        backbone_options: Mapping[str, Any] | None = None,
        input_policy: str = "native",
        input_size: int | None = None,
        encoder_learning_rate: float | None = None,
        schedule: str = "none",
        pretrained_weights: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if num_classes != 2:
            raise ValueError("the frames route fuses one foreground probability: num_classes must be 2")
        if len(frame_shape_hw) != 2 or any(int(n) < 1 for n in frame_shape_hw):
            raise ValueError("frame_shape_hw must be two positive integers")
        if len(frame_spacing_rc) != 2 or any(not np.isfinite(s) or s <= 0 for s in frame_spacing_rc):
            raise ValueError("frame_spacing_rc must be two positive finite numbers")
        if backbone not in BACKBONES:
            raise ValueError(f"backbone must be one of {BACKBONES}")
        if in_channels not in (1, 3):
            raise ValueError("in_channels must be 1 (the frame) or 3 (the frame and its two sweep neighbours)")
        if len(filters) < 2 or len(filters) != len(strides) or any(not isinstance(f, int) or f < 1 for f in filters):
            raise ValueError("filters and strides must have the same length (>= 2), filters positive integers")
        if int(strides[0]) != 1 or any(int(s) not in (1, 2) for s in strides):
            raise ValueError("strides must start with 1 and contain only 1 or 2")
        if loss not in {"dice_ce", "dice", "ce"}:
            raise ValueError("loss must be dice_ce, dice or ce")
        if normalisation not in NORMALISATIONS:
            raise ValueError(f"normalisation must be one of {NORMALISATIONS}")
        if optimizer not in {"adamw", "adam", "sgd"}:
            raise ValueError("optimizer must be adamw, adam or sgd")
        if schedule not in SCHEDULES:
            raise ValueError(f"schedule must be one of {SCHEDULES}")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be positive finite")
        if encoder_learning_rate is not None and (not np.isfinite(encoder_learning_rate) or encoder_learning_rate <= 0):
            raise ValueError("encoder_learning_rate must be positive finite or null")
        for name, value in (("weight_decay", weight_decay), ("dice_weight", dice_weight), ("ce_weight", ce_weight)):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be non-negative finite")
        if loss == "dice_ce" and dice_weight + ce_weight == 0:
            raise ValueError("At least one loss weight must be positive")
        names = {1: "whole_organ"} if class_names is None else {int(k): str(v) for k, v in class_names.items()}
        if set(names) != {1}:
            raise ValueError("class_names must describe the single foreground class 1")
        if input_policy not in INPUT_POLICIES:
            raise ValueError(f"input_policy must be one of {INPUT_POLICIES}")
        if (input_policy == "pad_square_resize") != (input_size is not None):
            raise ValueError("input_size goes with input_policy=pad_square_resize, and only with it")
        options = _plain_options(backbone_options)
        built = build_backbone(
            backbone,
            in_channels=in_channels,
            num_classes=num_classes,
            filters=filters,
            strides=strides,
            encoder=encoder,
            options=options,
        )
        if input_size is not None and (
            not isinstance(input_size, int) or input_size < built.divisor or input_size % built.divisor
        ):
            raise ValueError(f"input_size must be a positive multiple of {built.divisor} for this backbone")
        if built.network_channels not in (in_channels, 3):
            raise ValueError("the backbone takes neither the data channels nor three channels")
        if normalisation == "imagenet" and built.network_channels != 3:
            raise ValueError("imagenet normalisation needs a three-channel backbone (smp_unet or sam2_unet)")
        if built.encoder is None and (encoder_learning_rate is not None or pretrained_weights is not None):
            raise ValueError(f"backbone {backbone} has no pretrained encoder: no encoder_learning_rate or weights")
        weights = None if pretrained_weights is None else _plain_options(pretrained_weights)
        if weights is not None:
            PretrainedWeights.from_config(weights)  # validates the provenance fields
        self.save_hyperparameters(
            {
                "frame_shape_hw": [int(n) for n in frame_shape_hw],
                "frame_spacing_rc": [float(s) for s in frame_spacing_rc],
                "num_classes": num_classes,
                "filters": list(filters),
                "strides": [int(s) for s in strides],
                "loss": loss,
                "batch_dice": bool(batch_dice),
                "normalisation": normalisation,
                "optimizer": optimizer,
                "learning_rate": float(learning_rate),
                "weight_decay": float(weight_decay),
                "dice_weight": float(dice_weight),
                "ce_weight": float(ce_weight),
                "class_names": names,
                "backbone": backbone,
                "in_channels": int(in_channels),
                "encoder": encoder,
                "backbone_options": options or None,
                "input_policy": input_policy,
                "input_size": input_size,
                "encoder_learning_rate": None if encoder_learning_rate is None else float(encoder_learning_rate),
                "schedule": schedule,
                "pretrained_weights": weights,
            }
        )
        self.num_classes = num_classes
        self.class_names = names
        self.in_channels = int(in_channels)
        self.network = built.network
        self.network_channels = built.network_channels
        self.divisor = built.divisor
        # Held in a tuple so the encoder is not registered a second time beside ``network``.
        self._built = (built,)
        self.info = frame_model_info(backbone, encoder, weights)
        self._val_sums: dict[str, torch.Tensor] = {}
        self._train_sums: dict[str, torch.Tensor] = {}

    def load_pretrained(self, weights_dir: str | Path | None) -> dict[str, Any] | None:
        """Load the configured pretrained encoder weights from ``weights_dir`` (training only).

        Returns the provenance record now stored in ``hparams["pretrained_weights"]`` (with the file's
        SHA-256), or ``None`` when the model is configured without pretrained weights.
        """
        configured = self.hparams["pretrained_weights"]
        if configured is None:
            return None
        record = load_pretrained_encoder(self._built[0], PretrainedWeights.from_config(configured), weights_dir)
        self.hparams["pretrained_weights"] = record
        self.info = frame_model_info(self.hparams["backbone"], self.hparams["encoder"], record)
        return record

    #: Train-split subjects, set by the training command and carried inside every checkpoint, so a
    #: checkpoint copied without its run folder still says which subjects it must not be scored on.
    training_subjects: list[str] | None = None

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        if self.training_subjects is not None:
            checkpoint["training_subjects"] = sorted(str(s) for s in self.training_subjects)

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        subjects = checkpoint.get("training_subjects")
        self.training_subjects = None if subjects is None else [str(s) for s in subjects]

    def on_fit_start(self) -> None:
        configured = self.hparams["pretrained_weights"]
        if configured is not None and not configured.get("loaded"):
            raise RuntimeError(
                f"pretrained weights {configured.get('name')!r} are configured but were never loaded: call "
                "load_pretrained(weights_dir) before fitting, or the checkpoint would claim an initialisation "
                "the encoder never had"
            )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Logits ``[B, 2, H, W]`` on the frame lattice for frames ``[B, C, H, W]`` of any shape."""
        if image.ndim != 4 or image.shape[1] != self.in_channels:
            raise ValueError(f"Expected image [B,{self.in_channels},H,W]")
        height, width = image.shape[2:]
        if self.in_channels == 1 and self.network_channels == 3:
            image = image.expand(-1, 3, -1, -1)
        mode = self.hparams["normalisation"]
        if self.hparams["input_policy"] == "native":
            # Zero padding is zero-fill: z-score statistics skip it and ImageNet scaling treats it as black.
            pad_h, pad_w = (-height) % self.divisor, (-width) % self.divisor
            padded = F.pad(image, (0, pad_w, 0, pad_h), value=0.0) if pad_h or pad_w else image
            return self.network(normalise_frames(padded, mode))[:, :, :height, :width]
        side, size = max(height, width), int(self.hparams["input_size"])
        square = F.pad(image, (0, side - width, 0, side - height), value=0.0)
        resized = F.interpolate(square, size=(size, size), mode="bilinear", align_corners=False)
        logits = self.network(normalise_frames(resized, mode))
        return F.interpolate(logits, size=(side, side), mode="bilinear", align_corners=False)[:, :, :height, :width]

    @torch.no_grad()
    def infer_logits(self, image: torch.Tensor) -> torch.Tensor:
        """:meth:`forward` in evaluation mode without gradients."""
        was_training = self.training
        self.eval()
        try:
            return self(image)
        finally:
            self.train(was_training)

    def compute_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return masked_dice_ce(
            logits.float(),
            target,
            num_classes=self.num_classes,
            loss=self.hparams["loss"],
            dice_weight=self.hparams["dice_weight"],
            ce_weight=self.hparams["ce_weight"],
            batch_dice=self.hparams["batch_dice"],
        )

    @staticmethod
    def _accumulate(sums: dict[str, torch.Tensor], logits: torch.Tensor, target: torch.Tensor) -> None:
        prediction = logits.argmax(dim=1, keepdim=True) == 1
        valid = target >= 0
        truth = (target == 1) & valid
        prediction = prediction & valid
        empty = ~truth.flatten(1).any(dim=1)
        counts = {
            "intersection": (prediction & truth).sum(),
            "predicted": prediction.sum(),
            "truth": truth.sum(),
            "empty_fp": prediction[empty].sum(),
            "empty_valid": valid[empty].sum(),
        }
        for key, value in counts.items():
            sums[key] = sums.get(key, torch.zeros((), device=value.device, dtype=torch.long)) + value

    def _reduced(self, sums: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Counts summed over every device, so "pooled" means pooled over all pixels, not a mean of ranks."""
        if self._trainer is None:
            return sums
        return {key: self.trainer.strategy.reduce(value, reduce_op="sum") for key, value in sums.items()}

    @staticmethod
    def _pooled_dice(sums: dict[str, torch.Tensor]) -> torch.Tensor | None:
        denominator = sums["predicted"] + sums["truth"]
        return None if int(denominator) == 0 else 2.0 * sums["intersection"].float() / denominator.float()

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        image, target = batch["image"], batch["target"].long()
        logits = self(image)
        loss = self.compute_loss(logits, target)
        self.log("train/loss", loss, on_step=True, on_epoch=True, batch_size=image.shape[0])
        self._accumulate(self._train_sums, logits.detach(), target)
        return loss

    def on_train_epoch_start(self) -> None:
        self._train_sums = {}
        data = getattr(self.trainer, "datamodule", None)
        if data is not None and hasattr(data, "set_epoch"):
            data.set_epoch(self.current_epoch)

    def on_train_epoch_end(self) -> None:
        if self._train_sums:
            dice = self._pooled_dice(self._reduced(self._train_sums))
            if dice is not None:
                self.log("train/dice2d_pooled", dice)

    def on_validation_epoch_start(self) -> None:
        self._val_sums = {}

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        logits = self.infer_logits(batch["image"])
        target = batch["target"].long()
        self.log("val/loss", self.compute_loss(logits, target), batch_size=batch["image"].shape[0], sync_dist=True)
        self._accumulate(self._val_sums, logits, target)

    def on_validation_epoch_end(self) -> None:
        if not self._val_sums:
            return
        sums = self._reduced(self._val_sums)
        dice = self._pooled_dice(sums)
        if dice is not None:
            # val/dice is the monitor name shared with the 3D module.
            self.log("val/dice2d_pooled", dice)
            self.log("val/dice", dice)
        if int(sums["empty_valid"]) > 0:
            self.log("val/empty_frame_fp_rate", sums["empty_fp"].float() / sums["empty_valid"].float())

    def configure_optimizers(self) -> Any:
        choices: dict[str, Callable[..., torch.optim.Optimizer]] = {
            "adamw": torch.optim.AdamW,
            "adam": torch.optim.Adam,
            "sgd": torch.optim.SGD,
        }
        rate, encoder_rate = self.hparams["learning_rate"], self.hparams["encoder_learning_rate"]
        encoder = self._built[0].encoder
        parameters: Any = self.parameters()
        if encoder is not None and encoder_rate is not None:
            encoder_ids = {id(p) for p in encoder.parameters()}
            parameters = [
                {"params": [p for p in self.parameters() if id(p) not in encoder_ids], "lr": rate},
                {"params": list(encoder.parameters()), "lr": encoder_rate},
            ]
        optimizer = choices[self.hparams["optimizer"]](parameters, lr=rate, weight_decay=self.hparams["weight_decay"])
        if self.hparams["schedule"] == "none":
            return optimizer
        # Cosine decay to zero over the whole run, stepped every batch.
        steps = max(1, int(self.trainer.estimated_stepping_batches))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


def _plain_options(value: Mapping[str, Any] | None) -> dict[str, Any]:
    """A plain, checkpoint-safe copy of a (possibly OmegaConf) mapping: dicts, lists and scalars only."""

    def plain(item: Any) -> Any:
        if isinstance(item, Mapping):
            return {str(key): plain(v) for key, v in item.items()}
        if isinstance(item, (list, tuple)) or (
            not isinstance(item, (str, bytes)) and hasattr(item, "__iter__") and hasattr(item, "__len__")
        ):
            return [plain(v) for v in item]
        return item

    return {} if value is None else plain(value)
