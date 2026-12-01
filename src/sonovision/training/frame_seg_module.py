"""2D MONAI DynUNet in Lightning for per-frame segmentation (the frames route's frame model).

An adapted baseline, not official nnU-Net: architecture, loss and optimisation are explicit
settings, with no fingerprinting, planning, cross-validation, ensembling or post-processing. The
network, loss and optimiser are the same family as the 3D volume model so a comparison of the two
routes isolates 2D against 3D. The checkpoint records the frame lattice it was trained on
(``frame_shape_hw``, ``frame_spacing_rc``); inference refuses other lattices instead of resampling.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch
from torch.nn import functional as F

from sonovision.recon.base import IntegrationStatus, MethodInfo
from sonovision.training.seg_module import masked_dice_ce

NORMALISATIONS = ("none", "zscore")


def normalise_frames(images: torch.Tensor, mode: str) -> torch.Tensor:
    """``none`` keeps the [0, 1] frames the compounder sees; ``zscore`` standardises each frame over its
    non-zero (scanned) pixels and keeps zero-fill at zero."""
    if mode == "none":
        return images
    if mode != "zscore":
        raise ValueError(f"normalisation must be one of {NORMALISATIONS}")
    scanned = images != 0
    count = scanned.sum(dim=(-2, -1), keepdim=True).clamp(min=1)
    mean = (images * scanned).sum(dim=(-2, -1), keepdim=True) / count
    var = (((images - mean) * scanned) ** 2).sum(dim=(-2, -1), keepdim=True) / count
    return torch.where(scanned, (images - mean) / var.sqrt().clamp(min=1e-6), torch.zeros_like(images))


class FrameSegmentationModule(pl.LightningModule):
    """Train a 2D DynUNet on frames ``image [B,1,H,W]`` with class targets ``[B,1,H,W]`` (``-1`` ignored).

    Validation accumulates over the epoch: ``val/dice2d_pooled`` (foreground Dice pooled over every
    validation pixel), ``val/empty_frame_fp_rate`` (share of pixels predicted foreground on frames
    whose mask is empty, the frames past the kidney poles) and ``val/loss``; training logs
    ``train/loss`` and ``train/dice2d_pooled`` on the augmented batches.
    """

    info = MethodInfo(
        name="frame_dynunet",
        status=IntegrationStatus.ADAPTED,
        reference="MONAI DynUNet, 2D, per-frame ultrasound segmentation",
        official_code="https://github.com/Project-MONAI/MONAI",
        notes="Configurable 2D DynUNet in Lightning; not an official nnU-Net reproduction.",
    )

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
    ) -> None:
        super().__init__()
        if num_classes != 2:
            raise ValueError("the frames route fuses one foreground probability: num_classes must be 2")
        if len(frame_shape_hw) != 2 or any(int(n) < 1 for n in frame_shape_hw):
            raise ValueError("frame_shape_hw must be two positive integers")
        if len(frame_spacing_rc) != 2 or any(not np.isfinite(s) or s <= 0 for s in frame_spacing_rc):
            raise ValueError("frame_spacing_rc must be two positive finite numbers")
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
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be positive finite")
        for name, value in (("weight_decay", weight_decay), ("dice_weight", dice_weight), ("ce_weight", ce_weight)):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be non-negative finite")
        if loss == "dice_ce" and dice_weight + ce_weight == 0:
            raise ValueError("At least one loss weight must be positive")
        names = {1: "whole_organ"} if class_names is None else {int(k): str(v) for k, v in class_names.items()}
        if set(names) != {1}:
            raise ValueError("class_names must describe the single foreground class 1")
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
            }
        )
        self.num_classes = num_classes
        self.class_names = names
        self.divisor = int(np.prod([int(s) for s in strides]))
        try:
            from monai.networks.nets import DynUNet
        except ImportError as exc:
            raise ImportError("MONAI is required for DynUNet; install sonovision[monai]") from exc
        self.network = DynUNet(
            spatial_dims=2,
            in_channels=1,
            out_channels=num_classes,
            kernel_size=[3] * len(strides),
            strides=[int(s) for s in strides],
            upsample_kernel_size=[int(s) for s in strides[1:]],
            filters=list(filters),
            norm_name=("INSTANCE", {"affine": True}),
            deep_supervision=False,
            res_block=True,
        )
        self._val_sums: dict[str, torch.Tensor] = {}
        self._train_sums: dict[str, torch.Tensor] = {}

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1] != 1:
            raise ValueError("Expected image [B,1,H,W]")
        if any(n % self.divisor for n in image.shape[2:]):
            raise ValueError(f"Frame sides must be multiples of {self.divisor}; use infer_logits for any shape")
        return self.network(normalise_frames(image, self.hparams["normalisation"]))

    @torch.no_grad()
    def infer_logits(self, image: torch.Tensor) -> torch.Tensor:
        """Logits ``[B,2,H,W]`` for frames of any shape: zero-pad to the stride multiple, crop back."""
        if image.ndim != 4 or image.shape[1] != 1:
            raise ValueError("Expected image [B,1,H,W]")
        height, width = image.shape[2:]
        pad_h, pad_w = (-height) % self.divisor, (-width) % self.divisor
        was_training = self.training
        self.eval()
        try:
            # Normalise before padding so the pad does not enter the frame statistics.
            normalised = normalise_frames(image, self.hparams["normalisation"])
            padded = F.pad(normalised, (0, pad_w, 0, pad_h), value=0.0)
            return self.network(padded)[:, :, :height, :width]
        finally:
            self.train(was_training)

    def compute_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return masked_dice_ce(
            logits,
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

    def _pad_to_divisor(self, image: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Right/bottom padding to the stride multiple: zero image, ignored (-1) target."""
        pad_h, pad_w = (-image.shape[-2]) % self.divisor, (-image.shape[-1]) % self.divisor
        if not (pad_h or pad_w):
            return image, target
        return F.pad(image, (0, pad_w, 0, pad_h), value=0.0), F.pad(target, (0, pad_w, 0, pad_h), value=-1)

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        image, target = self._pad_to_divisor(batch["image"], batch["target"].long())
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

    def configure_optimizers(self) -> torch.optim.Optimizer:
        choices: dict[str, Callable[..., torch.optim.Optimizer]] = {
            "adamw": torch.optim.AdamW,
            "adam": torch.optim.Adam,
            "sgd": torch.optim.SGD,
        }
        return choices[self.hparams["optimizer"]](
            self.parameters(), lr=self.hparams["learning_rate"], weight_decay=self.hparams["weight_decay"]
        )
