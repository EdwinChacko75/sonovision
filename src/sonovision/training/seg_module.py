"""MONAI DynUNet in Lightning: an adapted baseline, not official nnU-Net.

Architecture, patch size, loss and optimization are explicit settings. This omits nnU-Net's
fingerprinting/planning, automatic resampling, cross-validation, ensembling and postprocessing.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch
from torch.nn import functional as F

from sonovision.recon.base import IntegrationStatus, MethodInfo


def masked_dice_ce(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    num_classes: int,
    loss: str = "dice_ce",
    dice_weight: float = 1.0,
    ce_weight: float = 1.0,
    batch_dice: bool = False,
) -> torch.Tensor:
    """Masked soft Dice and/or cross-entropy for ``logits [B,C,...]`` and class targets ``[B,1,...]``.

    ``-1`` targets (missing support, padding) contribute to neither term. Dice excludes background
    and averages the foreground classes. ``batch_dice`` pools the Dice sums over the batch (the
    nnU-Net convention) instead of averaging per-sample Dice, so a sample without foreground does not
    get a Dice of its own. Shared by the 3D volume module and the 2D frame module; any spatial rank.
    """
    if target.shape != (logits.shape[0], 1, *logits.shape[2:]):
        raise ValueError("target must be [B,1,...] matching logits")
    if target.dtype != torch.long:
        raise ValueError("target class indices must be torch.int64")
    if torch.any((target < -1) | (target >= num_classes)):
        raise ValueError("target contains class indices outside [-1,num_classes-1]")
    valid = target >= 0
    if not valid.any():
        return logits.sum() * 0.0
    result = logits.sum() * 0.0
    if loss in {"ce", "dice_ce"}:
        ce = F.cross_entropy(logits, target[:, 0], ignore_index=-1)
        result = result + ce * (ce_weight if loss == "dice_ce" else 1.0)
    if loss in {"dice", "dice_ce"}:
        probabilities = torch.softmax(logits, dim=1) * valid
        one_hot = F.one_hot(target[:, 0].clamp(min=0), num_classes).movedim(-1, 1) * valid
        dimensions = tuple(range(2, logits.ndim))
        intersection = (probabilities * one_hot).sum(dim=dimensions)
        denominator = probabilities.sum(dim=dimensions) + one_hot.sum(dim=dimensions)
        if batch_dice:
            intersection, denominator = intersection.sum(dim=0, keepdim=True), denominator.sum(dim=0, keepdim=True)
        dice = (2 * intersection + 1e-5) / (denominator + 1e-5)
        dice_loss = 1 - dice[:, 1:].mean()
        result = result + dice_loss * (dice_weight if loss == "dice_ce" else 1.0)
    return result


class SegmentationModule(pl.LightningModule):
    """Train a three-level 3D DynUNet with masked Dice and/or cross-entropy.

    Batches contain ``image [B,1,D,H,W]`` and ``target [B,1,D,H,W]``. Targets are class
    indices; ``-1`` marks missing reference support and padding and contributes to neither
    loss nor validation Dice. Dice excludes background and averages foreground classes.
    """

    info = MethodInfo(
        name="dynunet",
        status=IntegrationStatus.ADAPTED,
        reference="MONAI DynUNet segmentation baseline",
        official_code="https://github.com/Project-MONAI/MONAI",
        notes="Configurable three-level DynUNet in Lightning; not an official nnU-Net reproduction.",
    )

    def __init__(
        self,
        num_classes: int = 2,
        filters: Sequence[int] = (4, 8, 16),
        patch_size_zyx: Sequence[int] = (16, 16, 16),
        loss: str = "dice_ce",
        optimizer: str = "adamw",
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        dice_weight: float = 1.0,
        ce_weight: float = 1.0,
        sw_batch_size: int = 2,
        overlap: float = 0.25,
        class_names: Mapping[int, str] | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(num_classes, int) or isinstance(num_classes, bool) or not 2 <= num_classes <= 256:
            raise ValueError("num_classes must be an integer in [2, 256]")
        if len(filters) != 3 or any(not isinstance(f, int) or f < 1 for f in filters):
            raise ValueError("filters must contain three positive integers")
        if len(patch_size_zyx) != 3 or any(not isinstance(n, int) or n < 8 or n % 4 for n in patch_size_zyx):
            raise ValueError("patch_size_zyx must contain three integers >=8 divisible by 4")
        if loss not in {"dice_ce", "dice", "ce"}:
            raise ValueError("loss must be dice_ce, dice or ce")
        if optimizer not in {"adamw", "adam", "sgd"}:
            raise ValueError("optimizer must be adamw, adam or sgd")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be positive finite")
        for name, value in (("weight_decay", weight_decay), ("dice_weight", dice_weight), ("ce_weight", ce_weight)):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be non-negative finite")
        if loss == "dice_ce" and dice_weight + ce_weight == 0:
            raise ValueError("At least one loss weight must be positive")
        if not isinstance(sw_batch_size, int) or sw_batch_size < 1:
            raise ValueError("sw_batch_size must be a positive integer")
        if not np.isfinite(overlap) or not 0 <= overlap < 1:
            raise ValueError("overlap must be finite in [0,1)")
        if class_names is None:
            class_names = {1: "whole_organ"} if num_classes == 2 else {i: f"class_{i}" for i in range(1, num_classes)}
        names = {int(k): str(v) for k, v in class_names.items()}
        if set(names) != set(range(1, num_classes)):
            raise ValueError("class_names must describe every foreground class 1..num_classes-1")
        # Plain JSON-like hyperparameters keep checkpoints portable and weights-only loadable.
        self.save_hyperparameters(
            {
                "num_classes": num_classes,
                "filters": list(filters),
                "patch_size_zyx": list(patch_size_zyx),
                "loss": loss,
                "optimizer": optimizer,
                "learning_rate": float(learning_rate),
                "weight_decay": float(weight_decay),
                "dice_weight": float(dice_weight),
                "ce_weight": float(ce_weight),
                "sw_batch_size": sw_batch_size,
                "overlap": float(overlap),
                "class_names": names,
            }
        )
        self.num_classes = num_classes
        self.class_names = names
        self.patch_size_zyx = tuple(patch_size_zyx)
        try:
            from monai.networks.nets import DynUNet
        except ImportError as exc:
            raise ImportError("MONAI is required for DynUNet; install sonovision[monai]") from exc
        self.network = DynUNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=num_classes,
            kernel_size=[3, 3, 3],
            strides=[1, 2, 2],
            upsample_kernel_size=[2, 2],
            filters=list(filters),
            norm_name=("INSTANCE", {"affine": True}),
            deep_supervision=False,
            res_block=True,
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 5 or image.shape[1] != 1:
            raise ValueError("Expected image [B,1,D,H,W]")
        if any(n < 8 or n % 4 for n in image.shape[2:]):
            raise ValueError(
                "Network spatial dimensions must be >=8 and divisible by 4; use infer_logits for arbitrary grids"
            )
        return self.network(image)

    def compute_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Mask invalid voxels, retaining a differentiable zero if a patch has no labels."""
        if target.shape != (logits.shape[0], 1, *logits.shape[2:]):
            raise ValueError("target must be [B,1,D,H,W] matching logits")
        return masked_dice_ce(
            logits,
            target,
            num_classes=self.num_classes,
            loss=self.hparams["loss"],
            dice_weight=self.hparams["dice_weight"],
            ce_weight=self.hparams["ce_weight"],
        )

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        logits = self(batch["image"])
        loss = self.compute_loss(logits, batch["target"])
        self.log("train/loss", loss, on_step=True, on_epoch=True, batch_size=batch["image"].shape[0])
        return loss

    def on_train_epoch_start(self) -> None:
        # Epoch participates in deterministic crop/flip seeds, including with worker processes.
        data = getattr(self.trainer, "datamodule", None)
        if data is not None and hasattr(data, "set_epoch"):
            data.set_epoch(self.current_epoch)

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> dict[str, torch.Tensor | bool]:
        logits = self.infer_logits(batch["image"])
        target = batch["target"]
        self.log("val/loss", self.compute_loss(logits, target), batch_size=1, sync_dist=True)
        prediction = logits.argmax(dim=1, keepdim=True)
        valid = target >= 0
        scores = []
        for label in range(1, self.num_classes):
            p, t = (prediction == label) & valid, (target == label) & valid
            denominator = p.sum() + t.sum()
            if denominator > 0:
                scores.append(2.0 * (p & t).sum() / denominator)
        # Both-empty classes are excluded from the monitor; evaluation reports undefined explicitly.
        if scores:
            self.log("val/dice", torch.stack(scores).mean(), batch_size=1, sync_dist=True)
        return {"prediction": prediction.detach(), "dice_defined": bool(scores)}

    @torch.no_grad()
    def infer_logits(self, image: torch.Tensor) -> torch.Tensor:
        """Sliding-window inference, padding and cropping back to the arbitrary input shape."""
        if image.ndim != 5 or image.shape[1] != 1:
            raise ValueError("Expected image [B,1,D,H,W]")
        from monai.inferers import sliding_window_inference

        was_training = self.training
        self.eval()
        try:
            output = sliding_window_inference(
                image,
                roi_size=self.patch_size_zyx,
                sw_batch_size=self.hparams["sw_batch_size"],
                predictor=self,
                overlap=self.hparams["overlap"],
                mode="gaussian",
                padding_mode="constant",
                cval=0,
                sw_device=self.device,
                device=image.device,
            )
            if not isinstance(output, torch.Tensor):
                raise RuntimeError("DynUNet sliding-window inference must return one logits tensor")
            return output
        finally:
            self.train(was_training)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        choices: dict[str, Callable[..., torch.optim.Optimizer]] = {
            "adamw": torch.optim.AdamW,
            "adam": torch.optim.Adam,
            "sgd": torch.optim.SGD,
        }
        return choices[self.hparams["optimizer"]](
            self.parameters(),
            lr=self.hparams["learning_rate"],
            weight_decay=self.hparams["weight_decay"],
        )
