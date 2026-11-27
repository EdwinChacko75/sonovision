"""Per-case Lightning training of the adapted ImplicitVol implicit volume.

Mirrors the upstream ``train.py`` recipe: SIREN field on positionally encoded, normalised plane
coordinates, one full frame per step, negative Gaussian-window SSIM (window 5) as the loss,
Adam 1e-3 with a stair-case decay (x0.9954 every ``decay_every_steps``), optional trainable
poses with their own Adam 1e-3 and x0.9 decay. Upstream expresses the decays per epoch over
128 frames; here they are expressed in optimiser steps (10 x 128 and 100 x 128 by default) so
the schedule does not depend on how many draws SonoVision configures per epoch.
"""

from __future__ import annotations

from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch
from lightning.pytorch.utilities.types import OptimizerLRSchedulerConfig
from torch.nn import functional as F

from sonovision.recon.implicitvol_core import (
    SOURCE_REVISION,
    ImplicitVolField,
    PoseRefinement,
    frame_points_mm,
    normalise_points,
    ssim,
)


class ImplicitVolModule(pl.LightningModule):
    def __init__(
        self,
        shape_hw: list[int],
        spacing_rc: list[float],
        input_sha256: str,
        centre_mm: list[float],
        scale_mm: float,
        n_fitting_frames: int,
        levels: int = 10,
        width: int = 128,
        learning_rate: float = 1e-3,
        loss: str = "ssim",
        ssim_window: int = 5,
        decay_gamma: float = 0.9954,
        decay_every_steps: int = 1280,
        refine_poses: bool = False,
        pose_learning_rate: float = 1e-3,
        pose_decay_gamma: float = 0.9,
        pose_decay_every_steps: int = 12800,
        point_chunk: int = 65536,
        source_revision: str = SOURCE_REVISION,
    ) -> None:
        super().__init__()
        if min(shape_hw) < 2 or point_chunk < 1 or learning_rate <= 0 or not np.isfinite(learning_rate):
            raise ValueError("Invalid image shape, point chunk or learning rate")
        if loss not in {"ssim", "mse"} or ssim_window < 3 or ssim_window % 2 == 0:
            raise ValueError("loss must be 'ssim' or 'mse' with an odd ssim_window >= 3")
        if scale_mm <= 0 or len(centre_mm) != 3 or n_fitting_frames < 1:
            raise ValueError("scale_mm must be positive, centre_mm a 3-vector and n_fitting_frames >= 1")
        gammas_valid = 0 < decay_gamma <= 1 and 0 < pose_decay_gamma <= 1
        if decay_every_steps < 1 or pose_decay_every_steps < 1 or not gammas_valid:
            raise ValueError("decay intervals must be positive and gammas in (0, 1]")
        if source_revision != SOURCE_REVISION:
            raise ValueError("Checkpoint uses an unsupported upstream source revision")
        self.save_hyperparameters()
        self.field = ImplicitVolField(levels, width)
        self.poses = PoseRefinement(n_fitting_frames) if refine_poses else None
        self.centre: torch.Tensor
        self.register_buffer("centre", torch.tensor(centre_mm, dtype=torch.float32))
        self.membership: dict[str, Any] = {}
        self.sampled_training_frame_ids: list[str] = []

    def render_plane(
        self, pose: torch.Tensor, shape_hw: tuple[int, int], spacing_rc: tuple[float, float]
    ) -> torch.Tensor:
        """Intensity ``[H, W]`` of the plane at ``pose`` (world mm), unclipped like upstream."""
        points = frame_points_mm(pose.to(device=self.device, dtype=torch.float32), shape_hw, spacing_rc)
        return self.evaluate_points(points.reshape(-1, 3)).reshape(points.shape[:2])

    def evaluate_points(self, points_mm: torch.Tensor) -> torch.Tensor:
        """Field value at arbitrary world points ``[N, 3]`` (mm)."""
        normalised = normalise_points(points_mm.to(self.device), self.centre, float(self.hparams["scale_mm"]))
        return torch.cat([self.field(part) for part in normalised.split(int(self.hparams["point_chunk"]))])

    def forward(self, pose: torch.Tensor) -> torch.Tensor:
        return self.render_plane(pose, tuple(self.hparams["shape_hw"]), tuple(self.hparams["spacing_rc"]))

    def fitting_pose(self, index: torch.Tensor, known_pose: torch.Tensor) -> torch.Tensor:
        if self.poses is None:
            return known_pose
        return self.poses(index, known_pose)

    def refined_poses(self, known_poses: np.ndarray) -> np.ndarray:
        """Final fitting-frame poses: the input poses composed with the learned deltas."""
        if self.poses is None:
            return np.asarray(known_poses, dtype=np.float64)
        with torch.no_grad():
            known = torch.as_tensor(known_poses, dtype=torch.float32, device=self.device)
            index = torch.arange(len(known_poses), device=self.device)
            return self.poses(index, known).cpu().numpy().astype(np.float64)

    def on_train_epoch_start(self) -> None:
        data = getattr(self.trainer, "datamodule", None)
        if data is not None:
            data.training.epoch = self.current_epoch

    def _loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.hparams["loss"] == "ssim":
            return -ssim(prediction, target, int(self.hparams["ssim_window"]))
        return F.mse_loss(prediction, target)

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        self.sampled_training_frame_ids.append(batch["frame_id"][0])
        pose = self.fitting_pose(batch["index"][0], batch["pose"][0])
        loss = self._loss(self(pose), batch["image"][0])
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite reconstruction training loss")
        self.log("train/loss", loss, on_step=True, on_epoch=True, batch_size=1)
        return loss

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        # Validation frames keep their known poses (upstream evaluates on ground-truth planes).
        image = self(batch["pose"][0])
        mse = F.mse_loss(image, batch["image"][0])
        if not torch.isfinite(mse):
            raise RuntimeError("Nonfinite reconstruction validation loss")
        self.log("val/loss", mse, batch_size=1)
        self.log("val/ssim", ssim(image, batch["image"][0], int(self.hparams["ssim_window"])), batch_size=1)
        if mse > 0:
            self.log("val/psnr", -10 * torch.log10(mse), batch_size=1)

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        checkpoint["reconstruction_manifest"] = self.membership
        checkpoint["sampled_training_frame_ids"] = self.sampled_training_frame_ids

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        self.membership = checkpoint["reconstruction_manifest"]
        self.sampled_training_frame_ids = checkpoint.get("sampled_training_frame_ids", [])

    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        groups = [{"params": self.field.parameters(), "lr": self.hparams["learning_rate"]}]
        lambdas = [lambda step: self.hparams["decay_gamma"] ** (step // self.hparams["decay_every_steps"])]
        if self.poses is not None:
            groups.append({"params": self.poses.parameters(), "lr": self.hparams["pose_learning_rate"]})
            lambdas.append(
                lambda step: self.hparams["pose_decay_gamma"] ** (step // self.hparams["pose_decay_every_steps"])
            )
        optimizer = torch.optim.Adam(groups)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambdas)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
