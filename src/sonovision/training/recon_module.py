"""Per-case Lightning training of the adapted UltraNeRF-Studio field/renderer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from sonovision.data.io import write_json
from sonovision.data.types import Sweep
from sonovision.recon.studio_core import SOURCE_REVISION, StudioField, frame_points_m, studio_render_maps


class FrameDataset(Dataset):
    """Full frames; training draws with replacement, validation visits each frame once."""

    def __init__(self, sweep: Sweep, steps: int | None = None, seed: int = 0) -> None:
        self.sweep, self.steps, self.seed, self.epoch = sweep, steps, seed, 0

    def __len__(self) -> int:
        return len(self.sweep) if self.steps is None else self.steps

    def __getitem__(self, index: int) -> dict[str, Any]:
        selected = index
        if self.steps is not None:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
            selected = int(rng.integers(len(self.sweep)))
        return {
            "index": torch.tensor(selected),
            "image": torch.from_numpy(self.sweep.images[selected].copy()),
            "pose": torch.tensor(self.sweep.poses[selected], dtype=torch.float32),
            "frame_id": self.sweep.frame_ids[selected] if self.sweep.frame_ids is not None else str(selected),
        }


class ReconstructionDataModule(pl.LightningDataModule):
    def __init__(self, fitting: Sweep, validation: Sweep, steps_per_epoch: int = 8, seed: int = 0) -> None:
        super().__init__()
        self.training = FrameDataset(fitting, steps_per_epoch, seed)
        self.validation = FrameDataset(validation)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.training, batch_size=1, num_workers=0)

    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.validation, batch_size=1, num_workers=0)


class StudioModule(pl.LightningModule):
    def __init__(
        self,
        shape_hw: list[int],
        spacing_rc: list[float],
        input_sha256: str,
        depth: int = 4,
        width: int = 32,
        multires: int = 4,
        learning_rate: float = 1e-3,
        point_chunk: int = 32768,
        render_seed: int = 123,
        source_revision: str = SOURCE_REVISION,
    ) -> None:
        super().__init__()
        if min(shape_hw) < 2 or point_chunk < 1 or learning_rate <= 0 or not np.isfinite(learning_rate):
            raise ValueError("Invalid image shape, point chunk or learning rate")
        if source_revision != SOURCE_REVISION:
            raise ValueError("Checkpoint uses an unsupported upstream source revision")
        self.save_hyperparameters()
        self.field = StudioField(depth, width, multires)
        self.membership: dict[str, Any] = {}
        self.diagnostics_dir: Path | None = None
        self.history: list[dict[str, Any]] = []
        self.sampled_training_frame_ids: list[str] = []
        self.validated_epoch: int | None = None
        self.validation_psnr_observed = False

    def render_maps(
        self, pose: torch.Tensor, shape_hw: tuple[int, int], spacing_rc: tuple[float, float], *, seed: int | None = None
    ) -> dict[str, torch.Tensor]:
        points = frame_points_m(pose.to(device=self.device, dtype=torch.float32), shape_hw, spacing_rc)
        flat = points.reshape(-1, 3)

        def render() -> dict[str, torch.Tensor]:
            raw = torch.cat([self.field(part) for part in flat.split(self.hparams["point_chunk"])])
            return studio_render_maps(raw.reshape(*points.shape[:2], 5))

        if seed is None:
            return render()
        devices = [self.device.index] if self.device.type == "cuda" else []
        # Fixed validation speckle realization, without perturbing the training RNG.
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if self.device.type == "cuda":
                with torch.cuda.device(self.device):
                    torch.cuda.manual_seed(seed)
            return render()

    def forward(self, pose: torch.Tensor) -> torch.Tensor:
        return self.render_maps(pose, tuple(self.hparams["shape_hw"]), tuple(self.hparams["spacing_rc"]))[
            "intensity_map"
        ][0, 0]

    def on_train_epoch_start(self) -> None:
        data = getattr(self.trainer, "datamodule", None)
        if data is not None:
            data.training.epoch = self.current_epoch

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        self.sampled_training_frame_ids.append(batch["frame_id"][0])
        loss = F.mse_loss(self(batch["pose"][0]), batch["image"][0])
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite reconstruction training loss")
        self.log("train/loss", loss, on_step=True, on_epoch=True, batch_size=1)
        return loss

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        image = self.render_maps(
            batch["pose"][0],
            tuple(self.hparams["shape_hw"]),
            tuple(self.hparams["spacing_rc"]),
            seed=int(self.hparams["render_seed"]),
        )["intensity_map"][0, 0]
        loss = F.mse_loss(image, batch["image"][0])
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite reconstruction validation loss")
        self.log("val/loss", loss, batch_size=1)
        if loss > 0:
            self.validation_psnr_observed = True
            self.log("val/psnr", -10 * torch.log10(loss), batch_size=1)
        if (
            self.diagnostics_dir is not None
            and not self.trainer.sanity_checking
            and self.trainer.is_global_zero
            and batch_idx < 2
        ):
            from sonovision.viz.diagnostics import residual_panel, save_figure

            figure = residual_panel(
                batch["image"][0].cpu().numpy(),
                image.detach().cpu().numpy(),
                title=f"Validation {batch['frame_id'][0]} | epoch {self.current_epoch}",
                spacing_rc=tuple(self.hparams["spacing_rc"]),
            )
            path = self.diagnostics_dir / f"epoch_{self.current_epoch:04d}" / f"frame_{batch_idx:02d}.png"
            pixels = save_figure(figure, path)
            write_json(
                path.with_suffix(".json"),
                {
                    "role": "validation",
                    "frame_id": batch["frame_id"][0],
                    "pose_world_mm": batch["pose"][0].cpu().tolist(),
                    "spacing_rc_mm": list(self.hparams["spacing_rc"]),
                    "render_seed": self.hparams["render_seed"],
                    "epoch": self.current_epoch,
                },
            )
            experiment = getattr(self.logger, "experiment", None)
            if experiment is not None:
                experiment.add_image(f"validation/frame_{batch_idx:02d}", pixels, self.current_epoch, dataformats="HWC")

    def _record(self, epoch: int) -> None:
        if self.diagnostics_dir is None or not self.trainer.is_global_zero:
            return
        from sonovision.viz.diagnostics import plot_learning_curves, write_gallery

        row: dict[str, Any] = {"epoch": epoch, "global_step": self.global_step}
        for key in ("train/loss_epoch", "val/loss", "val/psnr"):
            value = self.trainer.callback_metrics.get(key)
            if key.startswith("val/") and self.validated_epoch != epoch:
                value = None
            if key == "val/psnr" and not self.validation_psnr_observed:
                value = None
            row[key] = None if value is None else float(value.detach().cpu())
        self.history = [r for r in self.history if r["epoch"] != epoch] + [row]
        write_json(self.diagnostics_dir / "history.json", {"epochs": self.history, "role": "training_validation"})
        plot_learning_curves(self.history, self.diagnostics_dir / "curves.png", validation_metric="val/psnr")
        panels = [
            (str(p.relative_to(self.diagnostics_dir)), str(p.parent.name))
            for p in sorted(self.diagnostics_dir.glob("epoch_*/*.png"))
        ]
        write_gallery(
            self.diagnostics_dir, "Reconstruction training / validation", [("curves.png", "MSE and PSNR"), *panels]
        )

    def on_train_epoch_end(self) -> None:
        self._record(self.current_epoch)

    def on_validation_epoch_start(self) -> None:
        self.validated_epoch = self.current_epoch
        self.validation_psnr_observed = False

    def on_fit_end(self) -> None:
        if self.history:
            self._record(self.history[-1]["epoch"])

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        checkpoint["reconstruction_manifest"] = self.membership
        checkpoint["sampled_training_frame_ids"] = self.sampled_training_frame_ids

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        self.membership = checkpoint["reconstruction_manifest"]
        self.sampled_training_frame_ids = checkpoint.get("sampled_training_frame_ids", [])

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.Adam(self.parameters(), lr=self.hparams["learning_rate"])
