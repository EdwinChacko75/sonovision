"""Bounded fixed-validation-subject images and learning curves for Lightning fits."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import lightning.pytorch as pl
import numpy as np
from lightning.pytorch.callbacks import Callback

from sonovision.data.io import write_json
from sonovision.viz.diagnostics import DISCLAIMER, plot_learning_curves, save_figure, segmentation_panel, write_gallery

if TYPE_CHECKING:
    from sonovision.training.seg_module import SegmentationModule


class ValidationDiagnostics(Callback):
    """Observe validation predictions, without additional inference or test-set access.

    Select the first max_cases validation IDs in persisted split order. No random crops
    or prediction-dependent slice selection. Sanity validation never produces artifacts.
    Images use index filenames; subject IDs remain metadata, never filesystem paths.
    """

    def __init__(self, directory: str | Path, *, max_cases: int = 2, every_n_epochs: int = 1) -> None:
        if max_cases < 1 or every_n_epochs < 1:
            raise ValueError("max_cases and every_n_epochs must be positive integers")
        self.directory = Path(directory)
        self.max_cases, self.every_n_epochs = max_cases, every_n_epochs
        self.subject_ids: list[str] = []
        self.history: list[dict[str, Any]] = []
        self.images: list[tuple[str, str]] = []
        self.validated_epoch: int | None = None
        self.dice_observed = False

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if not trainer.is_global_zero:
            return
        data = getattr(trainer, "datamodule", None)
        if data is None or not hasattr(data, "splits"):
            raise ValueError("Validation diagnostics requires explicit subject splits")
        self.subject_ids = list(data.splits["val"])[: self.max_cases]
        self.directory.mkdir(parents=True, exist_ok=True)
        write_json(
            self.directory / "selection.json",
            {
                "role": "validation_only",
                "subject_ids": self.subject_ids,
                "selection": "first validation subjects in persisted split order",
                "every_n_epochs": self.every_n_epochs,
                "disclaimer": DISCLAIMER,
            },
        )

    def on_validation_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        if trainer.sanity_checking or not trainer.is_global_zero:
            return
        self.dice_observed |= outputs["dice_defined"]
        if (trainer.current_epoch + 1) % self.every_n_epochs:
            return
        subject = batch["subject_id"][0]
        if subject not in self.subject_ids:
            return
        if batch["image"].shape[0] != 1:
            raise ValueError("Validation diagnostics requires full-volume batches of one subject")
        index = self.subject_ids.index(subject)
        module = cast("SegmentationModule", pl_module)
        filename = f"epoch_{trainer.current_epoch:04d}/case_{index:02d}.png"
        figure, record = segmentation_panel(
            batch["image"][0, 0].detach().cpu().numpy(),
            batch["target"][0, 0].detach().cpu().numpy(),
            outputs["prediction"][0, 0].detach().cpu().numpy(),
            title=f"Validation | {subject} | epoch {trainer.current_epoch}",
            num_classes=module.num_classes,
        )
        pixels = save_figure(figure, self.directory / filename)
        data = getattr(trainer, "datamodule", None)
        if data is None:
            raise ValueError("Validation diagnostics requires a data module")
        physical = data.manifest["subjects"][subject]["grid"]
        write_json(
            (self.directory / filename).with_suffix(".json"),
            {
                "role": "validation_only",
                "subject_id": subject,
                "epoch": trainer.current_epoch,
                "global_step": trainer.global_step,
                "grid": physical,
                "class_names": module.class_names,
                "disclaimer": DISCLAIMER,
                **record,
            },
        )
        entry = (filename, f"Validation {subject} | epoch {trainer.current_epoch}")
        if entry not in self.images:
            self.images.append(entry)
        for logger in trainer.loggers:
            experiment = getattr(logger, "experiment", None)
            add_image = getattr(experiment, "add_image", None)
            if callable(add_image):
                add_image(f"validation/case_{index:02d}", pixels, global_step=trainer.current_epoch, dataformats="HWC")

    def _record(self, trainer: pl.Trainer, epoch: int) -> None:
        if not trainer.is_global_zero:
            return
        row: dict[str, Any] = {"epoch": epoch, "global_step": trainer.global_step}
        for name in ("train/loss_epoch", "val/loss", "val/dice"):
            value = trainer.callback_metrics.get(name)
            if name.startswith("val/") and self.validated_epoch != epoch:
                value = None
            if name == "val/dice" and not self.dice_observed:
                value = None
            row[name] = None if value is None else float(value.detach().cpu())
            if row[name] is not None and not np.isfinite(row[name]):
                raise ValueError(f"Cannot plot nonfinite training monitor {name}")
        self.history = [record for record in self.history if record["epoch"] != epoch] + [row]
        write_json(
            self.directory / "history.json",
            {"role": "training_validation_monitors", "epochs": self.history, "disclaimer": DISCLAIMER},
        )
        plot_learning_curves(self.history, self.directory / "curves.png")
        write_gallery(
            self.directory,
            "Fixed validation cases and learning curves",
            [("curves.png", "Learning curves"), *self.images],
        )

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if not trainer.sanity_checking:
            self.validated_epoch = trainer.current_epoch

    def on_validation_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self.dice_observed = False

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._record(trainer, trainer.current_epoch)

    def on_fit_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        # Lightning finalizes epoch-reduced training monitors after callback epoch hooks.
        if self.history:
            self._record(trainer, self.history[-1]["epoch"])
