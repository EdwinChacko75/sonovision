"""Checkpoint cadence and the per-epoch metric record of frame training.

The parity recipe overfits within a few epochs, so every candidate model is chosen among its kept
checkpoints by the validation kidneys' 3D Dice. :class:`EpochCheckpoints` keeps weight-only checkpoints
``epochNNN.ckpt`` (``NNN`` is the zero-based epoch) for every epoch up to ``every_epoch_until`` and
every ``every_n_epochs`` epochs after that. :class:`TrainingCurve` writes each epoch's logged metrics to
``training_curve.json`` so the 2D proxy can be compared with the 3D score per checkpoint.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
from lightning.pytorch.callbacks import Callback, Checkpoint


def checkpoint_name(epoch: int) -> str:
    return f"epoch{epoch:03d}.ckpt"


def keeps_epoch(epoch: int, every_n_epochs: int | None, every_epoch_until: int | None) -> bool:
    """Whether the zero-based ``epoch`` is kept: the first ``every_epoch_until`` epochs, then every Nth."""
    number = epoch + 1
    if every_epoch_until is not None and number <= every_epoch_until:
        return True
    return every_n_epochs is not None and number % every_n_epochs == 0


def _cadence(every_n_epochs: int | None, every_epoch_until: int | None) -> tuple[int | None, int | None]:
    for name, value in (("every_n_epochs", every_n_epochs), ("every_epoch_until", every_epoch_until)):
        if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 1):
            raise ValueError(f"{name} must be a positive integer or null")
    return every_n_epochs, every_epoch_until


class EpochCheckpoints(Checkpoint):
    """Weight-only ``epochNNN.ckpt`` on a cadence. Add it only when a cadence is configured: it is a
    Lightning checkpoint callback, which ``enable_checkpointing=False`` refuses."""

    def __init__(
        self, directory: str | Path, *, every_n_epochs: int | None = None, every_epoch_until: int | None = None
    ) -> None:
        super().__init__()
        self.every_n_epochs, self.every_epoch_until = _cadence(every_n_epochs, every_epoch_until)
        if self.every_n_epochs is None and self.every_epoch_until is None:
            raise ValueError("EpochCheckpoints needs every_n_epochs or every_epoch_until")
        self.directory = Path(directory)

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        epoch = int(trainer.current_epoch)
        if not trainer.sanity_checking and keeps_epoch(epoch, self.every_n_epochs, self.every_epoch_until):
            trainer.save_checkpoint(self.directory / checkpoint_name(epoch), weights_only=True)


class TrainingCurve(Callback):
    """``training_curve.json``: every finished epoch's logged metrics and the checkpoint kept for it.

    A plain callback runs before the module's own epoch-end hook, where the epoch's training Dice is
    logged, so an epoch is written once the next one starts (and the last one when training ends).
    Validation metrics are written only for epochs in which validation ran: Lightning keeps the last
    logged value, which would otherwise be credited to later epochs.
    """

    def __init__(
        self, path: str | Path, *, every_n_epochs: int | None = None, every_epoch_until: int | None = None
    ) -> None:
        super().__init__()
        self.path = Path(path)
        self.every_n_epochs, self.every_epoch_until = _cadence(every_n_epochs, every_epoch_until)
        self.curve: list[dict[str, Any]] = []
        self._validated: set[int] = set()
        self._pending: int | None = None

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if not trainer.sanity_checking:
            self._validated.add(int(trainer.current_epoch))

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._flush(trainer)
        self._pending = int(trainer.current_epoch)

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._flush(trainer)

    def _flush(self, trainer: pl.Trainer) -> None:
        epoch, self._pending = self._pending, None
        if epoch is None or not trainer.is_global_zero:
            return
        metrics = {
            name: float(value.detach().cpu())
            for name, value in trainer.callback_metrics.items()
            if epoch in self._validated or not name.startswith("val/")
        }
        kept = keeps_epoch(epoch, self.every_n_epochs, self.every_epoch_until)
        self.curve.append({"epoch": epoch, "checkpoint": checkpoint_name(epoch) if kept else None, **metrics})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"epochs": self.curve}, indent=2) + "\n", encoding="utf-8")
