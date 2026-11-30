"""Checkpoint cadence and the per-epoch metric record of frame training.

The parity recipe overfits within a few epochs, so every candidate model is chosen among its kept
checkpoints by the validation kidneys' 3D Dice. This callback keeps weight-only checkpoints
``epochNNN.ckpt`` (``NNN`` is the zero-based epoch) for every epoch up to ``every_epoch_until`` and
every ``every_n_epochs`` epochs after that, and writes each epoch's logged metrics to
``training_curve.json`` so the 2D proxy can be compared with the 3D score per checkpoint.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
from lightning.pytorch.callbacks import Checkpoint


def keeps_epoch(epoch: int, every_n_epochs: int | None, every_epoch_until: int | None) -> bool:
    """Whether the zero-based ``epoch`` is kept: the first ``every_epoch_until`` epochs, then every Nth."""
    number = epoch + 1
    if every_epoch_until is not None and number <= every_epoch_until:
        return True
    return bool(every_n_epochs) and number % int(every_n_epochs) == 0  # type: ignore[arg-type]


class EpochCheckpoints(Checkpoint):
    """Weight-only epoch checkpoints on a cadence, plus ``training_curve.json``.

    A :class:`~lightning.pytorch.callbacks.Checkpoint`, so it runs after the module's own epoch-end hook
    and sees that epoch's training metrics as well as its validation metrics.
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        every_n_epochs: int | None = None,
        every_epoch_until: int | None = None,
        curve_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        for name, value in (("every_n_epochs", every_n_epochs), ("every_epoch_until", every_epoch_until)):
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 1):
                raise ValueError(f"{name} must be a positive integer or null")
        self.directory = Path(directory)
        self.every_n_epochs, self.every_epoch_until = every_n_epochs, every_epoch_until
        self.curve_path = None if curve_path is None else Path(curve_path)
        self.curve: list[dict[str, Any]] = []

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if trainer.sanity_checking:
            return
        epoch = int(trainer.current_epoch)
        kept = keeps_epoch(epoch, self.every_n_epochs, self.every_epoch_until)
        checkpoint = self.directory / f"epoch{epoch:03d}.ckpt"
        if kept:
            trainer.save_checkpoint(checkpoint, weights_only=True)
        if self.curve_path is not None and trainer.is_global_zero:
            metrics = {name: float(value.detach().cpu()) for name, value in trainer.callback_metrics.items()}
            self.curve.append({"epoch": epoch, "checkpoint": checkpoint.name if kept else None, **metrics})
            self.curve_path.parent.mkdir(parents=True, exist_ok=True)
            self.curve_path.write_text(json.dumps({"epochs": self.curve}, indent=2) + "\n", encoding="utf-8")
