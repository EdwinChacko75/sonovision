"""Shared Lightning orchestration for per-case (one subject, one fit) reconstruction methods.

Both neural reconstructors (adapted UltraNeRF-Studio, adapted ImplicitVol) optimise a fresh
model per subject. This helper owns the Trainer construction, the epoch-boundary checkpoint
that makes resume exact, and the ``training.json`` record, so the two reconstructors differ
only in their model and loss.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import torch
from hydra.utils import instantiate
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger

from sonovision.data.io import write_json

DEFAULT_TRAINER: dict[str, Any] = {
    "_target_": "lightning.pytorch.Trainer",
    "accelerator": "cpu",
    "max_epochs": 1,
    "max_steps": -1,
    "devices": 1,
    "enable_progress_bar": False,
    "log_every_n_steps": 1,
}


def fit_per_case(
    module: pl.LightningModule,
    data: pl.LightningDataModule,
    trainer_options: Mapping[str, Any] | None,
    destination: Path,
    *,
    resume_from: str | Path | None = None,
    extra_callbacks: list[pl.Callback] | None = None,
) -> Path:
    """Fit ``module`` on ``data`` under ``destination`` and return the epoch-boundary checkpoint path.

    ``trainer.max_time`` (wall-clock budget) is honoured, but a run stopped by it ends mid-epoch and is
    not resumable; use epoch bounds when resume matters.
    """
    options = dict(trainer_options or DEFAULT_TRAINER)
    for key in ("logger", "callbacks", "default_root_dir", "enable_checkpointing"):
        options.pop(key, None)
    if resume_from is not None and (options.get("max_steps", -1) != -1 or options.get("max_time")):
        raise ValueError("Resume supports epoch-bounded runs only; set trainer.max_steps=-1 and no max_time")
    # Saving one unmonitored epoch checkpoint forces an actual epoch-boundary save.
    # save_top_k=0 defers last until train-end in current Lightning, after current_epoch
    # advances, which skips an epoch when resuming.
    checkpoint = ModelCheckpoint(dirpath=destination, save_last=True, save_top_k=1, save_on_train_epoch_end=True)
    trainer: pl.Trainer = instantiate(
        options,
        logger=TensorBoardLogger(str(destination), name="tb"),
        callbacks=[checkpoint, *(extra_callbacks or [])],
        default_root_dir=str(destination),
        enable_checkpointing=True,
        num_sanity_val_steps=0,
    )
    training_device = trainer.strategy.root_device
    if training_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(training_device)
    trainer.fit(module, datamodule=data, ckpt_path=resume_from)
    if trainer.global_step < 1:
        raise RuntimeError("Reconstruction fit completed without any optimizer steps")
    # Use the epoch-boundary checkpoint. Saving again after fit has advanced current_epoch
    # would cause Lightning resume to skip the next epoch.
    path = Path(checkpoint.last_model_path)
    if not path.is_file():
        raise RuntimeError("Lightning did not save the required last checkpoint")
    write_json(
        destination / "training.json",
        {
            "global_step": trainer.global_step,
            "sampled_training_frame_ids": list(getattr(module, "sampled_training_frame_ids", [])),
            "metrics": {k: float(v.detach().cpu()) for k, v in trainer.callback_metrics.items()},
            "training_device": str(training_device),
            "gpu_name": torch.cuda.get_device_name(training_device) if training_device.type == "cuda" else None,
            "checkpoint": str(path),
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(training_device)
            if training_device.type == "cuda"
            else None,
        },
    )
    return path
