"""Known-pose per-case optimization using adapted UltraNeRF-Studio components."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch
from hydra.utils import instantiate
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger

from sonovision.data.io import write_json
from sonovision.data.types import Sweep, VolumeGrid
from sonovision.eval.protocols import split_withheld
from sonovision.recon.base import IntegrationStatus, MethodInfo, ReconstructionResult, Reconstructor
from sonovision.recon.compounding import CompoundingReconstructor
from sonovision.recon.studio_core import SOURCE_HASHES, SOURCE_REVISION, SOURCE_URL
from sonovision.training.recon_module import ReconstructionDataModule, StudioModule


def sweep_digest(sweep: Sweep) -> str:
    """Bind a checkpoint to exact input arrays, geometry and IDs (not reference metadata)."""
    result = hashlib.sha256()
    for array in (sweep.images, sweep.poses, np.asarray(sweep.spacing_rc)):
        result.update(str((array.shape, array.dtype)).encode())
        result.update(np.ascontiguousarray(array).tobytes())
    result.update(repr((sweep.subject_id, sweep.frame_ids, sweep.sweep_ids)).encode())
    return result.hexdigest()


class StudioReconstructor(Reconstructor):
    info = MethodInfo(
        "ultranerf_studio",
        IntegrationStatus.ADAPTED,
        "UltraNeRF-Studio ec78eac linear render_method_3",
        SOURCE_URL,
        "Adapted PyTorch/Lightning per-case field. Not a faithful original Ultra-NeRF reproduction. "
        "Volume is clipped compounding of model-rendered fitting planes, not unique acoustic ground truth.",
    )

    def __init__(
        self,
        output_dir: str | Path,
        model: Mapping[str, Any] | None = None,
        trainer: Mapping[str, Any] | None = None,
        steps_per_epoch: int = 8,
        validation_fraction: float = 0.125,
        validation_seed: int = 1,
        seed: int = 0,
        checkpoint_path: str | Path | None = None,
        resume_from: str | Path | None = None,
        device: str = "auto",
        diagnostics: bool = False,
        grid_spacing_xyz: tuple[float, float, float] = (2, 2, 2),
        grid_margin_mm: float = 2,
    ) -> None:
        super().__init__(grid_spacing_xyz, grid_margin_mm)
        if steps_per_epoch < 1 or not 0 < validation_fraction < 1:
            raise ValueError("positive steps_per_epoch and validation fraction in (0,1) required")
        if checkpoint_path is not None and resume_from is not None:
            raise ValueError("Choose checkpoint inference or training resume, not both")
        self.output_dir, self.model, self.trainer_options = Path(output_dir), dict(model or {}), trainer
        self.steps_per_epoch, self.validation_fraction = steps_per_epoch, validation_fraction
        self.validation_seed, self.seed = validation_seed, seed
        self.checkpoint_path, self.resume_from = checkpoint_path, resume_from
        self.device, self.diagnostics = device, diagnostics

    def _partition(self, sweep: Sweep) -> tuple[Sweep, Sweep]:
        training, validation = split_withheld(sweep, self.validation_fraction, self.validation_seed)
        if validation is None:
            raise ValueError("Reconstruction optimization needs distinct training and validation frames")
        return training, validation

    def default_grid(self, sweep: Sweep) -> VolumeGrid:
        # Validation poses must not determine even the output lattice.
        return super().default_grid(self._partition(sweep)[0])

    def _checkpoint(self, path: str | Path, digest: str, training: Sweep, validation: Sweep) -> StudioModule:
        module = StudioModule.load_from_checkpoint(path, map_location="cpu", weights_only=True)
        if module.hparams["input_sha256"] != digest:
            raise ValueError("Checkpoint input fingerprint differs; refusing possible fitting/held-out leakage")
        for key, value in self.model.items():
            if key not in module.hparams or module.hparams[key] != value:
                raise ValueError(f"Model parameter {key} differs from checkpoint")
        if (
            module.membership["fitting_frame_ids"] != training.frame_ids
            or module.membership["validation_frame_ids"] != validation.frame_ids
        ):
            raise ValueError("Checkpoint training/validation membership differs")
        return module

    def _fit(self, sweep: Sweep, grid: VolumeGrid) -> ReconstructionResult:
        if Path(sweep.subject_id).name != sweep.subject_id or sweep.subject_id in {".", ".."}:
            raise ValueError("subject ID must be a safe directory name")
        training, validation = self._partition(sweep)
        digest = sweep_digest(sweep)
        destination = self.output_dir / sweep.subject_id
        destination.mkdir(parents=True, exist_ok=True)
        membership = {
            "subject_id": sweep.subject_id,
            "synthetic": sweep.metadata.get("synthetic", False),
            "input_sha256": digest,
            "fitting_frame_ids": training.frame_ids,
            "validation_frame_ids": validation.frame_ids,
            "grid_source": "training frames only",
            "source_revision": SOURCE_REVISION,
            "source_repository": SOURCE_URL,
            "source_sha256": SOURCE_HASHES,
            "shape_hw": list(sweep.frame_shape_hw),
            "spacing_rc_mm": list(sweep.spacing_rc),
            "render_policy": "fixed seed speckle realization for validation/inference; stochastic training",
            "sampling": "full-frame draws WITH replacement; epoch length is configured draws, not a full dataset pass",
            "steps_per_epoch": self.steps_per_epoch,
            "volume_semantics": "clipped compounding of model-rendered TRAINING planes; display surrogate",
            "deviations": [
                "Lightning orchestration and constant configured Adam learning rate",
                "canonical pixel-zero mm coordinates converted to metres at field boundary",
                "explicit fit/validation/test separation instead of upstream average-pose holdout",
                "no original TensorFlow renderer parity claim; source normalized width-dependent attenuation retained",
            ],
        }
        write_json(destination / "membership.json", membership)
        path = self.checkpoint_path
        if path is not None:
            module = self._checkpoint(path, digest, training, validation)
        else:
            pl.seed_everything(self.seed, workers=True)
            module = (
                self._checkpoint(self.resume_from, digest, training, validation)
                if self.resume_from is not None
                else StudioModule(list(sweep.frame_shape_hw), list(sweep.spacing_rc), digest, **self.model)
            )
            module.membership = membership
            if self.diagnostics:
                module.diagnostics_dir = destination / "diagnostics"
            data = ReconstructionDataModule(training, validation, self.steps_per_epoch, self.seed)
            options = dict(
                self.trainer_options
                or {
                    "_target_": "lightning.pytorch.Trainer",
                    "accelerator": "cpu",
                    "max_epochs": 1,
                    "max_steps": -1,
                    "devices": 1,
                    "enable_progress_bar": False,
                    "log_every_n_steps": 1,
                }
            )
            for key in ("logger", "callbacks", "default_root_dir", "enable_checkpointing"):
                options.pop(key, None)
            if self.resume_from is not None and options.get("max_steps", -1) != -1:
                raise ValueError("Resume supports epoch-bounded runs only; set trainer.max_steps=-1")
            # Saving one unmonitored epoch checkpoint forces an actual epoch-boundary
            # save. save_top_k=0 defers last until train-end in current Lightning,
            # after current_epoch advances, which skips an epoch when resuming.
            checkpoint = ModelCheckpoint(
                dirpath=destination, save_last=True, save_top_k=1, save_on_train_epoch_end=True
            )
            trainer: pl.Trainer = instantiate(
                options,
                logger=TensorBoardLogger(str(destination), name="tb"),
                callbacks=[checkpoint],
                default_root_dir=str(destination),
                enable_checkpointing=True,
                num_sanity_val_steps=0,
            )
            training_device = trainer.strategy.root_device
            if training_device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(training_device)
            trainer.fit(module, datamodule=data, ckpt_path=self.resume_from)
            if trainer.global_step < 1:
                raise RuntimeError("Reconstruction fit completed without any optimizer steps")
            # Use the epoch-boundary checkpoint. Saving again after fit has advanced
            # current_epoch would cause Lightning resume to skip the next epoch.
            path = Path(checkpoint.last_model_path)
            if not path.is_file():
                raise RuntimeError("Lightning did not save the required last checkpoint")
            write_json(
                destination / "training.json",
                {
                    "global_step": trainer.global_step,
                    "sampled_training_frame_ids": module.sampled_training_frame_ids,
                    "metrics": {k: float(v.detach().cpu()) for k, v in trainer.callback_metrics.items()},
                    "training_device": str(training_device),
                    "gpu_name": torch.cuda.get_device_name(training_device) if training_device.type == "cuda" else None,
                    "checkpoint": str(path),
                    "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(training_device)
                    if training_device.type == "cuda"
                    else None,
                },
            )
        device = ("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device
        module.to(torch.device(device)).eval()

        @torch.no_grad()
        def render(pose: np.ndarray, shape_hw: tuple[int, int], spacing_rc: tuple[float, float]) -> np.ndarray:
            return (
                module.render_maps(
                    torch.as_tensor(pose, dtype=torch.float32, device=module.device),
                    shape_hw,
                    spacing_rc,
                    seed=int(module.hparams["render_seed"]),
                )["intensity_map"][0, 0]
                .cpu()
                .numpy()
            )

        # An acoustic field is not a unique B-mode volume. Export an explicitly labelled
        # display surrogate from fitting-plane synthesis; evaluation uses the raw model renderer.
        synthesized = np.stack([render(pose, training.frame_shape_hw, training.spacing_rc) for pose in training.poses])
        clipped = int(((synthesized < 0) | (synthesized > 1)).sum())
        surrogate = replace(
            training,
            images=np.clip(synthesized, 0, 1),
            masks=None,
            labels=None,
            metadata={"synthetic": sweep.metadata.get("synthetic", False)},
        )
        compounded = CompoundingReconstructor(method="nearest", hole_fill_radius_vox=0).fit(surrogate, grid)
        with Path(path).open("rb") as stream:
            checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        volume = replace(
            compounded.volume,
            metadata={
                **compounded.volume.metadata,
                "method": self.info.to_dict(),
                "volume_semantics": membership["volume_semantics"],
                "display_notice": "Display surrogate: compounded neural training-plane renders; not reference anatomy.",
                "checkpoint_sha256": checkpoint_hash,
            },
        )
        return ReconstructionResult(
            volume,
            self.info,
            0.0,
            sweep.poses,
            sweep.pose_source,
            plane_renderer=render,
            extras={
                **compounded.extras,
                **membership,
                "checkpoint_path": str(path),
                "checkpoint_sha256": checkpoint_hash,
                "display_clipped_pixels": clipped,
            },
        )
