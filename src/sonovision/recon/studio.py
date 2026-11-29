"""Known-pose per-case optimization using adapted UltraNeRF-Studio components."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch

from sonovision.data.io import write_json
from sonovision.data.types import Sweep, VolumeGrid
from sonovision.eval.protocols import split_withheld
from sonovision.recon.base import IntegrationStatus, MethodInfo, ReconstructionResult, Reconstructor
from sonovision.recon.compounding import CompoundingReconstructor
from sonovision.recon.digest import file_sha256, plain, sweep_digest
from sonovision.recon.studio_core import SOURCE_HASHES, SOURCE_REVISION, SOURCE_URL
from sonovision.training.percase import fit_per_case
from sonovision.training.recon_module import ReconstructionDataModule, StudioModule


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

    def cache_params(self) -> dict[str, Any] | None:
        # A fresh fit is the measured, stochastic O4 cost and is never reused; a render from a saved
        # checkpoint is reproducible and worth keeping as a volume-only cache entry.
        if self.checkpoint_path is None:
            return None
        return {
            "checkpoint_sha256": file_sha256(self.checkpoint_path),
            "source_revision": SOURCE_REVISION,  # the renderer that turns the checkpoint into a volume
            "validation_fraction": self.validation_fraction,  # the membership guard _checkpoint() applies
            "validation_seed": self.validation_seed,
            "grid_spacing_xyz": list(self.grid_spacing_xyz),
            "grid_margin_mm": self.grid_margin_mm,
            "model": plain(self.model),
        }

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
            # Positions in the sweep given to fit(): frame ids alone can repeat between acquisition sweeps.
            "validation_frame_indices": sorted(
                set(range(len(sweep))) - {int(i) for i in training.metadata["source_frame_indices"]}
            ),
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
            path = fit_per_case(module, data, self.trainer_options, destination, resume_from=self.resume_from)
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
            metadata={
                "synthetic": sweep.metadata.get("synthetic", False),
                **({"rigid_atol": training.metadata["rigid_atol"]} if "rigid_atol" in training.metadata else {}),
            },
        )
        compounded = CompoundingReconstructor(method="nearest", hole_fill_radius_vox=0).fit(surrogate, grid)
        checkpoint_hash = file_sha256(path)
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
                "render_device": device,
                "checkpoint_sha256": checkpoint_hash,
                "display_clipped_pixels": clipped,
            },
        )
