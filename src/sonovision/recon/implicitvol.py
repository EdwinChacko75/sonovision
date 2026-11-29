"""Per-case implicit volume using adapted ImplicitVol components (known poses, optional refinement)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch

from sonovision.data.io import write_json
from sonovision.data.types import Sweep, Volume, VolumeGrid
from sonovision.eval.protocols import split_withheld
from sonovision.geometry.transforms import sweep_bounds_world
from sonovision.recon.base import IntegrationStatus, MethodInfo, ReconstructionResult, Reconstructor
from sonovision.recon.digest import file_sha256, plain, sweep_digest
from sonovision.recon.implicitvol_core import SOURCE_HASHES, SOURCE_REVISION, SOURCE_URL
from sonovision.training.implicitvol_module import ImplicitVolModule
from sonovision.training.percase import fit_per_case
from sonovision.training.recon_module import ReconstructionDataModule


def coordinate_frame(sweep: Sweep) -> tuple[list[float], float]:
    """Centre (mm) and half-extent (mm) of the fitting frames' bounding box.

    Upstream normalises voxel coordinates by half the volume size so the field sees ~[-1, 1];
    the same scaling applied to physical millimetres keeps the SIREN input range it was tuned for.
    """
    low, high = sweep_bounds_world(sweep.poses, sweep.frame_shape_hw, sweep.spacing_rc)
    centre = (low + high) / 2
    scale = float(np.max(high - low) / 2)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Fitting frames have no spatial extent")
    return [float(c) for c in centre], scale


class ImplicitVolReconstructor(Reconstructor):
    CACHE_REVISION = 2  # 2: a checkpoint render reports the checkpoint's own pose refinement

    info = MethodInfo(
        "implicitvol",
        IntegrationStatus.ADAPTED,
        "ImplicitVol (Yeung et al. 2021/2024), revision 996f6ea, known-pose adaptation",
        SOURCE_URL,
        "Upstream SIREN field, encoding, SSIM loss and schedule; "
        "coordinates are physical mm normalised by the fitting bounding box; poses are known "
        "(optional per-frame delta refinement) instead of PlaneInVol predictions. Not sensorless.",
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
        grid_spacing_xyz: tuple[float, float, float] = (1, 1, 1),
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
        self.device = device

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

    @property
    def supports_pose_estimation(self) -> bool:
        return bool(self.model.get("refine_poses", False))

    def _partition(self, sweep: Sweep) -> tuple[Sweep, Sweep]:
        training, validation = split_withheld(sweep, self.validation_fraction, self.validation_seed)
        if validation is None:
            raise ValueError("Reconstruction optimization needs distinct training and validation frames")
        return training, validation

    def default_grid(self, sweep: Sweep) -> VolumeGrid:
        # Validation poses must not determine even the output lattice.
        return super().default_grid(self._partition(sweep)[0])

    def _checkpoint(self, path: str | Path, digest: str, training: Sweep, validation: Sweep) -> ImplicitVolModule:
        module = ImplicitVolModule.load_from_checkpoint(path, map_location="cpu", weights_only=True)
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
        centre_mm, scale_mm = coordinate_frame(training)
        destination = self.output_dir / sweep.subject_id
        destination.mkdir(parents=True, exist_ok=True)
        path = self.checkpoint_path
        if path is None:
            pl.seed_everything(self.seed, workers=True)  # before a new field draws its initial weights
        source = path if path is not None else self.resume_from
        module = (
            self._checkpoint(source, digest, training, validation)
            if source is not None
            else ImplicitVolModule(
                list(sweep.frame_shape_hw),
                list(sweep.spacing_rc),
                digest,
                centre_mm,
                scale_mm,
                len(training),
                **self.model,
            )
        )
        # Whether poses are refined belongs to the model being rendered. A checkpoint carries its own
        # setting, which the caller's ``model`` overrides may omit; reading it from them would return
        # the unrefined input poses, labelled as tracked, for a checkpoint trained with refinement.
        refine = module.poses is not None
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
            "coordinate_centre_mm": centre_mm,
            "coordinate_scale_mm": scale_mm,
            "pose_refinement": refine,
            "sampling": "full-frame draws WITH replacement; epoch length is configured draws, not a full dataset pass",
            "steps_per_epoch": self.steps_per_epoch,
            "volume_semantics": (
                "field sampled at voxel centres and clipped to [0, 1]; the field itself is the reconstruction"
            ),
            "deviations": [
                "known input poses (optional per-frame delta refinement) instead of PlaneInVol predicted poses",
                "physical mm coordinates normalised by the fitting bounding box instead of voxel/half-size",
                "learning-rate decays expressed in optimiser steps rather than upstream 128-frame epochs",
                "upstream periodic field re-initialisation during the pose warm-up is not reproduced",
                "Lightning orchestration with explicit fit/validation/test separation",
            ],
        }
        write_json(destination / "membership.json", membership)
        if path is None:
            module.membership = membership
            data = ReconstructionDataModule(training, validation, self.steps_per_epoch, self.seed)
            path = fit_per_case(module, data, self.trainer_options, destination, resume_from=self.resume_from)
        device = ("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device
        module.to(torch.device(device)).eval()

        @torch.no_grad()
        def render(pose: np.ndarray, shape_hw: tuple[int, int], spacing_rc: tuple[float, float]) -> np.ndarray:
            pose_tensor = torch.as_tensor(pose, dtype=torch.float32, device=module.device)
            return module.render_plane(pose_tensor, shape_hw, spacing_rc).cpu().numpy().astype(np.float32)

        with torch.no_grad():
            centres = grid.voxel_centers_world().reshape(-1, 3)
            values = module.evaluate_points(torch.as_tensor(centres, dtype=torch.float32)).cpu().numpy()
            values = values.reshape(grid.shape_zyx)
        clipped = int(((values < 0) | (values > 1)).sum())
        checkpoint_hash = file_sha256(path)
        volume = Volume(
            np.clip(values, 0, 1).astype(np.float32),
            grid,
            metadata={
                "method": self.info.to_dict(),
                "volume_semantics": membership["volume_semantics"],
                "checkpoint_sha256": checkpoint_hash,
            },
        )
        poses = np.asarray(sweep.poses, dtype=np.float64).copy()
        pose_stats: dict[str, float] = {}
        if refine:
            fitted = module.refined_poses(training.poses)
            fitting_index = np.asarray(training.metadata["source_frame_indices"], dtype=int)
            poses[fitting_index] = fitted
            assert module.poses is not None
            rotation_deg = np.degrees(np.abs(module.poses.rotation.detach().cpu().numpy())).max()
            translation_mm = np.abs(module.poses.translation.detach().cpu().numpy()).max()
            pose_stats = {
                "max_pose_rotation_delta_deg": float(rotation_deg),
                "max_pose_translation_delta_mm": float(translation_mm),
            }
        return ReconstructionResult(
            volume,
            self.info,
            0.0,
            poses,
            "estimated" if refine else sweep.pose_source,
            plane_renderer=render,
            extras={
                **membership,
                **pose_stats,
                "checkpoint_path": str(path),
                "render_device": device,
                "checkpoint_sha256": checkpoint_hash,
                "volume_clipped_voxels": clipped,
            },
        )
