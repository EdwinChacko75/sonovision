"""Per-case UltraGauss reconstruction (Eid et al., ICLR 2026) implemented from the paper."""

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
from sonovision.recon.implicitvol import coordinate_frame
from sonovision.recon.ultragauss_core import PAPER_CITATION, PAPER_URL, SOURCE_REVISION
from sonovision.training.percase import fit_per_case
from sonovision.training.recon_module import ReconstructionDataModule
from sonovision.training.ultragauss_module import UltraGaussModule, WallClockSnapshot, snapshot_names


def _plain(value: Any) -> Any:
    """Hydra/OmegaConf containers and tuples compare as plain lists and dicts."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return value


def dominant_beam_axis(
    poses: np.ndarray, grid: VolumeGrid, tolerance_deg: float
) -> tuple[tuple[int, int], float] | None:
    """Grid axis ``(index, sign)`` nearest the frames' mean beam direction, with the angle between them.

    ``None`` when the beams cancel (no dominant direction) or the nearest grid axis is further than
    ``tolerance_deg`` away: the volume export then renders without shadow.
    """
    beams = np.asarray(poses, dtype=np.float64)[:, :3, 1]  # column 1 of a pose is the row (beam) axis
    mean = beams.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    if norm < 0.5:
        return None
    cosines = (mean / norm) @ np.asarray(grid.direction, dtype=np.float64)
    axis = int(np.argmax(np.abs(cosines)))
    angle = float(np.degrees(np.arccos(min(1.0, abs(float(cosines[axis]))))))
    if angle > tolerance_deg:
        return None
    return (axis, 1 if cosines[axis] >= 0 else -1), angle


PAPER_UNSPECIFIED = [
    "loss function (3DGS default L1 + 0.2 D-SSIM used)",
    "densification thresholds and schedule (3DGS defaults except a recalibrated gradient threshold and no periodic "
    "opacity reset, which collapsed the normalised mixture rendering)",
    "densification gradient statistic for plane intersection (in-plane projection of dLoss/dmu used)",
    "end point and length of the exponential mu learning-rate decay (3DGS 1.6e-6 over 30k steps used)",
    "background term initialisation and constraint (alpha_BG = exp(raw) init 0.01, c_BG = sigmoid(raw) init 0)",
    "colour constraint (sigmoid, init 0.5)",
    "epsilon of Lambda = L L^T + epsilon I (Sec 4.6): set so the largest marginal sigma is sigma_max_fraction = 0.1 "
    "of the acquisition extent, which keeps Gaussians from growing to whole-frame size and makes the 3DGS size prune "
    "a no-op",
    "iteration semantics (one frame per step, drawn with replacement; wall-clock recorded as the paper reports)",
    "3D volume export (the paper only renders planes): mixture colour at voxel centres with the Beer-Lambert shadow "
    "integrated along the fitting frames' mean beam direction when that lies along a grid axis (volume_shadow: "
    "auto). The learned colour/attenuation split is identifiable only through the shadowed render: on TRUSTED 263L "
    "the fitted frames score 37.8 dB with the shadow and 11.5 dB without, and the unshadowed colour volume scores "
    "8.5 dB / 0.44 SSIM against the source volume versus 23.0 dB / 0.85 shadowed",
]


class UltraGaussReconstructor(Reconstructor):
    info = MethodInfo(
        "ultragauss",
        IntegrationStatus.ADAPTED,
        "UltraGauss (Eid, Namburete, Henriques, ICLR 2026), implemented from the paper; official code unreleased",
        PAPER_URL,
        "Probe-plane-intersection Gaussian splatting (Eq 6-15) in pure PyTorch with chi-square box rasterisation, "
        "Beer-Lambert shadowing, the paper's initialisation and learning rates, and 3DGS-style density control. "
        "No reference implementation existed to check against; see licenses/ultragauss.txt for unspecified choices.",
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
        snapshot_minutes: list[float] | None = None,
        device: str = "auto",
        grid_spacing_xyz: tuple[float, float, float] = (1, 1, 1),
        grid_margin_mm: float = 2,
        volume_shadow: str = "auto",
        beam_axis_tolerance_deg: float = 5.0,
    ) -> None:
        super().__init__(grid_spacing_xyz, grid_margin_mm)
        if steps_per_epoch < 1 or not 0 < validation_fraction < 1:
            raise ValueError("positive steps_per_epoch and validation fraction in (0,1) required")
        if volume_shadow not in {"auto", "off"} or not 0 <= beam_axis_tolerance_deg <= 90:
            raise ValueError("volume_shadow must be 'auto' or 'off' and the beam-axis tolerance within [0, 90] degrees")
        self.volume_shadow, self.beam_axis_tolerance_deg = volume_shadow, float(beam_axis_tolerance_deg)
        if checkpoint_path is not None and resume_from is not None:
            raise ValueError("Choose checkpoint inference or training resume, not both")
        self.output_dir, self.model, self.trainer_options = Path(output_dir), dict(model or {}), trainer
        self.steps_per_epoch, self.validation_fraction = steps_per_epoch, validation_fraction
        self.validation_seed, self.seed = validation_seed, seed
        self.checkpoint_path, self.resume_from = checkpoint_path, resume_from
        self.snapshot_minutes = [float(m) for m in (snapshot_minutes or [])]
        snapshot_names(self.snapshot_minutes)  # reject budgets that would share a checkpoint name before fitting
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
            "volume_shadow": self.volume_shadow,
            "beam_axis_tolerance_deg": self.beam_axis_tolerance_deg,
        }

    def _partition(self, sweep: Sweep) -> tuple[Sweep, Sweep]:
        training, validation = split_withheld(sweep, self.validation_fraction, self.validation_seed)
        if validation is None:
            raise ValueError("Reconstruction optimization needs distinct training and validation frames")
        return training, validation

    def default_grid(self, sweep: Sweep) -> VolumeGrid:
        # Validation poses must not determine even the output lattice.
        return super().default_grid(self._partition(sweep)[0])

    def _checkpoint(self, path: str | Path, digest: str, training: Sweep, validation: Sweep) -> UltraGaussModule:
        module = UltraGaussModule.load_from_checkpoint(path, map_location="cpu", weights_only=True)
        if module.hparams["input_sha256"] != digest:
            raise ValueError("Checkpoint input fingerprint differs; refusing possible fitting/held-out leakage")
        for key, value in self.model.items():
            if key not in module.hparams or _plain(module.hparams[key]) != _plain(value):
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
        low, high = sweep_bounds_world(training.poses, training.frame_shape_hw, training.spacing_rc)
        box_lower = [float(v) for v in (low - np.asarray(centre_mm)) / scale_mm]
        box_upper = [float(v) for v in (high - np.asarray(centre_mm)) / scale_mm]
        destination = self.output_dir / sweep.subject_id
        destination.mkdir(parents=True, exist_ok=True)
        path = self.checkpoint_path
        if path is not None:
            module = self._checkpoint(path, digest, training, validation)
        else:
            pl.seed_everything(self.seed, workers=True)
            module = (
                self._checkpoint(self.resume_from, digest, training, validation)
                if self.resume_from is not None
                else UltraGaussModule(
                    list(sweep.frame_shape_hw),
                    list(sweep.spacing_rc),
                    digest,
                    centre_mm,
                    scale_mm,
                    box_lower,
                    box_upper,
                    init_seed=self.seed,
                    **self.model,
                )
            )
        shadow_trained = bool(module.hparams["shadow"])
        beam = (
            dominant_beam_axis(training.poses, grid, self.beam_axis_tolerance_deg)
            if self.volume_shadow == "auto" and shadow_trained
            else None
        )
        if not shadow_trained:
            volume_semantics = (
                "mixture colour (Eq 7) at voxel centres; the model was fitted without the shadow term, so this is "
                "its full render; the Gaussian set is the reconstruction"
            )
        elif beam is None:
            volume_semantics = (
                "mixture colour (Eq 7) at voxel centres without shadow (volume_shadow off or no dominant beam "
                "direction along a grid axis); the Gaussian set is the reconstruction"
            )
        else:
            (axis, sign), angle = beam
            volume_semantics = (
                f"mixture colour (Eq 7) at voxel centres with the Beer-Lambert shadow (Eq 15) integrated along the "
                f"grid {'-' if sign < 0 else '+'}{'xyz'[axis]} axis, the fitting frames' mean beam direction "
                f"({angle:.1f} deg away); the Gaussian set is the reconstruction"
            )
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
            "source_repository": PAPER_URL,
            "citation": PAPER_CITATION,
            "shape_hw": list(sweep.frame_shape_hw),
            "spacing_rc_mm": list(sweep.spacing_rc),
            "coordinate_centre_mm": centre_mm,
            "coordinate_scale_mm": scale_mm,
            "acquisition_box_normalised": [box_lower, box_upper],
            "sampling": "full-frame draws WITH replacement; epoch length is configured draws, not a full dataset pass",
            "steps_per_epoch": self.steps_per_epoch,
            "snapshot_minutes": self.snapshot_minutes,
            "volume_semantics": volume_semantics,
            "volume_shadow": self.volume_shadow,
            "volume_beam_axis": None if beam is None else list(beam[0]),
            "volume_beam_angle_deg": None if beam is None else beam[1],
            "paper_unspecified": PAPER_UNSPECIFIED,
            "deviations": [
                "pure PyTorch (pixel, Gaussian)-pair rasterisation with autograd instead of custom CUDA kernels",
                "linear-probe frames only: the Beer-Lambert shadow integrates straight down image rows (no warp)",
                "known poses from the sweep; the paper's cinesweep experiments use predicted poses",
                "Lightning orchestration with explicit fit/validation/test separation",
            ],
        }
        write_json(destination / "membership.json", membership)
        snapshots: dict[str, str] = {}
        if path is None:
            module.membership = membership
            data = ReconstructionDataModule(training, validation, self.steps_per_epoch, self.seed)
            snapshot = WallClockSnapshot(destination, self.snapshot_minutes)
            path = fit_per_case(
                module,
                data,
                self.trainer_options,
                destination,
                resume_from=self.resume_from,
                extra_callbacks=[snapshot],
            )
            snapshots = snapshot.saved
            write_json(
                destination / "density_events.json", {"events": module.density_events, "n_gaussians": module.store.n}
            )
        device = ("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device
        module.to(torch.device(device)).eval()

        @torch.no_grad()
        def render(pose: np.ndarray, shape_hw: tuple[int, int], spacing_rc: tuple[float, float]) -> np.ndarray:
            pose_tensor = torch.as_tensor(pose, dtype=torch.float32, device=module.device)
            return module.render_plane(pose_tensor, shape_hw, spacing_rc).cpu().numpy().astype(np.float32)

        values = module.evaluate_grid(grid, beam_axis=None if beam is None else beam[0])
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
        return ReconstructionResult(
            volume,
            self.info,
            0.0,
            np.asarray(sweep.poses, dtype=np.float64).copy(),
            sweep.pose_source,
            plane_renderer=render,
            extras={
                **membership,
                "checkpoint_path": str(path),
                "render_device": device,
                "checkpoint_sha256": checkpoint_hash,
                "snapshots": snapshots,
                "n_gaussians": module.store.n,
                "n_density_events": len(module.density_events),
                "alpha_bg": float(module.alpha_bg().detach()),
                "c_bg": float(module.c_bg().detach()),
                "volume_clipped_voxels": clipped,
            },
        )
