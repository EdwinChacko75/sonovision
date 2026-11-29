"""Per-case optimisation of an UltraGauss Gaussian set (paper Sec 4.6) under Lightning.

Manual optimisation: the paper's adaptive density control changes the number of Gaussians every
``densify.interval`` steps, which needs Adam-state surgery that automatic optimisation does not
allow. Everything else (data module, checkpoints, TensorBoard, ``training.json``) is shared with the
other per-case reconstructors through :func:`sonovision.training.percase.fit_per_case`.
"""

from __future__ import annotations

import math
import time
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sonovision.data.types import VolumeGrid
from sonovision.geometry.transforms import make_pose
from sonovision.recon.implicitvol_core import ssim
from sonovision.recon.ultragauss_core import (
    PARAM_NAMES,
    SOURCE_REVISION,
    DensifyConfig,
    GaussianStore,
    PlaneFrame,
    RenderOutput,
    accumulate_position_gradient,
    chi2_threshold,
    densify_and_prune,
    init_gaussians,
    l1_dssim,
    logit,
    mu_learning_rate,
    render_plane_image,
    reset_opacity,
)

LOSSES = {"l1_dssim", "l1", "mse"}


class UltraGaussModule(pl.LightningModule):
    def __init__(
        self,
        shape_hw: list[int],
        spacing_rc: list[float],
        input_sha256: str,
        centre_mm: list[float],
        scale_mm: float,
        box_lower: list[float],
        box_upper: list[float],
        n_gaussians: int = 100_000,
        beta: float = 1e-4,
        l_init: tuple[float, float] = (4.0, 5.0),
        chi2_p: float = 0.95,
        sigma_max_fraction: float = 0.1,
        alpha_bg: float = 0.01,
        c_bg: float = 0.5,
        shadow: bool = True,
        loss: str = "l1_dssim",
        lambda_dssim: float = 0.2,
        ssim_window: int = 11,
        learning_rate: float = 0.05,
        mu_lr_init: float = 1.6e-4,
        mu_lr_final: float = 1.6e-6,
        mu_lr_decay_steps: int = 30_000,
        densify: dict[str, Any] | None = None,
        pair_budget: int = 4_000_000,
        use_checkpoint: bool = True,
        rasteriser: str = "pairs",
        init_seed: int = 0,
        source_revision: str = SOURCE_REVISION,
    ) -> None:
        super().__init__()
        if min(shape_hw) < 2 or scale_mm <= 0 or len(centre_mm) != 3 or len(box_lower) != 3 or len(box_upper) != 3:
            raise ValueError("Invalid frame shape or coordinate frame")
        if n_gaussians < 1 or pair_budget < 1 or learning_rate <= 0 or mu_lr_init <= 0 or mu_lr_final <= 0:
            raise ValueError("n_gaussians, pair_budget and learning rates must be positive")
        if loss not in LOSSES or not 0 <= lambda_dssim <= 1 or ssim_window < 3 or ssim_window % 2 == 0:
            raise ValueError(f"loss must be one of {sorted(LOSSES)} with lambda_dssim in [0,1] and an odd ssim_window")
        if not (alpha_bg > 0) or not (0 <= c_bg <= 1) or not (0 < chi2_p < 1) or sigma_max_fraction < 0:
            raise ValueError("alpha_bg must be positive, c_bg in [0,1], chi2_p in (0,1), sigma_max_fraction >= 0")
        if source_revision != SOURCE_REVISION:
            raise ValueError("Checkpoint was written by a different UltraGauss revision")
        # Plain containers only: Hydra passes OmegaConf objects, which weights-only checkpoint loading rejects.
        l_init = (float(l_init[0]), float(l_init[1]))
        densify = {str(key): value for key, value in dict(densify or {}).items()}
        self.automatic_optimization = False
        self.save_hyperparameters()
        self.densify_config = DensifyConfig(**densify)
        if self.densify_config.max_gaussians <= 0:
            self.densify_config.max_gaussians = 4 * n_gaussians
        generator = torch.Generator().manual_seed(init_seed)
        # Lambda = L L^T + eps I (Sec 4.6): eps caps every marginal sigma at sigma_max_fraction of the
        # acquisition extent, so no Gaussian can grow to cover whole frames (0 disables the cap).
        self.extent = float(max(u - lo for u, lo in zip(box_upper, box_lower, strict=True)))
        epsilon = 0.0 if sigma_max_fraction == 0 else 1.0 / (sigma_max_fraction * self.extent) ** 2
        self.store = init_gaussians(
            n_gaussians,
            torch.tensor(box_lower),
            torch.tensor(box_upper),
            generator=generator,
            l_init=(float(l_init[0]), float(l_init[1])),
            beta=beta,
            epsilon=epsilon,
        )
        # Background term (Eq 6-7): alpha_BG > 0 via exp, c_BG in [0,1] via sigmoid.
        self.bg_alpha_raw = nn.Parameter(torch.tensor(math.log(alpha_bg)))
        self.bg_colour_raw = nn.Parameter(torch.tensor(logit(min(max(c_bg, 1e-3), 1 - 1e-3))))
        self.centre: torch.Tensor
        self.register_buffer("centre", torch.tensor(centre_mm, dtype=torch.float32))
        self.chi2 = chi2_threshold(chi2_p)
        self.densify_generator = torch.Generator().manual_seed(init_seed + 1)
        self.membership: dict[str, Any] = {}
        self.sampled_training_frame_ids: list[str] = []
        self.density_events: list[dict[str, float]] = []
        self.fit_started: float | None = None

    # ------------------------------------------------------------------ geometry and rendering

    def alpha_bg(self) -> torch.Tensor:
        return torch.exp(self.bg_alpha_raw)

    def c_bg(self) -> torch.Tensor:
        return torch.sigmoid(self.bg_colour_raw)

    def plane(self, pose_mm: torch.Tensor, shape_hw: tuple[int, int], spacing_rc: tuple[float, float]) -> PlaneFrame:
        """Pose in world mm -> probe plane in the normalised fitting frame."""
        scale = float(self.hparams["scale_mm"])
        pose = pose_mm.to(device=self.device, dtype=torch.float32).clone()
        pose[:3, 3] = (pose[:3, 3] - self.centre) / scale
        return PlaneFrame.from_pose(pose, shape_hw, (spacing_rc[0] / scale, spacing_rc[1] / scale))

    def render(
        self,
        pose_mm: torch.Tensor,
        shape_hw: tuple[int, int],
        spacing_rc: tuple[float, float],
        *,
        shadow: bool | None = None,
    ) -> RenderOutput:
        return render_plane_image(
            self.store,
            self.plane(pose_mm, shape_hw, spacing_rc),
            self.alpha_bg(),
            self.c_bg(),
            chi2=self.chi2,
            shadow=bool(self.hparams["shadow"]) if shadow is None else shadow,
            rasteriser=str(self.hparams["rasteriser"]),
            pair_budget=int(self.hparams["pair_budget"]),
            use_checkpoint=bool(self.hparams["use_checkpoint"]),
        )

    def render_plane(
        self,
        pose_mm: torch.Tensor,
        shape_hw: tuple[int, int],
        spacing_rc: tuple[float, float],
        *,
        shadow: bool | None = None,
    ) -> torch.Tensor:
        return self.render(pose_mm, shape_hw, spacing_rc, shadow=shadow).image

    def forward(self, pose_mm: torch.Tensor) -> torch.Tensor:
        return self.render_plane(pose_mm, tuple(self.hparams["shape_hw"]), tuple(self.hparams["spacing_rc"]))

    @torch.no_grad()
    def evaluate_grid(self, grid: VolumeGrid, beam_axis: tuple[int, int] | None = None) -> np.ndarray:
        """Mixture colour (Eq 7) at every voxel centre, rendered one grid plane at a time.

        ``beam_axis = (axis, sign)`` names the grid axis (0 = x, 1 = y, 2 = z in index order) and
        direction along which the Beer-Lambert shadow (Eq 15) integrates, with ``delta`` = 1 / (voxels
        along that axis) exactly as a frame uses 1 / H. ``None`` renders without shadow. The paper only
        ever renders planes, and the colour/attenuation split it learns is identifiable only through
        the shadowed render, so a volume meant to be compared with the frames needs the shadow.
        """
        shape = tuple(int(n) for n in grid.shape_zyx[::-1])  # (nx, ny, nz)
        spacing = tuple(float(s) for s in grid.spacing_xyz)
        direction = np.asarray(grid.direction, dtype=np.float64)
        if beam_axis is None:
            axis, sign = 1, 1  # rows along +y: the plain z-slices, shadow off
        else:
            axis, sign = int(beam_axis[0]), int(np.sign(beam_axis[1]))
            if axis not in (0, 1, 2) or sign == 0:
                raise ValueError("beam_axis must be (axis in {0, 1, 2}, nonzero sign)")
            if not bool(self.hparams["shadow"]):
                raise ValueError("a model fitted without the shadow term has no shadow to export along a beam axis")
        col_axis, normal_axis = (a for a in (0, 1, 2) if a != axis)
        u, v = direction[:, col_axis], sign * direction[:, axis]
        rotation = np.stack([u, v, np.cross(u, v)], axis=1)
        out = np.empty(shape, dtype=np.float32)
        for k in range(shape[normal_axis]):
            ijk = np.zeros(3)
            ijk[normal_axis], ijk[axis] = k, 0 if sign > 0 else shape[axis] - 1
            pose = torch.as_tensor(make_pose(rotation, grid.index_to_world(ijk)), dtype=torch.float32)
            image = self.render_plane(
                pose, (shape[axis], shape[col_axis]), (spacing[axis], spacing[col_axis]), shadow=beam_axis is not None
            )
            if sign < 0:
                image = image.flip(0)
            index: list[int | slice] = [slice(None)] * 3
            index[normal_axis] = k
            out[tuple(index)] = (image if axis < col_axis else image.T).cpu().numpy()
        return out.transpose(2, 1, 0)

    # ------------------------------------------------------------------ training

    def configure_optimizers(self) -> torch.optim.Optimizer:
        lr = float(self.hparams["learning_rate"])
        groups: list[dict[str, Any]] = [
            {"params": [self.store.mu], "lr": float(self.hparams["mu_lr_init"]), "name": "mu"},
            {"params": [self.store.l_raw], "lr": lr, "name": "l_raw"},
            {"params": [self.store.c_raw], "lr": lr, "name": "c_raw"},
            {"params": [self.store.a_raw], "lr": lr, "name": "a_raw"},
            {"params": [self.bg_alpha_raw, self.bg_colour_raw], "lr": lr, "name": "background"},
        ]
        return torch.optim.Adam(groups)

    def on_fit_start(self) -> None:
        precision = str(getattr(self.trainer, "precision", "32-true"))
        if precision not in {"32", "32-true"}:
            raise RuntimeError(
                f"UltraGauss trains in float32 only (Mahalanobis exponentials, lr 0.05); got precision={precision}"
            )
        self.fit_started = time.perf_counter()

    def on_train_epoch_start(self) -> None:
        data = getattr(self.trainer, "datamodule", None)
        if data is not None:
            data.training.epoch = self.current_epoch

    def _loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        kind = self.hparams["loss"]
        if kind == "l1_dssim":
            return l1_dssim(prediction, target, float(self.hparams["lambda_dssim"]), int(self.hparams["ssim_window"]))
        if kind == "l1":
            return (prediction - target).abs().mean()
        return F.mse_loss(prediction, target)

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        self.sampled_training_frame_ids.append(batch["frame_id"][0])
        optimizer = self.optimizers()
        assert not isinstance(optimizer, list)
        raw_optimizer: torch.optim.Optimizer = optimizer.optimizer
        step = int(self.global_step)
        for group in raw_optimizer.param_groups:
            if group.get("name") == "mu":
                group["lr"] = mu_learning_rate(
                    step,
                    float(self.hparams["mu_lr_init"]),
                    float(self.hparams["mu_lr_final"]),
                    int(self.hparams["mu_lr_decay_steps"]),
                )
        optimizer.zero_grad()
        output = self.render(batch["pose"][0], tuple(self.hparams["shape_hw"]), tuple(self.hparams["spacing_rc"]))
        loss = self._loss(output.image, batch["image"][0])
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite reconstruction training loss")
        self.manual_backward(loss)
        plane = self.plane(batch["pose"][0], tuple(self.hparams["shape_hw"]), tuple(self.hparams["spacing_rc"]))
        accumulate_position_gradient(self.store, output.bounds, plane, self.densify_config.grad_statistic)
        optimizer.step()
        self._density_control(raw_optimizer, step + 1)
        self.log("train/loss", loss, on_step=True, on_epoch=True, batch_size=1, prog_bar=True)
        self.log("n_gaussians", float(self.store.n), on_step=True, batch_size=1)
        self.log("n_pairs", float(output.n_pairs), on_step=True, batch_size=1)
        self.log("n_accepted", float(output.bounds.n_accepted), on_step=True, batch_size=1)
        if self.fit_started is not None:
            self.log("wall_seconds", time.perf_counter() - self.fit_started, on_step=True, batch_size=1)
        return loss

    def _density_control(self, optimizer: torch.optim.Optimizer, step: int) -> None:
        config = self.densify_config
        if not config.enabled or step < config.start or step > config.stop:
            return
        if step % config.interval == 0:
            extent = float(
                max(u - lo for u, lo in zip(self.hparams["box_upper"], self.hparams["box_lower"], strict=True))
            )
            stats = densify_and_prune(
                self.store,
                optimizer,
                config,
                extent,
                torch.tensor(self.hparams["box_lower"], device=self.device),
                torch.tensor(self.hparams["box_upper"], device=self.device),
                self.densify_generator,
            )
            self.density_events.append({"step": step, **stats})
        if config.opacity_reset_interval > 0 and step % config.opacity_reset_interval == 0:
            reset_opacity(self.store, optimizer, config.opacity_reset_value)

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        image = self(batch["pose"][0])
        mse = F.mse_loss(image, batch["image"][0])
        if not torch.isfinite(mse):
            raise RuntimeError("Nonfinite reconstruction validation loss")
        self.log("val/loss", mse, batch_size=1)
        self.log("val/ssim", ssim(image, batch["image"][0], int(self.hparams["ssim_window"])), batch_size=1)
        if mse > 0:
            self.log("val/psnr", -10 * torch.log10(mse), batch_size=1)

    # ------------------------------------------------------------------ checkpoints

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        checkpoint["reconstruction_manifest"] = self.membership
        checkpoint["sampled_training_frame_ids"] = self.sampled_training_frame_ids
        checkpoint["density_events"] = self.density_events
        checkpoint["n_gaussians"] = self.store.n
        checkpoint["densify_rng_state"] = self.densify_generator.get_state()

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        self.membership = checkpoint["reconstruction_manifest"]
        self.sampled_training_frame_ids = checkpoint.get("sampled_training_frame_ids", [])
        self.density_events = checkpoint.get("density_events", [])
        rng_state = checkpoint.get("densify_rng_state")
        if rng_state is not None:
            self.densify_generator.set_state(rng_state.cpu())
        elif self.density_events:
            warnings.warn(
                "Legacy UltraGauss checkpoint has no densification RNG state; exact split continuation is unavailable",
                stacklevel=2,
            )
        n = int(checkpoint["state_dict"]["store.mu"].shape[0])
        if n != self.store.n:  # density control changed the count; rebuild before the state dict loads
            zeros = {name: torch.zeros((n, *getattr(self.store, name).shape[1:])) for name in PARAM_NAMES}
            self.store = GaussianStore(
                zeros["mu"], zeros["l_raw"], zeros["c_raw"], zeros["a_raw"], self.store.beta, self.store.epsilon
            )


def snapshot_names(minutes: Sequence[float]) -> dict[float, str]:
    """Checkpoint file name for each positive wall-clock budget, in ascending order of budget.

    Whole minutes keep the two-digit form (``snapshot_t05min.ckpt``); any other budget is written
    out (``snapshot_t5.4min.ckpt``) instead of being rounded onto a neighbour's name. Budgets that
    would still share a name are rejected rather than letting one checkpoint overwrite another.
    """
    names: dict[float, str] = {}
    for budget in sorted({float(m) for m in minutes if m > 0}):
        label = f"{int(budget):02d}" if budget.is_integer() else f"{budget:g}"
        names[budget] = f"snapshot_t{label}min.ckpt"
    if len(set(names.values())) != len(names):
        raise ValueError(f"snapshot_minutes {sorted(names)} do not map to distinct checkpoint names")
    return names


class WallClockSnapshot(pl.Callback):
    """Save checkpoints when wall-clock budgets elapse (the paper reports t = 5 and t = 20 minutes)."""

    def __init__(self, directory: Path, minutes: Sequence[float]) -> None:
        self.directory = Path(directory)
        self.names = snapshot_names(minutes)
        self.pending = list(self.names)
        self.saved: dict[str, str] = {}
        self.started: float | None = None

    def on_train_start(self, trainer: pl.Trainer, module: pl.LightningModule) -> None:
        self.started = time.perf_counter()

    def on_train_batch_end(
        self, trainer: pl.Trainer, module: pl.LightningModule, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        if self.started is None or not self.pending:
            return
        elapsed = (time.perf_counter() - self.started) / 60
        while self.pending and elapsed >= self.pending[0]:
            minutes = self.pending.pop(0)
            name = self.names[minutes]
            trainer.save_checkpoint(self.directory / name)
            self.saved[f"{minutes:g}"] = str(self.directory / name)
