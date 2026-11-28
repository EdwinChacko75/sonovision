"""Scalar Gaussian field: intensity = sum of 2,048 anisotropic (axis-aligned) Gaussians + bias.

Ported numerically unchanged from Tanish's benchmark (``bench/methods/gaussian_field.py``; defaults from the
``gaussian_field`` entry of ``bench/run.py``), itself ported unchanged from
``experiments/legacy/gaussian_ultrasound_study.py`` (Nov 5): centres start at random training points, lr 5e-4,
10,000 steps, batch 2,048.
NOT UltraGauss and not ultrasound Gaussian splatting: there is no probe-plane rendering model.

Coordinates are normalised to roughly [-1, 1] with the centre (mean) and scale (largest peak-to-peak / 2) of the
training points only. The field has no output non-linearity, so rendered planes are returned unclipped as the
benchmark harness scored them; only the exported volume is clipped to [0, 1].
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from sonovision.data.types import Sweep, VolumeGrid
from sonovision.geometry.transforms import frame_pixel_centers_world
from sonovision.recon.base import IntegrationStatus, MethodInfo, ReconstructionResult, Reconstructor
from sonovision.recon.fourier_mlp import (
    centre_scale,
    clipped_volume,
    evaluate_chunked,
    resolve_device,
    train_mse,
    validate_device,
)
from sonovision.recon.idw import positive_int, training_points


class GaussianField(nn.Module):
    """Benchmark ``GaussianField``; ``init_log_scale`` and ``init_weight`` expose its hard-coded initial values."""

    def __init__(
        self, init_points: torch.Tensor, n: int = 2048, init_log_scale: float = -3.2, init_weight: float = 0.02
    ):
        super().__init__()
        ids = torch.randperm(len(init_points), device=init_points.device)[:n]
        self.centers = nn.Parameter(init_points[ids].clone())
        self.log_scales = nn.Parameter(torch.full((len(ids), 3), init_log_scale, device=init_points.device))
        self.weights = nn.Parameter(torch.full((len(ids),), init_weight, device=init_points.device))
        self.bias = nn.Parameter(torch.tensor(0.0, device=init_points.device))

    def forward(self, x):
        # Squared Mahalanobis distance to every Gaussian, without an N x K x 3 tensor.
        inv = self.log_scales.clamp(-5.0, 0.0).exp().square().reciprocal()
        d = x.square() @ inv.T - 2 * x @ (self.centers * inv).T + (self.centers.square() * inv).sum(-1)
        return (torch.exp(-0.5 * d.clamp_min(0)) * self.weights).sum(-1) + self.bias


class GaussianFieldReconstructor(Reconstructor):
    """Fit :class:`GaussianField` on every training pixel centre and evaluate it on the grid and on planes."""

    info = MethodInfo(
        name="gaussian_field",
        status=IntegrationStatus.SIMPLIFIED,
        reference="Scalar Gaussian field: intensity = sum of 2,048 anisotropic (axis-aligned) Gaussians + bias "
        "(Tanish's benchmark, bench/methods/gaussian_field.py; ported unchanged from "
        "experiments/legacy/gaussian_ultrasound_study.py, Nov 5)",
        notes="Centres start at random training points, lr 5e-4, 10,000 steps, batch 2,048. NOT UltraGauss and "
        "not ultrasound Gaussian splatting: there is no probe-plane rendering model.",
    )

    def __init__(
        self,
        grid_spacing_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0),
        grid_margin_mm: float = 2.0,
        n_gaussians: int = 2048,
        init_log_scale: float = -3.2,
        init_weight: float = 0.02,
        steps: int = 10000,
        batch: int = 2048,
        lr: float = 5e-4,
        log_every: int = 250,
        seed: int = 0,
        device: str = "auto",
        eval_chunk: int = 4096,
    ) -> None:
        super().__init__(grid_spacing_xyz=grid_spacing_xyz, grid_margin_mm=grid_margin_mm)
        self.n_gaussians = positive_int("n_gaussians", n_gaussians)
        if not np.isfinite(init_log_scale):
            raise ValueError(f"init_log_scale must be finite, got {init_log_scale!r}")
        self.init_log_scale = float(init_log_scale)
        if not np.isfinite(init_weight):
            raise ValueError(f"init_weight must be finite, got {init_weight!r}")
        self.init_weight = float(init_weight)
        self.steps = positive_int("steps", steps)
        self.batch = positive_int("batch", batch)
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError(f"lr must be positive finite, got {lr!r}")
        self.lr = float(lr)
        self.log_every = positive_int("log_every", log_every)
        self.seed = positive_int("seed", seed, minimum=0)
        self.device = validate_device(device)
        self.eval_chunk = positive_int("eval_chunk", eval_chunk)

    def hyperparameters(self) -> dict[str, object]:
        return {
            "n_gaussians": self.n_gaussians,
            "init_log_scale": self.init_log_scale,
            "init_weight": self.init_weight,
            "steps": self.steps,
            "batch": self.batch,
            "lr": self.lr,
            "log_every": self.log_every,
            "seed": self.seed,
            "eval_chunk": self.eval_chunk,
        }

    def _fit(self, sweep: Sweep, grid: VolumeGrid) -> ReconstructionResult:
        device = resolve_device(self.device)
        torch.manual_seed(self.seed)
        pts, train_val = training_points(sweep)
        center, scale = centre_scale(pts)
        x = torch.tensor((pts - center) / scale, dtype=torch.float32, device=device)
        y = torch.tensor(train_val, device=device)

        model = GaussianField(x, self.n_gaussians, self.init_log_scale, self.init_weight).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        losses, fit_seconds = train_mse(model, opt, x, y, self.steps, self.batch, self.log_every, device)
        chunk = self.eval_chunk

        def evaluate(points_xyz: np.ndarray) -> np.ndarray:
            q = torch.tensor((points_xyz.reshape(-1, 3) - center) / scale, dtype=torch.float32, device=device)
            return evaluate_chunked(model, q, chunk)

        def render(pose: np.ndarray, shape_hw: tuple[int, int], spacing_rc: tuple[float, float]) -> np.ndarray:
            return evaluate(frame_pixel_centers_world(pose, shape_hw, spacing_rc)).reshape(shape_hw).astype(np.float32)

        params = self.hyperparameters()
        synthetic = bool(sweep.metadata.get("synthetic", False))
        volume, clipped = clipped_volume(
            evaluate(grid.voxel_centers_world()),
            grid,
            {"method": self.info.to_dict(), "synthetic": synthetic, "hyperparameters": params},
        )
        return ReconstructionResult(
            volume=volume,
            method=self.info,
            fit_seconds=0.0,
            poses=sweep.poses.copy(),
            pose_source=sweep.pose_source,
            plane_renderer=render,
            extras={
                **params,
                "device": device,
                "n_training_points": len(pts),
                "n_gaussians_effective": int(model.centers.shape[0]),
                "n_frames": len(sweep),
                "coordinate_center_mm": [float(c) for c in center],
                "coordinate_scale_mm": float(scale),
                "loss_history": losses,
                "optimisation_seconds": fit_seconds,
                "volume_clipped_voxels": clipped,
                "synthetic": synthetic,
            },
        )
