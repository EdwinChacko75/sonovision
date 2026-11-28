"""Multiresolution hash-grid field (Instant-NGP style encoding), pure PyTorch.

Ported numerically unchanged from Tanish's benchmark (``bench/methods/hashgrid.py``; defaults from the
``hashgrid`` entry of ``bench/run.py``). Position -> 12 levels of hashed trilinear feature grids -> small MLP ->
intensity. Pure PyTorch so it runs on the GB10 (arm64) without building tiny-cuda-nn.
Like the Fourier MLP, it predicts intensity from position only: no beam direction, no physics.

Coordinates are mapped to the unit cube from the training points' bounding box padded by ``margin_mm``
(2 mm in the benchmark); query points outside the box are clamped to [0, 1]. Planes are rendered by evaluating
the field at pixel centres, as the benchmark harness did.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from sonovision.data.types import Sweep, VolumeGrid
from sonovision.geometry.transforms import frame_pixel_centers_world
from sonovision.recon.base import IntegrationStatus, MethodInfo, ReconstructionResult, Reconstructor
from sonovision.recon.fourier_mlp import (
    clipped_volume,
    evaluate_chunked,
    resolve_device,
    train_mse,
    validate_device,
)
from sonovision.recon.idw import positive_int, training_points

PRIMES = (1, 2654435761, 805459861)


class HashEncoding(nn.Module):
    res: torch.Tensor
    corners: torch.Tensor
    primes: torch.Tensor

    def __init__(self, levels=12, features=2, log2_table=17, base_res=16, max_res=512):
        super().__init__()
        self.levels, self.features, self.table = levels, features, 2**log2_table
        growth = math.exp((math.log(max_res) - math.log(base_res)) / (levels - 1))
        self.register_buffer(
            "res", torch.tensor([math.floor(base_res * growth**l) for l in range(levels)], dtype=torch.float32)
        )
        self.embeddings = nn.Parameter(torch.empty(levels, self.table, features).uniform_(-1e-4, 1e-4))
        corners = torch.tensor([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        self.register_buffer("corners", corners)  # (8, 3)
        self.register_buffer("primes", torch.tensor(PRIMES, dtype=torch.int64))

    def forward(self, x01: torch.Tensor) -> torch.Tensor:
        """x01: (N, 3) in [0, 1]. Returns (N, levels * features)."""
        out = []
        for l in range(self.levels):
            pos = x01 * self.res[l]
            base = pos.floor().long()
            frac = pos - base  # (N, 3)
            idx = base[:, None, :] + self.corners[None]  # (N, 8, 3)
            h = (idx * self.primes).unbind(-1)
            hashed = (h[0] ^ h[1] ^ h[2]) % self.table  # (N, 8)
            feats = self.embeddings[l][hashed]  # (N, 8, F)
            w = torch.where(self.corners[None].bool(), frac[:, None, :], 1 - frac[:, None, :]).prod(-1)  # (N, 8)
            out.append((feats * w[..., None]).sum(1))
        return torch.cat(out, -1)


class HashField(nn.Module):
    """Benchmark ``HashField``; the table/resolution arguments are passed through to :class:`HashEncoding`
    (the benchmark used its defaults)."""

    def __init__(self, levels=12, features=2, width=64, log2_table=17, base_res=16, max_res=512):
        super().__init__()
        self.enc = HashEncoding(levels, features, log2_table, base_res, max_res)
        self.mlp = nn.Sequential(
            nn.Linear(levels * features, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1)
        )

    def forward(self, x01):
        return torch.sigmoid(self.mlp(self.enc(x01))).squeeze(-1)


class HashGridReconstructor(Reconstructor):
    """Fit :class:`HashField` on every training pixel centre and evaluate it on the grid and on planes."""

    info = MethodInfo(
        name="hashgrid",
        status=IntegrationStatus.SIMPLIFIED,
        reference="Multiresolution hash-grid field (Instant-NGP style encoding), pure PyTorch "
        "(Tanish's benchmark, bench/methods/hashgrid.py)",
        notes="Position -> 12 levels of hashed trilinear feature grids -> small MLP -> intensity. Pure PyTorch so "
        "it runs on the GB10 (arm64) without building tiny-cuda-nn. Like the Fourier MLP, it predicts intensity "
        "from position only: no beam direction, no physics.",
    )

    def __init__(
        self,
        grid_spacing_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0),
        grid_margin_mm: float = 2.0,
        levels: int = 12,
        features: int = 2,
        width: int = 64,
        log2_table: int = 17,
        base_res: int = 16,
        max_res: int = 512,
        steps: int = 3000,
        batch: int = 8192,
        lr: float = 1e-2,
        mlp_lr: float | None = None,
        weight_decay: float = 1e-6,
        betas: tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-15,
        log_every: int = 250,
        margin_mm: float = 2.0,
        seed: int = 0,
        device: str = "auto",
        eval_chunk: int = 65536,
    ) -> None:
        super().__init__(grid_spacing_xyz=grid_spacing_xyz, grid_margin_mm=grid_margin_mm)
        self.levels = positive_int("levels", levels, minimum=2)
        self.features = positive_int("features", features)
        self.width = positive_int("width", width)
        self.log2_table = positive_int("log2_table", log2_table)
        self.base_res = positive_int("base_res", base_res)
        self.max_res = positive_int("max_res", max_res, minimum=self.base_res)
        self.steps = positive_int("steps", steps)
        self.batch = positive_int("batch", batch)
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError(f"lr must be positive finite, got {lr!r}")
        self.lr = float(lr)
        if mlp_lr is not None and (not np.isfinite(mlp_lr) or mlp_lr <= 0):
            raise ValueError(f"mlp_lr must be positive finite or null (lr / 10), got {mlp_lr!r}")
        self.mlp_lr = None if mlp_lr is None else float(mlp_lr)
        if not np.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError(f"weight_decay must be non-negative finite, got {weight_decay!r}")
        self.weight_decay = float(weight_decay)
        try:
            b1, b2 = (float(b) for b in betas)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"betas must be two floats, got {betas!r}") from exc
        if not (0 <= b1 < 1 and 0 <= b2 < 1):
            raise ValueError(f"betas must lie in [0, 1), got {betas!r}")
        self.betas = (b1, b2)
        if not np.isfinite(eps) or eps <= 0:
            raise ValueError(f"eps must be positive finite, got {eps!r}")
        self.eps = float(eps)
        self.log_every = positive_int("log_every", log_every)
        if not np.isfinite(margin_mm) or margin_mm < 0:
            raise ValueError(f"margin_mm must be non-negative finite, got {margin_mm!r}")
        self.margin_mm = float(margin_mm)
        self.seed = positive_int("seed", seed, minimum=0)
        self.device = validate_device(device)
        self.eval_chunk = positive_int("eval_chunk", eval_chunk)

    def hyperparameters(self) -> dict[str, object]:
        return {
            "levels": self.levels,
            "features": self.features,
            "width": self.width,
            "log2_table": self.log2_table,
            "base_res": self.base_res,
            "max_res": self.max_res,
            "steps": self.steps,
            "batch": self.batch,
            "lr": self.lr,
            "mlp_lr": self.lr / 10 if self.mlp_lr is None else self.mlp_lr,
            "weight_decay": self.weight_decay,
            "betas": list(self.betas),
            "eps": self.eps,
            "log_every": self.log_every,
            "margin_mm": self.margin_mm,
            "seed": self.seed,
            "eval_chunk": self.eval_chunk,
        }

    def _fit(self, sweep: Sweep, grid: VolumeGrid) -> ReconstructionResult:
        device = resolve_device(self.device)
        torch.manual_seed(self.seed)
        pts, train_val = training_points(sweep)
        lo, hi = pts.min(0) - self.margin_mm, pts.max(0) + self.margin_mm  # margin; queries outside are clamped
        if not np.all(hi > lo):
            raise ValueError("training points have no spatial extent and margin_mm is 0")

        def to01(a: np.ndarray) -> np.ndarray:
            return np.clip((a - lo) / (hi - lo), 0.0, 1.0)

        x = torch.tensor(to01(pts), dtype=torch.float32, device=device)
        y = torch.tensor(train_val, device=device)

        model = HashField(self.levels, self.features, self.width, self.log2_table, self.base_res, self.max_res).to(
            device
        )
        mlp_lr = self.lr / 10 if self.mlp_lr is None else self.mlp_lr
        opt = torch.optim.Adam(
            [
                {"params": model.enc.parameters(), "lr": self.lr},
                {"params": model.mlp.parameters(), "lr": mlp_lr, "weight_decay": self.weight_decay},
            ],
            betas=self.betas,
            eps=self.eps,
        )
        losses, fit_seconds = train_mse(model, opt, x, y, self.steps, self.batch, self.log_every, device)
        chunk = self.eval_chunk

        def evaluate(points_xyz: np.ndarray) -> np.ndarray:
            q = torch.tensor(to01(points_xyz.reshape(-1, 3)), dtype=torch.float32, device=device)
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
                "n_frames": len(sweep),
                "box_lo_mm": [float(v) for v in lo],
                "box_hi_mm": [float(v) for v in hi],
                "loss_history": losses,
                "optimisation_seconds": fit_seconds,
                "volume_clipped_voxels": clipped,
                "synthetic": synthetic,
            },
        )
