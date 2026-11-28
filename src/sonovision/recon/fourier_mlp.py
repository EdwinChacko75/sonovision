"""Learned baseline: coordinate MLP with Fourier features, predicting intensity from position.

Ported numerically unchanged from Tanish's benchmark (``bench/methods/fourier_mlp.py``; defaults from the
``fourier_mlp`` entry of ``bench/run.py``). Same architecture and training as the Nov 5 pilot: 6 frequencies per
axis, three 128-unit ReLU layers, sigmoid output, Adam lr 1e-3, 2,500 steps, batch 4,096.
Not Ultra-NeRF: it has no view direction and no ultrasound physics.

Coordinates are normalised to roughly [-1, 1] with the centre (mean) and scale (largest peak-to-peak / 2) of the
training points only. Planes are rendered by evaluating the field at pixel centres, as the benchmark harness did.

The training loop, device resolution and chunked evaluation are shared with
:mod:`sonovision.recon.hashgrid` and :mod:`sonovision.recon.gaussian_field`, whose benchmark sources repeat them.
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sonovision.data.types import Sweep, Volume, VolumeGrid
from sonovision.geometry.transforms import frame_pixel_centers_world
from sonovision.recon.base import IntegrationStatus, MethodInfo, ReconstructionResult, Reconstructor
from sonovision.recon.idw import positive_int, training_points


class FourierMLP(nn.Module):
    freq: torch.Tensor

    def __init__(self, n_freq: int = 6, width: int = 128):
        super().__init__()
        self.register_buffer("freq", 2 ** torch.arange(n_freq) * torch.pi)
        d_in = 3 + 3 * 2 * n_freq
        self.net = nn.Sequential(
            nn.Linear(d_in, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = (x[:, :, None] * self.freq).flatten(1)
        return self.net(torch.cat([x, v.sin(), v.cos()], 1)).squeeze(-1)


# ----------------------------------------------------------------------------- shared helpers
def validate_device(device: str) -> str:
    """Accept ``auto``, ``cpu``, ``cuda`` or ``cuda:N`` at construction time."""
    if not isinstance(device, str) or not (device in ("auto", "cpu") or device.startswith("cuda")):
        raise ValueError(f"device must be 'auto', 'cpu', 'cuda' or 'cuda:N', got {device!r}")
    return device


def resolve_device(device: str) -> str:
    """``auto`` -> cuda when available else cpu; a CUDA request without CUDA is an error."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError(f"device {device!r} requested but CUDA is not available")
    return device


def train_mse(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    steps: int,
    batch: int,
    log_every: int,
    device: str,
) -> tuple[list[list[float]], float]:
    """The benchmark training loop: uniform random mini-batches, MSE, one Adam step per iteration.

    Returns ``(loss_history, seconds)`` where ``loss_history`` is ``[[step, loss], ...]`` sampled every
    ``log_every`` steps and ``seconds`` is wall-clock time between CUDA-synchronised fences (the benchmark's
    ``fit_seconds``). The random-number stream is consumed exactly as in ``bench/methods``.
    """
    losses: list[list[float]] = []
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for step in range(steps):
        idx = torch.randint(len(x), (batch,), device=device)
        loss = F.mse_loss(model(x[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % log_every == 0:
            losses.append([step, float(loss.detach())])
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    return losses, time.perf_counter() - start


@torch.no_grad()
def evaluate_chunked(model: nn.Module, q: torch.Tensor, chunk: int) -> np.ndarray:
    """Field values at normalised query points ``q`` ``[N, 3]``, evaluated ``chunk`` rows at a time."""
    return torch.cat([model(c) for c in q.split(chunk)]).cpu().numpy()


def centre_scale(train_xyz: np.ndarray) -> tuple[np.ndarray, float]:
    """Benchmark normalisation: centre = mean, scale = largest peak-to-peak extent / 2 (training points only)."""
    center = train_xyz.mean(0)
    scale = np.max(np.ptp(train_xyz, axis=0)) / 2
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("training points have no spatial extent")
    return center, scale


def clipped_volume(values: np.ndarray, grid: VolumeGrid, metadata: dict[str, object]) -> tuple[Volume, int]:
    """Clip field values to [0, 1] on ``grid``; also returns how many voxels were outside the range."""
    values = values.reshape(grid.shape_zyx)
    clipped = int(((values < 0) | (values > 1)).sum())
    return Volume(np.clip(values, 0.0, 1.0).astype(np.float32), grid, metadata=metadata), clipped


class FourierMLPReconstructor(Reconstructor):
    """Fit :class:`FourierMLP` on every training pixel centre and evaluate it on the grid and on planes."""

    info = MethodInfo(
        name="fourier_mlp",
        status=IntegrationStatus.SIMPLIFIED,
        reference="Learned baseline: coordinate MLP with Fourier features, predicting intensity from position "
        "(Tanish's benchmark, bench/methods/fourier_mlp.py; Nov 5 pilot)",
        notes="Same architecture and training as the Nov 5 pilot: 6 frequencies per axis, three 128-unit ReLU "
        "layers, sigmoid output, Adam lr 1e-3, 2,500 steps, batch 4,096. Not Ultra-NeRF: it has no view "
        "direction and no ultrasound physics.",
    )

    def __init__(
        self,
        grid_spacing_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0),
        grid_margin_mm: float = 2.0,
        n_freq: int = 6,
        width: int = 128,
        steps: int = 2500,
        batch: int = 4096,
        lr: float = 1e-3,
        log_every: int = 250,
        seed: int = 0,
        device: str = "auto",
        eval_chunk: int = 32768,
    ) -> None:
        super().__init__(grid_spacing_xyz=grid_spacing_xyz, grid_margin_mm=grid_margin_mm)
        self.n_freq = positive_int("n_freq", n_freq)
        self.width = positive_int("width", width)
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
            "n_freq": self.n_freq,
            "width": self.width,
            "steps": self.steps,
            "batch": self.batch,
            "lr": self.lr,
            "log_every": self.log_every,
            "seed": self.seed,
            "eval_chunk": self.eval_chunk,
        }

    def _fit(self, sweep: Sweep, grid: VolumeGrid) -> ReconstructionResult:
        device = resolve_device(self.device)
        train_xyz, train_val = training_points(sweep)
        torch.manual_seed(self.seed)
        # Normalise coordinates to roughly [-1, 1] using the training points only.
        center, scale = centre_scale(train_xyz)
        x = torch.tensor((train_xyz - center) / scale, dtype=torch.float32, device=device)
        y = torch.tensor(train_val, device=device)

        model = FourierMLP(self.n_freq, self.width).to(device)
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
                "n_training_points": len(train_xyz),
                "n_frames": len(sweep),
                "coordinate_center_mm": [float(c) for c in center],
                "coordinate_scale_mm": float(scale),
                "loss_history": losses,
                "optimisation_seconds": fit_seconds,
                "volume_clipped_voxels": clipped,
                "synthetic": synthetic,
            },
        )
