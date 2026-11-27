"""Learned baseline: coordinate MLP with Fourier features, predicting intensity from position.

Same architecture and training as the Nov 5 pilot: 6 frequencies per axis, three 128-unit
ReLU layers, sigmoid output, Adam lr 1e-3, 2,500 steps, batch 4,096.
Not Ultra-NeRF: it has no view direction and no ultrasound physics.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class FourierMLP(nn.Module):
    def __init__(self, n_freq: int = 6, width: int = 128):
        super().__init__()
        self.register_buffer("freq", 2 ** torch.arange(n_freq) * torch.pi)
        d_in = 3 + 3 * 2 * n_freq
        self.net = nn.Sequential(
            nn.Linear(d_in, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, 1), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = (x[:, :, None] * self.freq).flatten(1)
        return self.net(torch.cat([x, v.sin(), v.cos()], 1)).squeeze(-1)


def fit_predict(train_xyz, train_val, query_xyz, seed: int, steps: int = 2500, batch: int = 4096,
                lr: float = 1e-3, device: str = "cuda", log_every: int = 250):
    torch.manual_seed(seed)
    # Normalise coordinates to roughly [-1, 1] using the training points only.
    center = train_xyz.mean(0)
    scale = np.max(np.ptp(train_xyz, axis=0)) / 2
    x = torch.tensor((train_xyz - center) / scale, dtype=torch.float32, device=device)
    y = torch.tensor(train_val, device=device)
    q = torch.tensor((query_xyz - center) / scale, dtype=torch.float32, device=device)

    model = FourierMLP().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(steps):
        idx = torch.randint(len(x), (batch,), device=device)
        loss = F.mse_loss(model(x[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % log_every == 0:
            losses.append([step, float(loss.detach())])
    if device == "cuda":
        torch.cuda.synchronize()
    fit_seconds = time.perf_counter() - start

    with torch.no_grad():
        pred = torch.cat([model(c) for c in q.split(32768)]).cpu().numpy()
    return pred, {"fit_seconds": fit_seconds, "loss_history": losses}, model
