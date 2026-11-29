"""Scalar Gaussian field: intensity = sum of 2,048 anisotropic (axis-aligned) Gaussians + bias.

Ported unchanged from experiments/legacy/gaussian_ultrasound_study.py (Nov 5): centres start at
random training points, lr 5e-4, 10,000 steps, batch 2,048.
NOT UltraGauss and not ultrasound Gaussian splatting: there is no probe-plane rendering model.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class GaussianField(nn.Module):
    def __init__(self, init_points: torch.Tensor, n: int = 2048):
        super().__init__()
        ids = torch.randperm(len(init_points), device=init_points.device)[:n]
        self.centers = nn.Parameter(init_points[ids].clone())
        self.log_scales = nn.Parameter(torch.full((n, 3), -3.2, device=init_points.device))
        self.weights = nn.Parameter(torch.full((n,), 0.02, device=init_points.device))
        self.bias = nn.Parameter(torch.tensor(0.0, device=init_points.device))

    def forward(self, x):
        # Squared Mahalanobis distance to every Gaussian, without an N x K x 3 tensor.
        inv = self.log_scales.clamp(-5.0, 0.0).exp().square().reciprocal()
        d = x.square() @ inv.T - 2 * x @ (self.centers * inv).T + (self.centers.square() * inv).sum(-1)
        return (torch.exp(-0.5 * d.clamp_min(0)) * self.weights).sum(-1) + self.bias


def fit_predict(problem, seed: int, steps: int = 10000, batch: int = 2048, lr: float = 5e-4, device: str = "cuda", **_):
    torch.manual_seed(seed)
    pts = problem.train_xyz
    center = pts.mean(0)
    scale = np.max(np.ptp(pts, axis=0)) / 2
    x = torch.tensor((pts - center) / scale, dtype=torch.float32, device=device)
    y = torch.tensor(problem.train_val, device=device)
    q = torch.tensor((problem.query_xyz - center) / scale, dtype=torch.float32, device=device)

    model = GaussianField(x).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for step in range(steps):
        idx = torch.randint(len(x), (batch,), device=device)
        loss = F.mse_loss(model(x[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 250 == 0:
            losses.append([step, float(loss.detach())])
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    fit_seconds = time.perf_counter() - start
    with torch.no_grad():
        pred = torch.cat([model(c) for c in q.split(4096)]).cpu().numpy()
    return pred.reshape(problem.n_test, *problem.shape_hw), {"fit_seconds": fit_seconds, "loss_history": losses}
