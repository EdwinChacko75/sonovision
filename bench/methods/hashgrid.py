"""Multiresolution hash-grid field (Instant-NGP style encoding), pure PyTorch.

Position -> 12 levels of hashed trilinear feature grids -> small MLP -> intensity.
Pure PyTorch so it runs on the GB10 (arm64) without building tiny-cuda-nn.
Like the Fourier MLP, it predicts intensity from position only: no beam direction, no physics.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

PRIMES = (1, 2654435761, 805459861)


class HashEncoding(nn.Module):
    def __init__(self, levels=12, features=2, log2_table=17, base_res=16, max_res=512):
        super().__init__()
        self.levels, self.features, self.table = levels, features, 2**log2_table
        growth = math.exp((math.log(max_res) - math.log(base_res)) / (levels - 1))
        self.register_buffer("res", torch.tensor([math.floor(base_res * growth**l) for l in range(levels)], dtype=torch.float32))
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
    def __init__(self, levels=12, features=2, width=64):
        super().__init__()
        self.enc = HashEncoding(levels, features)
        self.mlp = nn.Sequential(nn.Linear(levels * features, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, x01):
        return torch.sigmoid(self.mlp(self.enc(x01))).squeeze(-1)


def fit_predict(problem, seed: int, steps: int = 3000, batch: int = 8192, lr: float = 1e-2, device: str = "cuda", **_):
    torch.manual_seed(seed)
    pts = problem.train_xyz
    lo, hi = pts.min(0) - 2.0, pts.max(0) + 2.0  # 2 mm margin; queries outside are clamped
    to01 = lambda a: np.clip((a - lo) / (hi - lo), 0.0, 1.0)
    x = torch.tensor(to01(pts), dtype=torch.float32, device=device)
    y = torch.tensor(problem.train_val, device=device)
    q = torch.tensor(to01(problem.query_xyz), dtype=torch.float32, device=device)

    model = HashField().to(device)
    opt = torch.optim.Adam([
        {"params": model.enc.parameters(), "lr": lr},
        {"params": model.mlp.parameters(), "lr": lr / 10, "weight_decay": 1e-6},
    ], betas=(0.9, 0.99), eps=1e-15)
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
        pred = torch.cat([model(c) for c in q.split(65536)]).cpu().numpy()
    return pred.reshape(problem.n_test, *problem.shape_hw), {"fit_seconds": fit_seconds, "loss_history": losses}
