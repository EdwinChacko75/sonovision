"""Adapted components from MIT-licensed UltraNeRF-Studio, revision ec78eac.

Derived from model.NeRF, nerf_utils.Embedder and rendering.render_method_3.
Copyright (c) 2024 Vahit Buğra YEŞİLKAYNAK; (c) 2023 mwysocki; (c) 2020 bmild.
Full notices: recon/licenses/ultranerf_studio.txt. This is NOT original Ultra-NeRF parity.
The upstream normalized, width-dependent attenuation interval is deliberately retained.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.distributions.relaxed_bernoulli import RelaxedBernoulli
from torch.nn import functional as F

SOURCE_URL = "https://github.com/mfazampour/UltraNeRF-Studio"
SOURCE_REVISION = "ec78eac60a2c84e6d86ed05b5aa05b732ab09c3a"
SOURCE_HASHES = {
    "src/ultranerf/model.py": "e1499d408c6d6fa809b1675ea25780372b518e05442a26f7e8dd0addff4db3d5",
    "src/ultranerf/rendering.py": "07bd048107c0ea0ccbf429b1cfef35a83a16ce9e58aa04bdd58447d8fbe0191f",
    "src/ultranerf/nerf_utils.py": "7327b1af123155ef4e2ec295368937d6ba19f7e5327546ffd3da9763bf0d4f36",
}


class StudioField(nn.Module):
    """Upstream positional encoding + skip MLP with five outputs (last two unused)."""

    def __init__(self, depth: int = 4, width: int = 32, multires: int = 4) -> None:
        super().__init__()
        if depth < 2 or depth == 5 or width < 1 or multires < 0:
            raise ValueError("depth>=2 except upstream-invalid depth=5, width>=1 and multires>=0 required")
        self.frequencies: torch.Tensor
        self.register_buffer("frequencies", 2.0 ** torch.arange(multires, dtype=torch.float32))
        input_ch = 3 + 6 * multires
        layers = [nn.Linear(input_ch, width)] + [
            nn.Linear(width if i != 4 else width + input_ch, width) for i in range(depth - 1)
        ]
        self.pts_linears = nn.ModuleList(layers)
        for layer in layers:
            nn.init.uniform_(layer.weight, -0.05, 0.05)
            nn.init.uniform_(layer.bias, -0.05, 0.05)
        self.output_linear = nn.Linear(width, 5)
        nn.init.uniform_(self.output_linear.weight, -0.05, 0.05)
        nn.init.uniform_(self.output_linear.bias, -0.05, 0.05)

    def encode(self, points_m: torch.Tensor) -> torch.Tensor:
        terms = [points_m]
        for frequency in self.frequencies:
            terms.extend([torch.sin(points_m * frequency), torch.cos(points_m * frequency)])
        return torch.cat(terms, dim=-1)

    def forward(self, points_m: torch.Tensor) -> torch.Tensor:
        encoded = self.encode(points_m)
        h = encoded
        for index, layer in enumerate(self.pts_linears):
            h = F.relu(layer(h))
            if index == 4:
                h = torch.cat([encoded, h], -1)
        return self.output_linear(h)


def frame_points_m(pose: torch.Tensor, shape_hw: tuple[int, int], spacing_rc: tuple[float, float]) -> torch.Tensor:
    """Canonical pixel-zero mm pose → [W,H,3] world metres, once at the field boundary."""
    h, w = shape_hw
    rows = torch.arange(h, device=pose.device, dtype=pose.dtype) * spacing_rc[0]
    cols = torch.arange(w, device=pose.device, dtype=pose.dtype) * spacing_rc[1]
    x, y = torch.meshgrid(cols, rows, indexing="ij")
    local = torch.stack([x, y, torch.zeros_like(x)], -1)
    return (local @ pose[:3, :3].T + pose[:3, 3]) * 0.001


def _exclusive_sum(value: torch.Tensor) -> torch.Tensor:
    result = torch.roll(torch.cumsum(value, dim=-1), 1, -1)
    result[..., 0] = 0
    return result


def studio_render_maps(raw: torch.Tensor) -> dict[str, torch.Tensor]:
    """Upstream render_method_3: raw [W,H,5] → maps [1,1,H,W].

    Width must be >=2 (upstream squeezes singleton ray dimensions). Attenuation uses
    normalized 1/(W-1), NOT physical depth intervals. Reflectance is sigmoid; scatter
    density is a stochastic RelaxedBernoulli sample with FIXED probability 0.75.
    Amplification is unnormalized; intensity can exceed 1. No clipping is applied here.
    """
    if raw.ndim != 3 or min(raw.shape[:2]) < 2 or raw.shape[-1] != 5:
        raise ValueError("raw must be [W>=2,H>=2,5]")
    values = raw[None, None].permute(0, 1, 3, 2, 4)
    h, w = values.shape[2:4]
    # Preserve upstream float32 linspace/subtraction, including roundoff.
    z = torch.linspace(0, 1, w, device=raw.device).expand(1, h, -1)
    distances = torch.abs(z[..., :-1] - z[..., 1:]).squeeze(0)
    distances = torch.cat([distances, distances[:, -1:]], -1)
    attenuation_coeff = torch.abs(values[..., 0])
    attenuation = torch.exp(-attenuation_coeff * distances)
    attenuation_total = torch.exp(_exclusive_sum(torch.log(attenuation.permute(0, 1, 3, 2) + 1e-12)))
    attenuation_total = attenuation_total.permute(0, 1, 3, 2)
    reflection_coeff = torch.sigmoid(values[..., 1])
    transmission = (1 - reflection_coeff).permute(0, 1, 3, 2)
    reflection_total = torch.exp(_exclusive_sum(torch.log(transmission + 1e-12))).permute(0, 1, 3, 2)
    density_coeff = torch.ones_like(reflection_coeff) * 0.75
    density = RelaxedBernoulli(temperature=torch.tensor(0.1, device=raw.device), probs=density_coeff).sample()
    amplitude = torch.sigmoid(values[..., 2])
    scatter = density * amplitude
    coordinates = torch.arange(-3, 4, dtype=torch.float32, device=raw.device)
    wide = torch.distributions.Normal(0.0, 3.0).log_prob(coordinates).exp()
    narrow = torch.distributions.Normal(0.0, 1.0).log_prob(coordinates).exp()
    kernel = torch.einsum("i,j->ij", wide, narrow)
    kernel = kernel / kernel.sum()
    psf = F.conv2d(scatter, kernel[None, None], padding="same")
    confidence = attenuation_total * reflection_total
    backscatter, reflection = confidence * psf, confidence * reflection_coeff
    amplification = torch.tensor(math.pi, dtype=torch.float32, device=raw.device)
    amplified = torch.log(1 + amplification * reflection) * torch.log(1 + amplification)
    return {
        "intensity_map": backscatter + amplified,
        "attenuation_coeff": attenuation_coeff,
        "reflection_coeff": reflection_coeff,
        "attenuation_total": attenuation_total,
        "reflection_total": reflection_total,
        "scatterers_density": density,
        "scatterers_density_coeff": density_coeff,
        "scatter_amplitude": amplitude,
        "b": backscatter,
        "r": reflection,
        "r_amplified": amplified,
        "confidence_maps": confidence,
    }
