"""Adapted components from ImplicitVol (pakheiyeung/ImplicitVol, revision 996f6ea).

Derived from model.py (encode_position, Sine, SirenLayer, OfficialNerf_siren, LearnPose,
eulerAnglesToRotationMatrix_torch) and ssim.py (Gaussian-window SSIM) with the authors'
permission; see recon/licenses/implicitvol.txt for provenance and terms. The upstream code is
kept as written where it defines the method (encoding, network, loss); SonoVision adds the
physical-coordinate normalisation and a *delta* pose parametrisation on top of known poses.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

SOURCE_URL = "https://github.com/pakheiyeung/ImplicitVol"
SOURCE_REVISION = "996f6ea5a4c818b150333890c2db9feb6346e2f6"
SOURCE_HASHES = {
    "model.py": "43e77e38ba6a4f3c25924851a2efb1deb7ea583ad145fccb765c396b34d6cedc",
    "ssim.py": "d8a804edfd3a1af4436359ce69144f2d264ad014828ea5685eebd7a7173de5ea",
    "train.py": "76c57af8d020c5c8d644e2cd7e820328a3919566e0e6b4c726f101b6f257648d",
    "dataset.py": "16c1d6d21d885989a4f9395276565cb67f0feed5e265f9b35138b0f28d9ae2eb",
}


def encode_position(points: torch.Tensor, levels: int, include_input: bool = True) -> torch.Tensor:
    """Upstream ``encode_position``: ``[..., C] -> [..., C * (2L + 1)]`` with frequencies ``2**i``."""
    terms = [points] if include_input else []
    for level in range(levels):
        scaled = (2.0**level) * points
        terms.append(torch.sin(scaled))
        terms.append(torch.cos(scaled))
    return torch.cat(terms, dim=-1)


def encoded_dims(levels: int, include_input: bool = True) -> int:
    return 3 * (2 * levels + (1 if include_input else 0))


class Sine(nn.Module):
    def __init__(self, w0: float = 30.0) -> None:
        super().__init__()
        self.w0 = w0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.w0 * x)


class SirenLayer(nn.Module):
    """Upstream SIREN layer: uniform init ``1/dim`` (first) or ``sqrt(6/dim)/w0``."""

    def __init__(self, input_dim: int, hidden_dim: int, use_bias: bool = True, w0: float = 1.0, is_first: bool = False):
        super().__init__()
        self.layer = nn.Linear(input_dim, hidden_dim, bias=use_bias)
        self.activation = Sine(w0)
        self.is_first, self.input_dim, self.w0, self.c = is_first, input_dim, w0, 6
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            dim = self.input_dim
            w_std = (1 / dim) if self.is_first else (math.sqrt(self.c / dim) / self.w0)
            self.layer.weight.uniform_(-w_std, w_std)
            if self.layer.bias is not None:
                self.layer.bias.uniform_(-w_std, w_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.layer(x))


class ImplicitVolField(nn.Module):
    """Upstream ``OfficialNerf_siren``: two 4-layer SIREN blocks with an encoding skip, one intensity output.

    ``levels`` positional-encoding bands (upstream 10, giving 63 input channels) and hidden
    width ``D`` (upstream 128). The output is linear with the upstream bias 0.02; nothing
    clamps it, so intensities can leave ``[0, 1]`` and are clipped only when exported.
    """

    def __init__(self, levels: int = 10, width: int = 128) -> None:
        super().__init__()
        if levels < 0 or width < 2:
            raise ValueError("levels>=0 and width>=2 required")
        self.levels = levels
        pos_in_dims = encoded_dims(levels)
        self.pos_in_dims = pos_in_dims
        self.layers0 = nn.Sequential(
            SirenLayer(pos_in_dims, width, w0=30.0, is_first=True),
            SirenLayer(width, width),
            SirenLayer(width, width),
            SirenLayer(width, width),
        )
        self.layers1 = nn.Sequential(
            SirenLayer(width + pos_in_dims, width),
            SirenLayer(width, width),
            SirenLayer(width, width),
            SirenLayer(width, width),
        )
        self.fc_feature = nn.Linear(width, width)
        self.img_layers = SirenLayer(width, width // 2)
        self.fc_img = nn.Linear(width // 2, 1)
        self.fc_img.bias.data = torch.tensor([0.02]).float()

    def forward(self, points_normalised: torch.Tensor) -> torch.Tensor:
        """``[..., 3]`` coordinates in roughly ``[-1, 1]`` -> ``[...]`` intensity."""
        pos_enc = encode_position(points_normalised, self.levels, include_input=True)
        x = self.layers0(pos_enc)
        x = torch.cat([x, pos_enc], dim=-1)
        x = self.layers1(x)
        x = self.img_layers(self.fc_feature(x))
        return self.fc_img(x).squeeze(-1)


def euler_to_rotation(theta: torch.Tensor) -> torch.Tensor:
    """Upstream ``eulerAnglesToRotationMatrix_torch`` for ``[..., 3]`` angles: ``R = Rz @ Ry @ Rx``."""
    cx, cy, cz = torch.cos(theta[..., 0]), torch.cos(theta[..., 1]), torch.cos(theta[..., 2])
    sx, sy, sz = torch.sin(theta[..., 0]), torch.sin(theta[..., 1]), torch.sin(theta[..., 2])
    one, zero = torch.ones_like(cx), torch.zeros_like(cx)
    rx = torch.stack([one, zero, zero, zero, cx, -sx, zero, sx, cx], -1).reshape(*theta.shape[:-1], 3, 3)
    ry = torch.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy], -1).reshape(*theta.shape[:-1], 3, 3)
    rz = torch.stack([cz, -sz, zero, sz, cz, zero, zero, zero, one], -1).reshape(*theta.shape[:-1], 3, 3)
    return rz @ ry @ rx


class PoseRefinement(nn.Module):
    """Per-frame trainable rigid correction, adapted from upstream ``LearnPose``.

    Upstream learns absolute Euler angles and translations initialised from predicted poses.
    SonoVision starts from known poses, so each frame learns a *delta* ``(Euler xyz rad, t mm)``
    applied in the frame's own coordinates (in-plane x/y and plane-normal z, like upstream's
    ``grid_translation``), initialised at zero. ``refined = known @ [R(delta) t; 0 1]``.
    """

    def __init__(self, n_frames: int, learn_rotation: bool = True, learn_translation: bool = True) -> None:
        super().__init__()
        if n_frames < 1:
            raise ValueError("n_frames must be positive")
        self.rotation = nn.Parameter(torch.zeros(n_frames, 3), requires_grad=learn_rotation)
        self.translation = nn.Parameter(torch.zeros(n_frames, 3), requires_grad=learn_translation)

    def delta(self, index: torch.Tensor) -> torch.Tensor:
        rotation = euler_to_rotation(self.rotation[index])
        delta = torch.eye(4, dtype=rotation.dtype, device=rotation.device).repeat(*rotation.shape[:-2], 1, 1)
        delta[..., :3, :3] = rotation
        delta[..., :3, 3] = self.translation[index]
        return delta

    def forward(self, index: torch.Tensor, known_pose: torch.Tensor) -> torch.Tensor:
        return known_pose @ self.delta(index)


def frame_points_mm(pose: torch.Tensor, shape_hw: tuple[int, int], spacing_rc: tuple[float, float]) -> torch.Tensor:
    """Canonical pixel-zero mm pose -> ``[H, W, 3]`` world mm (same as ``frame_pixel_centers_world``)."""
    h, w = shape_hw
    rows = torch.arange(h, device=pose.device, dtype=pose.dtype) * spacing_rc[0]
    cols = torch.arange(w, device=pose.device, dtype=pose.dtype) * spacing_rc[1]
    y, x = torch.meshgrid(rows, cols, indexing="ij")
    local = torch.stack([x, y, torch.zeros_like(x)], -1)
    return local @ pose[:3, :3].T + pose[:3, 3]


def normalise_points(points_mm: torch.Tensor, centre_mm: torch.Tensor, scale_mm: float) -> torch.Tensor:
    """Upstream divides voxel coordinates by half the volume size; here ``(p - centre) / scale``."""
    return (points_mm - centre_mm) / scale_mm


def _gaussian_window(window_size: int, sigma: float = 1.5) -> torch.Tensor:
    gauss = torch.tensor([math.exp(-((x - window_size // 2) ** 2) / float(2 * sigma**2)) for x in range(window_size)])
    gauss = gauss / gauss.sum()
    return (gauss[:, None] @ gauss[None, :])[None, None]


def ssim(image_a: torch.Tensor, image_b: torch.Tensor, window_size: int = 5) -> torch.Tensor:
    """Upstream ``ssim.py`` (Gaussian window sigma 1.5, mean over the padded map) for ``[H, W]`` images."""
    if image_a.shape != image_b.shape or image_a.ndim != 2:
        raise ValueError("ssim expects two [H, W] images of equal shape")
    window = _gaussian_window(window_size).to(device=image_a.device, dtype=image_a.dtype)
    a, b = image_a[None, None], image_b[None, None]
    pad = window_size // 2
    mu_a, mu_b = F.conv2d(a, window, padding=pad), F.conv2d(b, window, padding=pad)
    sigma_a = F.conv2d(a * a, window, padding=pad) - mu_a**2
    sigma_b = F.conv2d(b * b, window, padding=pad) - mu_b**2
    sigma_ab = F.conv2d(a * b, window, padding=pad) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    ssim_map = ((2 * mu_a * mu_b + c1) * (2 * sigma_ab + c2)) / ((mu_a**2 + mu_b**2 + c1) * (sigma_a + sigma_b + c2))
    return ssim_map.mean()
