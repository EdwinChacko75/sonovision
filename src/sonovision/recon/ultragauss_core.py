"""UltraGauss (Eid, Namburete, Henriques, ICLR 2026) implemented from the paper.

No official code exists (the project page lists it as "Coming Soon"), so every component below is
written from the paper's equations and training details; see recon/licenses/ultragauss.txt for
the list of choices the paper leaves open. Equation numbers refer to the ICLR paper.

Representation (Eq 10-11): anisotropic 3D Gaussians with mean ``mu``, precision
``Lambda = L L^T`` for a lower-triangular ``L`` whose diagonal is ``raw**2 + beta``, colour ``c`` and
opacity ``alpha``. Rendering (Eq 6-9) evaluates each Gaussian *where it intersects the probe plane*
and takes the opacity-weighted mean of the colours plus a uniform background term; there is no
depth ordering and no transmittance compositing. Rasterisation (Eq 13-14, Sec 4.4) evaluates a
Gaussian only inside the bounding box of its chi-square ellipsoid and rejects Gaussians whose
plane-normal extent misses the plane. Shadowing (Eq 15) multiplies the image by a Beer-Lambert
transmittance accumulated along the beam (image rows).

All geometry here is in *normalised* coordinates (the fitting frames' bounding box mapped to the
unit cube), which is the frame in which the paper's initialisation ``L_ij ~ U[4, 5]`` is stated.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from sonovision.recon.implicitvol_core import ssim

PAPER_URL = "https://www.robots.ox.ac.uk/~vgg/research/UltraGauss/"
PAPER_CITATION = (
    "M. C. Eid, A. I. L. Namburete, J. F. Henriques, 'UltraGauss: Ultrafast Gaussian Reconstruction of "
    "3D Ultrasound Volumes', ICLR 2026 (arXiv:2505.05643)"
)
SOURCE_REVISION = "paper-iclr2026-no-official-code-r2"  # r2: Lambda = L L^T + eps I (Sec 4.6) caps extent
CHI2_3_95 = 7.815  # chi-square, 3 degrees of freedom, p = 0.95 (paper Sec 4.3)
PARAM_NAMES = ("mu", "l_raw", "c_raw", "a_raw")


def chi2_threshold(p: float) -> float:
    """Chi-square quantile for 3 degrees of freedom (Eq 13); ``p=0.95`` gives the paper's 7.815."""
    if not 0 < p < 1:
        raise ValueError("p must be in (0, 1)")
    if abs(p - 0.95) < 1e-9:
        return CHI2_3_95
    from scipy.stats import chi2

    return float(chi2.ppf(p, 3))


def logit(value: float) -> float:
    if not 0 < value < 1:
        raise ValueError("logit argument must be in (0, 1)")
    return math.log(value / (1 - value))


# ----------------------------------------------------------------------------- geometry


@dataclass(frozen=True)
class PlaneFrame:
    """A probe plane in normalised coordinates: pixel (row, col) sits at ``origin + col*sc*u + row*sr*v``."""

    origin: torch.Tensor  # [3]
    rotation: torch.Tensor  # [3, 3], columns = (column axis u, row/beam axis v, plane normal n)
    spacing_rc: tuple[float, float]  # normalised units per pixel (row, col)
    shape_hw: tuple[int, int]

    @classmethod
    def from_pose(cls, pose: torch.Tensor, shape_hw: tuple[int, int], spacing_rc: tuple[float, float]) -> PlaneFrame:
        return cls(
            pose[:3, 3],
            pose[:3, :3],
            (float(spacing_rc[0]), float(spacing_rc[1])),
            (int(shape_hw[0]), int(shape_hw[1])),
        )

    def points(self, rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
        """World (normalised) coordinates ``[..., 3]`` of pixel centres."""
        u, v = self.rotation[:, 0], self.rotation[:, 1]
        return self.origin + cols[..., None] * self.spacing_rc[1] * u + rows[..., None] * self.spacing_rc[0] * v

    def all_points(self) -> torch.Tensor:
        h, w = self.shape_hw
        rows, cols = torch.meshgrid(
            torch.arange(h, device=self.origin.device, dtype=self.origin.dtype),
            torch.arange(w, device=self.origin.device, dtype=self.origin.dtype),
            indexing="ij",
        )
        return self.points(rows, cols)


# ----------------------------------------------------------------------------- Gaussians


def add_scaled_identity_to_factor(lower: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Lower-triangular ``C`` with ``C C^T = L L^T + epsilon I`` for ``L [N,3,3]`` lower-triangular.

    Three rank-one Cholesky updates by ``sqrt(epsilon) e_k`` (Gill, Golub, Murray and Saunders, 1974)
    in elementwise float arithmetic: never forms ``L L^T``, so the ``epsilon`` term is not lost when
    entries of ``L`` reach 1e4 (a float32 Cholesky of ``L L^T + epsilon I`` fails there), and autograd
    sees only elementwise operations.
    """
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")
    root = math.sqrt(epsilon)
    l = [[lower[:, i, j] for j in range(3)] for i in range(3)]
    zero = torch.zeros_like(l[0][0])
    for k in range(3):
        x = [zero, zero, zero]
        x[k] = torch.full_like(zero, root)
        for j in range(3):
            r = torch.sqrt(l[j][j] ** 2 + x[j] ** 2)
            c, s = r / l[j][j], x[j] / l[j][j]
            l[j][j] = r
            for i in range(j + 1, 3):
                old_lij = l[i][j]
                l[i][j] = (old_lij + s * x[i]) / c
                x[i] = (x[i] - s * old_lij) / c
    rows = [torch.stack([l[i][j] if j <= i else zero for j in range(3)], dim=-1) for i in range(3)]
    return torch.stack(rows, dim=-2)


class GaussianStore(nn.Module):
    """Learnable Gaussian set (Eq 10-11): ``mu [N,3]``, ``l_raw [N,6]``, ``c_raw [N]``, ``a_raw [N]``.

    ``l_raw`` holds ``(d11, d22, d33, l21, l31, l32)``; ``L`` has diagonal ``d**2 + beta`` and the three
    strictly-lower entries, so ``Lambda = L L^T + epsilon I`` (Sec 4.6) is positive definite with
    eigenvalues >= max(beta^2, epsilon). ``epsilon`` bounds every marginal standard deviation by
    ``1 / sqrt(epsilon)``; with ``epsilon = 0`` the precision is exactly Eq 11. Colour and opacity are
    sigmoid-constrained. ``grad_accum``/``grad_count`` hold the densification statistic (Sec 4.6, 3DGS style).
    """

    def __init__(
        self,
        mu: torch.Tensor,
        l_raw: torch.Tensor,
        c_raw: torch.Tensor,
        a_raw: torch.Tensor,
        beta: float,
        epsilon: float = 0.0,
    ) -> None:
        super().__init__()
        n = mu.shape[0]
        if mu.shape != (n, 3) or l_raw.shape != (n, 6) or c_raw.shape != (n,) or a_raw.shape != (n,):
            raise ValueError("Gaussian tensors must be mu [N,3], l_raw [N,6], c_raw [N], a_raw [N]")
        if not beta > 0 or epsilon < 0:
            raise ValueError("beta must be positive (Eq 11) and epsilon non-negative (Sec 4.6)")
        self.beta = float(beta)
        self.epsilon = float(epsilon)
        self._factor_cache: torch.Tensor | None = None
        self.mu = nn.Parameter(mu.clone())
        self.l_raw = nn.Parameter(l_raw.clone())
        self.c_raw = nn.Parameter(c_raw.clone())
        self.a_raw = nn.Parameter(a_raw.clone())
        self.grad_accum: torch.Tensor
        self.grad_count: torch.Tensor
        self.register_buffer("grad_accum", torch.zeros(n, dtype=mu.dtype))
        self.register_buffer("grad_count", torch.zeros(n, dtype=mu.dtype))

    @property
    def n(self) -> int:
        return int(self.mu.shape[0])

    def lower(self) -> torch.Tensor:
        """``L [N,3,3]`` of Eq 11."""
        raw = self.l_raw
        n = raw.shape[0]
        lower = raw.new_zeros(n, 3, 3)
        diag = raw[:, :3] ** 2 + self.beta
        lower[:, 0, 0], lower[:, 1, 1], lower[:, 2, 2] = diag[:, 0], diag[:, 1], diag[:, 2]
        lower[:, 1, 0], lower[:, 2, 0], lower[:, 2, 1] = raw[:, 3], raw[:, 4], raw[:, 5]
        return lower

    def factor(self) -> torch.Tensor:
        """Lower-triangular ``C [N,3,3]`` with ``C C^T = Lambda``: ``L`` itself when ``epsilon = 0``.

        With ``epsilon > 0`` it is the Cholesky factor of ``L L^T + epsilon I`` (a batched 3x3
        factorisation, differentiable), so every downstream formula keeps the paper's triangular form:
        ``d^T Lambda d = ||C^T d||^2``, ``Sigma_kk = ||C^-1 n_k||^2`` and ``y = mu + C^-T z``.
        """
        if self._factor_cache is not None:
            return self._factor_cache
        lower = self.lower()
        if self.epsilon == 0:
            return lower
        return add_scaled_identity_to_factor(lower, self.epsilon)

    @contextmanager
    def cached_factor(self) -> Iterator[torch.Tensor]:
        """Compute the factor once for a whole render (bounds, rasterisation) instead of per call."""
        factor = self.factor()
        self._factor_cache = factor
        try:
            yield factor
        finally:
            self._factor_cache = None

    def inverse_lower(self) -> torch.Tensor:
        """``C^-1`` by forward substitution (Appendix A), never a general inverse."""
        lower = self.factor()
        eye = torch.eye(3, dtype=lower.dtype, device=lower.device).expand(lower.shape[0], 3, 3)
        return torch.linalg.solve_triangular(lower, eye, upper=False)

    def precision(self) -> torch.Tensor:
        """``Lambda = L L^T + epsilon I`` (Sec 4.6)."""
        lower = self.lower()
        precision = lower @ lower.transpose(1, 2)
        if self.epsilon:
            precision = precision + self.epsilon * torch.eye(3, dtype=lower.dtype, device=lower.device)
        return precision

    def colour(self) -> torch.Tensor:
        return torch.sigmoid(self.c_raw)

    def opacity(self) -> torch.Tensor:
        return torch.sigmoid(self.a_raw)

    def marginal_sigma(self, rotation: torch.Tensor | None = None) -> torch.Tensor:
        """Per-axis standard deviations ``[N,3]`` in the frame whose axes are ``rotation``'s columns.

        ``n^T Sigma n = ||C^-1 n||^2`` because ``Sigma = C^-T C^-1`` (Appendix A), so no covariance
        matrix is ever formed.
        """
        inverse = self.inverse_lower()
        if rotation is not None:
            inverse = inverse @ rotation.to(inverse.dtype)
        return torch.sqrt((inverse**2).sum(dim=1))

    def sample_offsets(self, z: torch.Tensor) -> torch.Tensor:
        """``C^-T z`` (Eq 12): offsets distributed as the Gaussians, for ``z [N,3]`` standard normal."""
        return torch.einsum("nji,nj->ni", self.inverse_lower(), z)

    def tensors(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in PARAM_NAMES}

    @torch.no_grad()
    def resize(self, keep: torch.Tensor, appended: dict[str, torch.Tensor] | None = None) -> None:
        """Keep the Gaussians flagged by ``keep`` and append new ones; parameters become new tensors."""
        appended = appended or {}
        for name in PARAM_NAMES:
            old = getattr(self, name).data
            new = old[keep]
            if name in appended:
                new = torch.cat([new, appended[name].to(old)])
            setattr(self, name, nn.Parameter(new))
        for name in ("grad_accum", "grad_count"):
            old = getattr(self, name)
            extra = next(iter(appended.values())).shape[0] if appended else 0
            setattr(self, name, torch.cat([old[keep], old.new_zeros(extra)]))


def init_gaussians(
    n: int,
    lower_corner: torch.Tensor,
    upper_corner: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
    l_init: tuple[float, float] = (4.0, 5.0),
    beta: float = 1e-4,
    epsilon: float = 0.0,
    colour: float = 0.5,
    opacity: float = 0.731,
    dtype: torch.dtype = torch.float32,
) -> GaussianStore:
    """Paper initialisation (Sec 4.6): ``mu`` uniform in the box, ``c=0.5``, ``alpha=0.731``, ``L_ij ~ U[4,5]``."""
    if n < 1:
        raise ValueError("n must be positive")
    if not (l_init[1] > l_init[0] > 0):
        raise ValueError("l_init must be an increasing positive range")
    lower_corner = lower_corner.to(dtype)
    upper_corner = upper_corner.to(dtype)
    if torch.any(upper_corner <= lower_corner):
        raise ValueError("acquisition box must have positive extent")
    uniform = torch.rand(n, 3, generator=generator, dtype=dtype)
    mu = lower_corner + uniform * (upper_corner - lower_corner)
    l_raw = l_init[0] + torch.rand(n, 6, generator=generator, dtype=dtype) * (l_init[1] - l_init[0])
    c_raw = torch.full((n,), logit(colour), dtype=dtype)
    a_raw = torch.full((n,), logit(opacity), dtype=dtype)
    return GaussianStore(mu, l_raw, c_raw, a_raw, beta, epsilon)


# ----------------------------------------------------------------------------- rasterisation


@dataclass
class PlaneBounds:
    """Phase 1 of Sec 4.4: Gaussians that touch the plane and their 2D pixel boxes (inclusive)."""

    index: torch.Tensor  # [M] indices into the store
    boxes: torch.Tensor  # [M, 4] long: row_min, row_max, col_min, col_max (inclusive, clipped)
    mu_plane: torch.Tensor  # [M, 3] means as coefficients of the plane's (col axis, row axis, normal)

    @property
    def n_accepted(self) -> int:
        return int(self.index.shape[0])


@torch.no_grad()
def plane_bounds(store: GaussianStore, plane: PlaneFrame, chi2: float = CHI2_3_95) -> PlaneBounds:
    """Eq 13-14: per-axis half-widths ``sqrt(chi2 * Sigma_kk)`` in plane coordinates, then reject/clip.

    The paper writes Eq 14 with cofactors and the determinant of the precision matrix; that ratio
    is exactly ``Sigma_kk``, computed here as ``||L^-1 n_k||^2`` (Appendix A) without a determinant.

    Plane coordinates are the coefficients of the frame's own axes, ``c = R^-1 (x - origin)``, because
    that is where pixel (row, col) sits at ``(col * sc, row * sr, 0)``. They are taken with the dual
    basis ``R^-T``, which is ``R`` itself only for an orthonormal frame. Sweeps admitted with a relaxed
    ``rigid_atol`` carry slightly scaled or sheared axes, and using ``R^T`` as the inverse there puts
    each box up to a pixel or more away from the pixels its Gaussian is evaluated at.
    """
    dual = torch.linalg.inv(plane.rotation.to(store.mu.dtype)).transpose(0, 1)  # columns: rows of R^-1
    mu_plane = (store.mu - plane.origin.to(store.mu.dtype)) @ dual  # == R^-1 (mu - origin)
    half = math.sqrt(chi2) * store.marginal_sigma(dual)  # [N, 3]: sqrt((R^-1 Sigma R^-T)_kk) along (u, v, n)
    accept = mu_plane[:, 2].abs() <= half[:, 2]
    sr, sc = plane.spacing_rc
    h, w = plane.shape_hw
    col_min = torch.ceil((mu_plane[:, 0] - half[:, 0]) / sc)
    col_max = torch.floor((mu_plane[:, 0] + half[:, 0]) / sc)
    row_min = torch.ceil((mu_plane[:, 1] - half[:, 1]) / sr)
    row_max = torch.floor((mu_plane[:, 1] + half[:, 1]) / sr)
    row_min, row_max = row_min.clamp(0, h - 1), row_max.clamp(0, h - 1)
    col_min, col_max = col_min.clamp(0, w - 1), col_max.clamp(0, w - 1)
    accept &= (row_max >= row_min) & (col_max >= col_min)
    # Boxes that only touch the image after clipping but whose unclipped box missed it entirely.
    accept &= ((mu_plane[:, 0] + half[:, 0]) / sc >= 0) & ((mu_plane[:, 0] - half[:, 0]) / sc <= w - 1)
    accept &= ((mu_plane[:, 1] + half[:, 1]) / sr >= 0) & ((mu_plane[:, 1] - half[:, 1]) / sr <= h - 1)
    index = torch.nonzero(accept, as_tuple=False).squeeze(1)
    boxes = torch.stack([row_min, row_max, col_min, col_max], dim=1)[index].to(torch.long)
    return PlaneBounds(index, boxes, mu_plane[index])


def _pairs_chunk(
    mu: torch.Tensor,
    lower: torch.Tensor,
    alpha: torch.Tensor,
    colour: torch.Tensor,
    gaussian_of_pair: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    origin: torch.Tensor,
    rotation: torch.Tensor,
    spacing: torch.Tensor,
    n_pixels: int,
    width: int,
) -> torch.Tensor:
    """Eq 8 on a chunk of (pixel, Gaussian) pairs; returns stacked accumulators ``[2, H*W]``."""
    u, v = rotation[:, 0], rotation[:, 1]
    points = origin + cols[:, None] * spacing[1] * u + rows[:, None] * spacing[0] * v
    delta = points - mu[gaussian_of_pair]
    transformed = torch.einsum("pji,pj->pi", lower[gaussian_of_pair], delta)  # C^T delta
    mahalanobis = (transformed**2).sum(dim=1)
    weight = alpha[gaussian_of_pair] * torch.exp(-0.5 * mahalanobis)
    pixel = rows.to(torch.long) * width + cols.to(torch.long)
    zeros = weight.new_zeros(n_pixels)
    acc_alpha = zeros.index_add(0, pixel, weight)
    acc_colour = zeros.index_add(0, pixel, weight * colour[gaussian_of_pair])
    return torch.stack([acc_alpha, acc_colour])


def rasterise_pairs(
    store: GaussianStore,
    plane: PlaneFrame,
    bounds: PlaneBounds,
    *,
    pair_budget: int = 4_000_000,
    use_checkpoint: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Phase 2 of Sec 4.4 in pure PyTorch: expand each accepted Gaussian's box into (pixel, Gaussian) pairs.

    Returns ``(sum alpha_hat_i [H,W], sum alpha_hat_i c_i [H,W], n_pairs)``. Pairs are processed in
    chunks of at most ``pair_budget`` (optionally with activation checkpointing) so memory stays bounded.
    """
    h, w = plane.shape_hw
    n_pixels = h * w
    dtype = store.mu.dtype
    device = store.mu.device
    acc = torch.zeros(2, n_pixels, dtype=dtype, device=device)
    if bounds.n_accepted == 0:
        return acc[0].reshape(h, w), acc[1].reshape(h, w), 0
    lower = store.factor()
    alpha, colour = store.opacity(), store.colour()
    boxes = bounds.boxes
    heights = boxes[:, 1] - boxes[:, 0] + 1
    widths = boxes[:, 3] - boxes[:, 2] + 1
    areas = heights * widths
    total = int(areas.sum())
    starts = torch.cumsum(areas, 0) - areas
    spacing = torch.tensor(plane.spacing_rc, dtype=dtype, device=device)
    origin, rotation = plane.origin.to(dtype), plane.rotation.to(dtype)
    # Chunk by whole Gaussians so each chunk holds at most ~pair_budget pairs.
    chunk_end = torch.searchsorted(
        torch.cumsum(areas, 0), torch.arange(pair_budget, total + pair_budget, pair_budget, device=device), right=False
    )
    chunk_end = torch.unique(torch.clamp(chunk_end + 1, max=bounds.n_accepted))
    begin = 0
    for end in chunk_end.tolist():
        if end <= begin:
            continue
        local_areas = areas[begin:end]
        local_boxes = boxes[begin:end]
        count = int(local_areas.sum())
        local_index = torch.repeat_interleave(torch.arange(end - begin, device=device), local_areas)
        offsets = torch.arange(count, device=device) - torch.repeat_interleave(
            starts[begin:end] - starts[begin], local_areas
        )
        rows = (local_boxes[local_index, 0] + offsets // widths[begin:end][local_index]).to(dtype)
        cols = (local_boxes[local_index, 2] + offsets % widths[begin:end][local_index]).to(dtype)
        gaussian_of_pair = bounds.index[begin:end][local_index]
        args = (store.mu, lower, alpha, colour, gaussian_of_pair, rows, cols, origin, rotation, spacing, n_pixels, w)
        if use_checkpoint and torch.is_grad_enabled():
            acc = acc + checkpoint(_pairs_chunk, *args, use_reentrant=False)
        else:
            acc = acc + _pairs_chunk(*args)
        begin = end
    return acc[0].reshape(h, w), acc[1].reshape(h, w), total


def rasterise_dense(
    store: GaussianStore, plane: PlaneFrame, bounds: PlaneBounds | None = None
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Reference evaluation of Eq 8 for every pixel against every Gaussian (tests and tiny N only).

    With ``bounds`` the evaluation is restricted to accepted Gaussians inside their boxes, which must
    equal :func:`rasterise_pairs` exactly; without it, every Gaussian contributes everywhere.
    """
    h, w = plane.shape_hw
    points = plane.all_points().reshape(-1, 3)  # [P, 3]
    lower = store.factor()
    delta = points[:, None, :] - store.mu[None, :, :]  # [P, N, 3]
    transformed = torch.einsum("nji,pnj->pni", lower, delta)
    weight = store.opacity()[None, :] * torch.exp(-0.5 * (transformed**2).sum(dim=-1))  # [P, N]
    if bounds is not None:
        mask = torch.zeros_like(weight, dtype=torch.bool)
        rows = torch.arange(h, device=points.device).repeat_interleave(w)
        cols = torch.arange(w, device=points.device).repeat(h)
        for k in range(bounds.n_accepted):
            r0, r1, c0, c1 = bounds.boxes[k].tolist()
            inside = (rows >= r0) & (rows <= r1) & (cols >= c0) & (cols <= c1)
            mask[:, bounds.index[k]] = inside
        weight = weight * mask
        n_pairs = int(mask.sum())
    else:
        n_pairs = int(weight.numel())
    acc_alpha = weight.sum(dim=1)
    acc_colour = (weight * store.colour()[None, :]).sum(dim=1)
    return acc_alpha.reshape(h, w), acc_colour.reshape(h, w), n_pairs


Rasteriser = Callable[..., tuple[torch.Tensor, torch.Tensor, int]]
RASTERISERS: dict[str, Rasteriser] = {"pairs": rasterise_pairs, "dense": rasterise_dense}


def compose_image(
    acc_alpha: torch.Tensor, acc_colour: torch.Tensor, alpha_bg: torch.Tensor, c_bg: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eq 6-7: ``alpha_hat = sum + alpha_BG``; ``c = (sum alpha_hat_i c_i + alpha_BG c_BG) / alpha_hat``."""
    alpha_hat = acc_alpha + alpha_bg
    return (acc_colour + alpha_bg * c_bg) / alpha_hat, alpha_hat


def shadow_transmittance(alpha_hat: torch.Tensor, delta: float | None = None) -> torch.Tensor:
    """Eq 15: ``T = exp(-sum_{j<=x} alpha_hat_j delta)`` down each column (beam direction = rows); ``delta = 1/H``."""
    if alpha_hat.ndim != 2:
        raise ValueError("alpha_hat must be [H, W]")
    step = 1.0 / alpha_hat.shape[0] if delta is None else float(delta)
    return torch.exp(-torch.cumsum(alpha_hat * step, dim=0))


@dataclass
class RenderOutput:
    image: torch.Tensor  # [H, W]
    alpha_hat: torch.Tensor  # [H, W]
    transmittance: torch.Tensor | None
    bounds: PlaneBounds
    n_pairs: int


def render_plane_image(
    store: GaussianStore,
    plane: PlaneFrame,
    alpha_bg: torch.Tensor,
    c_bg: torch.Tensor,
    *,
    chi2: float = CHI2_3_95,
    shadow: bool = True,
    shadow_delta: float | None = None,
    rasteriser: str = "pairs",
    pair_budget: int = 4_000_000,
    use_checkpoint: bool = True,
) -> RenderOutput:
    """Full forward model: bounds (Eq 13-14) -> accumulation (Eq 8) -> composition (Eq 6-7) -> shadow (Eq 15)."""
    if rasteriser not in RASTERISERS:
        raise ValueError(f"rasteriser must be one of {sorted(RASTERISERS)}")
    with store.cached_factor():
        bounds = plane_bounds(store, plane, chi2)
        if rasteriser == "pairs":
            acc_alpha, acc_colour, n_pairs = rasterise_pairs(
                store, plane, bounds, pair_budget=pair_budget, use_checkpoint=use_checkpoint
            )
        else:
            acc_alpha, acc_colour, n_pairs = rasterise_dense(store, plane, bounds)
    image, alpha_hat = compose_image(acc_alpha, acc_colour, alpha_bg, c_bg)
    transmittance = None
    if shadow:
        transmittance = shadow_transmittance(alpha_hat, shadow_delta)
        image = image * transmittance
    return RenderOutput(image, alpha_hat, transmittance, bounds, n_pairs)


# ----------------------------------------------------------------------------- loss


def l1_dssim(
    prediction: torch.Tensor, target: torch.Tensor, lambda_dssim: float = 0.2, window: int = 11
) -> torch.Tensor:
    """3DGS training loss ``(1 - lambda) L1 + lambda (1 - SSIM)``; the paper does not state its loss."""
    l1 = (prediction - target).abs().mean()
    if lambda_dssim <= 0:
        return l1
    return (1 - lambda_dssim) * l1 + lambda_dssim * (1 - ssim(prediction, target, window))


# ----------------------------------------------------------------------------- densification


@dataclass
class DensifyConfig:
    """Adaptive density control. The paper says it follows 3DGS/gsplat; the numbers are 3DGS defaults except
    the gradient threshold (recalibrated per frame size) and the periodic opacity reset, which is off: under the
    normalised mixture (Eq 7) a reset of every opacity to 0.01 collapses the rendering and the fit never fully
    recovers (measured on TRUSTED 206L; see docs/research_methods.md)."""

    enabled: bool = True
    start: int = 500
    stop: int = 15_000
    interval: int = 100
    grad_threshold: float = 2e-4
    grad_statistic: str = "inplane"  # inplane | 3d
    percent_dense: float = 0.01  # split when max sigma > percent_dense * extent, else clone
    split_factor: float = 1.6  # children have Sigma / split_factor^2, i.e. L * split_factor
    min_opacity: float = 0.005
    max_sigma_fraction: float = 0.1  # prune Gaussians with max sigma > fraction * extent
    opacity_reset_interval: int = 0  # 0 = never (3DGS: 3000)
    opacity_reset_value: float = 0.01
    max_gaussians: int = 0  # 0 = 4x the initial count (set by the trainer)
    margin: float = 0.1  # prune centres further than margin * extent outside the fitting box

    def __post_init__(self) -> None:
        if self.grad_statistic not in {"inplane", "3d"}:
            raise ValueError("grad_statistic must be 'inplane' or '3d'")
        if self.interval < 1 or self.start < 0 or self.stop < self.start or self.split_factor <= 1:
            raise ValueError("invalid densification schedule")
        if not (0 < self.opacity_reset_value < 1 and 0 <= self.min_opacity < 1):
            raise ValueError("opacity values must be in (0, 1)")


@torch.no_grad()
def accumulate_position_gradient(store: GaussianStore, bounds: PlaneBounds, plane: PlaneFrame, statistic: str) -> None:
    """3DGS accumulates the screen-space mean gradient of visible Gaussians; here the plane analogue.

    ``inplane`` projects ``dLoss/dmu`` onto the probe plane (its two in-plane components), ``3d``
    uses the full gradient norm. Only Gaussians accepted by phase 1 are updated.
    """
    if store.mu.grad is None or bounds.n_accepted == 0:
        return
    grad = store.mu.grad[bounds.index]
    if statistic == "inplane":
        grad = (grad @ plane.rotation.to(grad.dtype))[:, :2]
    norm = grad.norm(dim=1)
    store.grad_accum[bounds.index] += norm
    store.grad_count[bounds.index] += 1


@torch.no_grad()
def adam_surgery(
    optimizer: torch.optim.Optimizer, store: GaussianStore, keep: torch.Tensor, appended: dict[str, torch.Tensor] | None
) -> None:
    """Resize the store and carry Adam moments over (3DGS ``_prune_optimizer`` / ``cat_tensors_to_optimizer``)."""
    appended = appended or {}
    old = {name: getattr(store, name) for name in PARAM_NAMES}
    store.resize(keep, appended)
    for group in optimizer.param_groups:
        name = group.get("name")
        if name not in PARAM_NAMES:
            continue
        old_param = old[name]
        new_param = getattr(store, name)
        state = optimizer.state.pop(old_param, None)
        if state is not None:
            extra = new_param.shape[0] - int(keep.sum())
            for key in ("exp_avg", "exp_avg_sq"):
                moment = state[key][keep]
                if extra:
                    moment = torch.cat([moment, moment.new_zeros((extra, *moment.shape[1:]))])
                state[key] = moment
            optimizer.state[new_param] = state
        group["params"] = [new_param]


@torch.no_grad()
def replace_parameter(optimizer: torch.optim.Optimizer, store: GaussianStore, name: str, value: torch.Tensor) -> None:
    """Overwrite one parameter and zero its Adam moments (3DGS ``replace_tensor_to_optimizer``)."""
    old_param = getattr(store, name)
    new_param = nn.Parameter(value.to(old_param))
    for group in optimizer.param_groups:
        if group.get("name") != name:
            continue
        state = optimizer.state.pop(old_param, None)
        if state is not None:
            state["exp_avg"] = torch.zeros_like(new_param)
            state["exp_avg_sq"] = torch.zeros_like(new_param)
            optimizer.state[new_param] = state
        group["params"] = [new_param]
    setattr(store, name, new_param)


@torch.no_grad()
def split_raw(l_raw: torch.Tensor, beta: float, factor: float) -> torch.Tensor:
    """Raw parameters of ``L' = factor * L`` (children of a split are ``factor`` times tighter; with
    ``epsilon > 0`` the capped directions tighten slightly less)."""
    diag = torch.sqrt(torch.clamp(factor * (l_raw[:, :3] ** 2 + beta) - beta, min=0.0))
    return torch.cat([diag, factor * l_raw[:, 3:]], dim=1)


@torch.no_grad()
def densify_and_prune(
    store: GaussianStore,
    optimizer: torch.optim.Optimizer,
    config: DensifyConfig,
    extent: float,
    box_lower: torch.Tensor,
    box_upper: torch.Tensor,
    generator: torch.Generator | None = None,
) -> dict[str, float]:
    """One adaptive density-control event (3DGS ``densify_and_prune``; new positions follow Eq 12).

    Stage 1 clones small high-gradient Gaussians, splits large ones into two tighter children and
    removes the split parents. Stage 2 prunes, on the resulting set (children included, as in 3DGS),
    Gaussians that are nearly transparent, too large for the scene, or outside the fitting box.
    """
    n_before = store.n
    mean_grad = torch.where(
        store.grad_count > 0, store.grad_accum / store.grad_count.clamp(min=1), torch.zeros_like(store.grad_accum)
    )
    sigma_max = store.marginal_sigma().max(dim=1).values
    high_grad = mean_grad >= config.grad_threshold
    seen = mean_grad[store.grad_count > 0].float()
    probabilities = torch.tensor([0.5, 0.9, 0.99], device=seen.device)
    quantiles = torch.quantile(seen, probabilities).tolist() if seen.numel() > 0 else [0.0, 0.0, 0.0]
    gradient_stats = {
        "grad_p50": float(quantiles[0]),
        "grad_p90": float(quantiles[1]),
        "grad_p99": float(quantiles[2]),
        "fraction_above_threshold": float(high_grad.float().mean()),
    }
    capacity = max(config.max_gaussians - n_before, 0)
    split = high_grad & (sigma_max > config.percent_dense * extent)
    clone = high_grad & ~split
    appended: dict[str, list[torch.Tensor]] = {name: [] for name in PARAM_NAMES}
    n_clone = n_split = 0
    split_index = torch.zeros(0, dtype=torch.long, device=store.mu.device)
    if capacity > 0:
        clone_index = torch.nonzero(clone, as_tuple=False).squeeze(1)[:capacity]
        n_clone = int(clone_index.shape[0])
        for name in PARAM_NAMES:
            appended[name].append(getattr(store, name).data[clone_index])
        capacity -= n_clone
        split_index = torch.nonzero(split, as_tuple=False).squeeze(1)[: capacity // 2]
        n_split = int(split_index.shape[0])
        if n_split:
            z = torch.randn(2 * n_split, 3, generator=generator, dtype=store.mu.dtype).to(store.mu.device)
            parent = split_index.repeat(2)
            offsets = torch.einsum("nji,nj->ni", store.inverse_lower()[parent], z)  # C^-T z, Eq 12
            appended["mu"].append(store.mu.data[parent] + offsets)
            appended["l_raw"].append(split_raw(store.l_raw.data[parent], store.beta, config.split_factor))
            appended["c_raw"].append(store.c_raw.data[parent])
            appended["a_raw"].append(store.a_raw.data[parent])
    keep = torch.ones(n_before, dtype=torch.bool, device=store.mu.device)
    keep[split_index] = False
    merged = {name: torch.cat(parts) for name, parts in appended.items() if parts}
    adam_surgery(optimizer, store, keep, merged or None)
    # Stage 2: prune on the new set.
    sigma_max = store.marginal_sigma().max(dim=1).values
    margin = config.margin * extent
    transparent = store.opacity() < config.min_opacity
    oversized = sigma_max > config.max_sigma_fraction * extent
    outside = ~(
        (store.mu.data >= box_lower.to(store.mu) - margin) & (store.mu.data <= box_upper.to(store.mu) + margin)
    ).all(dim=1)
    survive = ~(transparent | oversized | outside)
    n_pruned = int((~survive).sum())
    if n_pruned:
        adam_surgery(optimizer, store, survive, None)
    store.grad_accum.zero_()
    store.grad_count.zero_()
    return {
        "n_before": n_before,
        "n_after": store.n,
        "n_cloned": n_clone,
        "n_split": n_split,
        "n_pruned": n_pruned,
        "n_pruned_transparent": int(transparent.sum()),
        "n_pruned_oversized": int(oversized.sum()),
        "n_pruned_outside": int(outside.sum()),
        **gradient_stats,
    }


@torch.no_grad()
def reset_opacity(store: GaussianStore, optimizer: torch.optim.Optimizer, value: float) -> None:
    """3DGS opacity reset: clamp every opacity to at most ``value`` and zero its Adam state."""
    capped = torch.minimum(store.opacity(), torch.full_like(store.a_raw, value))
    replace_parameter(optimizer, store, "a_raw", torch.logit(capped))


def mu_learning_rate(step: int, initial: float, final: float, decay_steps: int) -> float:
    """3DGS exponential position schedule: log-linear from ``initial`` to ``final`` over ``decay_steps``."""
    if decay_steps <= 0:
        return initial
    t = min(max(step / decay_steps, 0.0), 1.0)
    return float(math.exp(math.log(initial) * (1 - t) + math.log(final) * t))
