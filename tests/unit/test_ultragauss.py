"""UltraGauss from the paper: parametrisation, plane bounds, sparse vs dense rendering, shadow, density control."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from lightning import __version__ as lightning_version

from sonovision.recon.ultragauss_core import (
    CHI2_3_95,
    DensifyConfig,
    GaussianStore,
    PlaneFrame,
    accumulate_position_gradient,
    adam_surgery,
    chi2_threshold,
    compose_image,
    densify_and_prune,
    init_gaussians,
    l1_dssim,
    mu_learning_rate,
    plane_bounds,
    rasterise_dense,
    rasterise_pairs,
    render_plane_image,
    reset_opacity,
    shadow_transmittance,
    split_raw,
)


def _store(n: int = 40, seed: int = 0, dtype=torch.float64, l_init=(1.0, 2.0), epsilon: float = 0.0) -> GaussianStore:
    generator = torch.Generator().manual_seed(seed)
    store = init_gaussians(
        n,
        torch.tensor([-1.0, -1.0, -1.0]),
        torch.tensor([1.0, 1.0, 1.0]),
        generator=generator,
        l_init=l_init,
        epsilon=epsilon,
        dtype=dtype,
    )
    with torch.no_grad():
        store.c_raw.copy_(torch.randn(n, generator=generator, dtype=dtype))
        store.a_raw.copy_(torch.randn(n, generator=generator, dtype=dtype))
    return store


def _plane(dtype=torch.float64, angle: float = 0.4) -> PlaneFrame:
    c, s = math.cos(angle), math.sin(angle)
    pose = torch.tensor([[c, 0, s, -0.6], [0, 1, 0, -0.5], [-s, 0, c, 0.1], [0, 0, 0, 1]], dtype=dtype)
    return PlaneFrame.from_pose(pose, (12, 16), (0.1, 0.08))


def test_lower_triangular_precision_is_positive_definite_and_inverse_is_exact():
    store = _store()
    lower = store.lower()
    assert torch.all(lower[:, 0, 1] == 0) and torch.all(lower[:, 0, 2] == 0) and torch.all(lower[:, 1, 2] == 0)
    assert torch.all(torch.diagonal(lower, dim1=1, dim2=2) >= store.beta)
    precision = store.precision()
    assert torch.all(torch.linalg.eigvalsh(precision) >= store.beta**2 - 1e-12)
    torch.testing.assert_close(store.inverse_lower(), torch.linalg.inv(lower))
    sigma = store.marginal_sigma()
    covariance = torch.linalg.inv(precision)
    torch.testing.assert_close(sigma**2, torch.diagonal(covariance, dim1=1, dim2=2))
    rotation = _plane().rotation
    rotated = rotation.T @ covariance @ rotation
    torch.testing.assert_close(store.marginal_sigma(rotation) ** 2, torch.diagonal(rotated, dim1=1, dim2=2))


def test_epsilon_caps_the_extent_and_keeps_the_triangular_identities():
    store = _store(30, epsilon=3.0)
    with torch.no_grad():  # degenerate L: zero diagonals and huge shears would otherwise give near-infinite sigma
        store.l_raw[:10, :3] = 0.0
        store.l_raw[10:20, 3:] = 50.0
    lower = store.lower()
    precision = store.precision()
    torch.testing.assert_close(precision, lower @ lower.transpose(1, 2) + 3.0 * torch.eye(3, dtype=lower.dtype))
    assert torch.all(torch.linalg.eigvalsh(precision) >= 3.0 - 1e-9)
    factor = store.factor()
    assert torch.all(torch.triu(factor, diagonal=1) == 0)
    torch.testing.assert_close(factor @ factor.transpose(1, 2), precision)
    torch.testing.assert_close(store.inverse_lower(), torch.linalg.inv(factor))
    covariance = torch.linalg.inv(precision)
    torch.testing.assert_close(store.marginal_sigma() ** 2, torch.diagonal(covariance, dim1=1, dim2=2))
    assert torch.all(store.marginal_sigma() <= 1 / math.sqrt(3.0) + 1e-9)
    z = torch.randn(30, 3, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    torch.testing.assert_close(store.sample_offsets(z), torch.einsum("nji,nj->ni", torch.linalg.inv(factor), z))
    # Rendering uses the same factor: sparse pairs equal the box-masked dense reference and gradients flow.
    plane = _plane()
    bounds = plane_bounds(store, plane, 1e9)
    sparse = rasterise_pairs(store, plane, bounds, use_checkpoint=False)
    dense = rasterise_dense(store, plane, bounds)
    torch.testing.assert_close(sparse[0], dense[0])
    torch.testing.assert_close(sparse[1], dense[1])
    sparse[1].sum().backward()
    assert store.l_raw.grad is not None and torch.isfinite(store.l_raw.grad).all()
    epsilon_free = _store(30)
    torch.testing.assert_close(epsilon_free.factor(), epsilon_free.lower())


def test_rank_one_updates_match_a_float64_cholesky():
    from sonovision.recon.ultragauss_core import add_scaled_identity_to_factor

    for dtype, tol in ((torch.float64, 1e-9), (torch.float32, 1e-4)):
        store = _store(60, seed=5, dtype=dtype, l_init=(0.5, 6.0))
        lower = store.lower()
        factor = add_scaled_identity_to_factor(lower, 2.5)
        wide = lower.double()
        reference = torch.linalg.cholesky(wide @ wide.transpose(1, 2) + 2.5 * torch.eye(3, dtype=torch.float64))
        assert torch.all(torch.triu(factor, diagonal=1) == 0)
        torch.testing.assert_close(factor.double(), reference, rtol=tol, atol=tol)
        torch.testing.assert_close(add_scaled_identity_to_factor(lower, 0.0), lower)
    # Thin Gaussians in float32: a float32 Cholesky of L L^T + eps I fails here; the updates must not.
    store = _store(8, dtype=torch.float32, epsilon=25.0)
    with torch.no_grad():
        store.l_raw[:, :3] = 0.0
        store.l_raw[:, 3:] = 1.0e4
    lower = store.lower()
    factor = add_scaled_identity_to_factor(lower, 25.0)
    wide = lower.double()
    reference = torch.linalg.cholesky(wide @ wide.transpose(1, 2) + 25.0 * torch.eye(3, dtype=torch.float64))
    assert torch.isfinite(factor).all()
    torch.testing.assert_close(factor.double(), reference, rtol=2e-3, atol=1e-2)
    # Caching inside a render returns the same tensor and clears afterwards.
    with store.cached_factor() as cached:
        assert store.factor() is cached
    assert store.factor() is not cached


def test_epsilon_factor_survives_thin_gaussians_in_float32():
    # Entries of L near 1e4 make L L^T + eps I numerically singular in float32 (1e8 + 25 rounds to 1e8),
    # which is what a fit hit after 11k steps; the factor must still exist and respect the cap.
    store = _store(8, dtype=torch.float32, epsilon=25.0)
    with torch.no_grad():
        store.l_raw[:, :3] = 0.0
        store.l_raw[:, 3:] = 1.0e4
    factor = store.factor()
    assert factor.dtype == torch.float32 and torch.isfinite(factor).all()
    assert torch.all(torch.diagonal(factor, dim1=1, dim2=2) >= 5.0 - 1e-3)
    sigma = store.marginal_sigma()
    assert torch.isfinite(sigma).all() and torch.all(sigma <= 0.2 + 1e-4)
    plane = _plane(dtype=torch.float32)
    bounds = plane_bounds(store, plane, CHI2_3_95)
    assert bounds.boxes.shape[1] == 4


def test_paper_initialisation_and_chi2_constants():
    store = init_gaussians(
        500, torch.tensor([0.0, 0.0, 0.0]), torch.tensor([2.0, 2.0, 2.0]), generator=torch.Generator().manual_seed(1)
    )
    torch.testing.assert_close(store.colour(), torch.full((500,), 0.5))
    torch.testing.assert_close(store.opacity(), torch.full((500,), 0.731), atol=1e-6, rtol=0)
    assert store.l_raw.min() >= 4 and store.l_raw.max() <= 5
    variance = store.marginal_sigma() ** 2  # paper: 1.7e-3 .. 4.3e-3 under its normalisation
    assert variance.min() > 1.0e-3 and variance.max() < 6e-3
    assert chi2_threshold(0.95) == CHI2_3_95
    assert abs(chi2_threshold(0.99) - 11.345) < 1e-2
    with pytest.raises(ValueError):
        init_gaussians(0, torch.zeros(3), torch.ones(3))


def test_plane_bounds_match_brute_force_ellipsoid_extent():
    store, plane = _store(60), _plane()
    bounds = plane_bounds(store, plane, CHI2_3_95)
    covariance = torch.linalg.inv(store.precision())
    rotation = plane.rotation
    mu_plane = (store.mu - plane.origin) @ rotation
    for i in range(store.n):
        sigma_n = math.sqrt(float(rotation[:, 2] @ covariance[i] @ rotation[:, 2]))
        touches = abs(float(mu_plane[i, 2])) <= math.sqrt(CHI2_3_95) * sigma_n
        hx = math.sqrt(CHI2_3_95 * float(rotation[:, 0] @ covariance[i] @ rotation[:, 0]))
        hy = math.sqrt(CHI2_3_95 * float(rotation[:, 1] @ covariance[i] @ rotation[:, 1]))
        overlaps = (mu_plane[i, 0] + hx) / plane.spacing_rc[1] >= 0 and (mu_plane[i, 0] - hx) / plane.spacing_rc[
            1
        ] <= 15
        overlaps &= (mu_plane[i, 1] + hy) / plane.spacing_rc[0] >= 0 and (mu_plane[i, 1] - hy) / plane.spacing_rc[
            0
        ] <= 11
        assert (i in bounds.index.tolist()) == bool(touches and overlaps)
    # Every pixel inside the 95% ellipsoid lies inside the box of its Gaussian.
    points = plane.all_points().reshape(-1, 3)
    rows = torch.arange(12).repeat_interleave(16)
    cols = torch.arange(16).repeat(12)
    for k, i in enumerate(bounds.index.tolist()):
        delta = points - store.mu[i]
        q = torch.einsum("pi,ij,pj->p", delta, store.precision()[i], delta)
        inside = q <= CHI2_3_95
        r0, r1, c0, c1 = bounds.boxes[k].tolist()
        assert torch.all((rows[inside] >= r0) & (rows[inside] <= r1) & (cols[inside] >= c0) & (cols[inside] <= c1))


def test_plane_bounds_follow_a_frame_whose_axes_are_not_orthonormal():
    # Small Gaussians (boxes of a few pixels) on a frame with scaled and sheared axes: any error in
    # the plane coordinates moves a box off the pixels its Gaussian actually reaches.
    store, base = _store(400, l_init=(3.5, 5.0)), _plane()
    skew = torch.tensor([[1.08, 0.06, 0.0], [0.0, 0.94, 0.05], [0.03, 0.0, 1.0]], dtype=torch.float64)
    plane = PlaneFrame(base.origin, base.rotation @ skew, base.spacing_rc, base.shape_hw)
    bounds = plane_bounds(store, plane, CHI2_3_95)
    assert 20 < bounds.n_accepted < store.n
    # The reported coordinates are coefficients of the frame's own axes.
    torch.testing.assert_close(plane.origin + bounds.mu_plane @ plane.rotation.T, store.mu[bounds.index])
    # Every pixel inside a Gaussian's 95% ellipsoid lies inside its box, and no rejected Gaussian reaches a pixel.
    points = plane.all_points().reshape(-1, 3)
    rows, cols = torch.arange(12).repeat_interleave(16), torch.arange(16).repeat(12)
    delta = points[None] - store.mu[:, None]
    inside = torch.einsum("npi,nij,npj->np", delta, store.precision(), delta) <= CHI2_3_95
    accepted = torch.zeros(store.n, dtype=torch.bool)
    accepted[bounds.index] = True
    assert inside.any(dim=1).sum() > 20 and not inside[~accepted].any()
    for k, i in enumerate(bounds.index.tolist()):
        r0, r1, c0, c1 = bounds.boxes[k].tolist()
        hit = inside[i]
        assert torch.all((rows[hit] >= r0) & (rows[hit] <= r1) & (cols[hit] >= c0) & (cols[hit] <= c1))
    # With the truncation switched off the culled render is the dense one.
    wide = plane_bounds(store, plane, 1e6)
    wide_alpha, wide_colour, _ = rasterise_pairs(store, plane, wide, use_checkpoint=False)
    full_alpha, full_colour, _ = rasterise_dense(store, plane)
    torch.testing.assert_close(wide_alpha, full_alpha, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(wide_colour, full_colour, atol=1e-10, rtol=1e-10)


def test_gaussian_on_the_far_pixel_of_an_admitted_non_rigid_frame_is_rendered():
    # The l2 sweep of ultra_nerf_bench is admitted with rigid_atol=0.02; this frame's Gram error is 0.008.
    pose = torch.eye(4)
    pose[0, 0] = 1.004
    plane = PlaneFrame.from_pose(pose, (4, 100), (1.0, 1.0))
    mu = plane.points(torch.tensor([1.0]), torch.tensor([99.0]))  # exactly on pixel (1, 99)
    l_raw = torch.tensor([[10.0, 10.0, 10.0, 0.0, 0.0, 0.0]])
    store = GaussianStore(mu, l_raw, torch.tensor([4.0]), torch.tensor([4.0]), beta=1e-4)
    bounds = plane_bounds(store, plane)
    assert bounds.n_accepted == 1 and bounds.boxes[0].tolist() == [1, 1, 99, 99]
    sparse_alpha, _, _ = rasterise_pairs(store, plane, bounds, use_checkpoint=False)
    dense_alpha, _, _ = rasterise_dense(store, plane)
    assert dense_alpha[1, 99] > 0.9
    torch.testing.assert_close(sparse_alpha, dense_alpha, atol=1e-6, rtol=0)


def test_sparse_pairs_equal_box_masked_dense_exactly_and_full_dense_loosely():
    store, plane = _store(50), _plane()
    bounds = plane_bounds(store, plane, CHI2_3_95)
    assert 0 < bounds.n_accepted < store.n
    for budget in (10**9, 37):  # one chunk, then many tiny chunks
        sparse_alpha, sparse_colour, n_pairs = rasterise_pairs(
            store, plane, bounds, pair_budget=budget, use_checkpoint=False
        )
        dense_alpha, dense_colour, n_dense = rasterise_dense(store, plane, bounds)
        assert (
            n_pairs
            == n_dense
            == int((bounds.boxes[:, 1] - bounds.boxes[:, 0] + 1).mul(bounds.boxes[:, 3] - bounds.boxes[:, 2] + 1).sum())
        )
        torch.testing.assert_close(sparse_alpha, dense_alpha, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(sparse_colour, dense_colour, atol=1e-12, rtol=1e-12)
    full_alpha, _, _ = rasterise_dense(store, plane)
    assert (sparse_alpha - full_alpha).abs().max() < 0.05 * full_alpha.max()  # the chi-square truncation
    wide = plane_bounds(store, plane, 1e6)
    wide_alpha, wide_colour, _ = rasterise_pairs(store, plane, wide, use_checkpoint=False)
    full_alpha, full_colour, _ = rasterise_dense(store, plane)
    torch.testing.assert_close(wide_alpha, full_alpha, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(wide_colour, full_colour, atol=1e-10, rtol=1e-10)


def test_sparse_gradients_match_dense_gradients_with_and_without_checkpointing():
    plane = _plane()
    target = torch.rand(12, 16, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    grads = []
    for mode in ("dense", "pairs", "pairs-checkpoint"):
        store = _store(30, seed=5)
        bounds = plane_bounds(store, plane, CHI2_3_95)
        if mode == "dense":
            acc_alpha, acc_colour, _ = rasterise_dense(store, plane, bounds)
        else:
            acc_alpha, acc_colour, _ = rasterise_pairs(
                store, plane, bounds, pair_budget=50, use_checkpoint=mode.endswith("checkpoint")
            )
        image, _ = compose_image(
            acc_alpha, acc_colour, torch.tensor(0.01, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64)
        )
        ((image - target) ** 2).mean().backward()
        grads.append({name: parameter.grad.clone() for name, parameter in store.named_parameters()})
        assert all(torch.isfinite(g).all() for g in grads[-1].values())
        assert grads[-1]["mu"].abs().sum() > 0 and grads[-1]["l_raw"].abs().sum() > 0
    for name in grads[0]:
        torch.testing.assert_close(grads[1][name], grads[0][name], atol=1e-10, rtol=1e-8)
        torch.testing.assert_close(grads[2][name], grads[0][name], atol=1e-10, rtol=1e-8)


def test_composition_and_shadow_follow_the_paper_equations():
    acc_alpha = torch.tensor([[1.0, 0.0], [3.0, 0.0]])
    acc_colour = torch.tensor([[0.5, 0.0], [0.6, 0.0]])
    image, alpha_hat = compose_image(acc_alpha, acc_colour, torch.tensor(0.5), torch.tensor(0.2))
    torch.testing.assert_close(alpha_hat, torch.tensor([[1.5, 0.5], [3.5, 0.5]]))
    torch.testing.assert_close(image, torch.tensor([[(0.5 + 0.1) / 1.5, 0.2], [(0.6 + 0.1) / 3.5, 0.2]]))
    transmittance = shadow_transmittance(alpha_hat)
    expected = torch.exp(-torch.cumsum(alpha_hat * 0.5, dim=0))  # delta = 1 / H with H = 2
    torch.testing.assert_close(transmittance, expected)
    assert torch.all(transmittance[1] <= transmittance[0])  # shadows only accumulate down the beam
    assert not torch.allclose(shadow_transmittance(alpha_hat), shadow_transmittance(alpha_hat.T).T)
    with pytest.raises(ValueError):
        shadow_transmittance(torch.zeros(3))


def test_render_plane_image_end_to_end_with_and_without_shadow():
    store, plane = _store(50), _plane()
    bg_alpha, bg_colour = torch.tensor(0.01, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64)
    plain = render_plane_image(store, plane, bg_alpha, bg_colour, shadow=False, use_checkpoint=False)
    shaded = render_plane_image(store, plane, bg_alpha, bg_colour, shadow=True, use_checkpoint=False)
    dense = render_plane_image(store, plane, bg_alpha, bg_colour, shadow=False, rasteriser="dense")
    assert plain.image.shape == (12, 16) and plain.transmittance is None and shaded.transmittance is not None
    torch.testing.assert_close(plain.image, dense.image)
    torch.testing.assert_close(shaded.image, plain.image * shaded.transmittance)
    assert plain.n_pairs == dense.n_pairs and plain.bounds.n_accepted == dense.bounds.n_accepted
    assert plain.image.min() >= 0 and plain.image.max() <= 1
    with pytest.raises(ValueError):
        render_plane_image(store, plane, bg_alpha, bg_colour, rasteriser="triton")


def test_loss_and_position_schedule():
    a = torch.rand(20, 24, generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(l1_dssim(a, a), torch.tensor(0.0), atol=1e-6, rtol=0)
    assert l1_dssim(a, 1 - a) > l1_dssim(a, a + 0.01)
    torch.testing.assert_close(l1_dssim(a, a + 0.1, lambda_dssim=0.0), torch.tensor(0.1), atol=1e-6, rtol=0)
    assert mu_learning_rate(0, 1.6e-4, 1.6e-6, 100) == pytest.approx(1.6e-4)
    assert mu_learning_rate(100, 1.6e-4, 1.6e-6, 100) == pytest.approx(1.6e-6)
    assert mu_learning_rate(50, 1.6e-4, 1.6e-6, 100) == pytest.approx(1.6e-5)
    assert mu_learning_rate(500, 1.6e-4, 1.6e-6, 100) == pytest.approx(1.6e-6)


def _optimizer(store: GaussianStore) -> torch.optim.Adam:
    return torch.optim.Adam(
        [{"params": [getattr(store, name)], "lr": 0.05, "name": name} for name in ("mu", "l_raw", "c_raw", "a_raw")]
    )


def test_split_raw_tightens_children_by_the_split_factor():
    store = _store(10)
    child = GaussianStore(
        store.mu.data, split_raw(store.l_raw.data, store.beta, 1.6), store.c_raw.data, store.a_raw.data, store.beta
    )
    torch.testing.assert_close(child.marginal_sigma(), store.marginal_sigma() / 1.6)


def test_densify_prune_and_opacity_reset_keep_adam_state_consistent():
    store = _store(12, seed=2, dtype=torch.float32)
    optimizer = _optimizer(store)
    plane = _plane(dtype=torch.float32)
    bounds = plane_bounds(store, plane, 1e6)
    image = render_plane_image(
        store, plane, torch.tensor(0.01), torch.tensor(0.0), shadow=False, use_checkpoint=False
    ).image
    (image**2).mean().backward()
    optimizer.step()
    accumulate_position_gradient(store, bounds, plane, "inplane")
    assert torch.all(store.grad_count[bounds.index] == 1) and store.grad_accum.sum() > 0
    with torch.no_grad():  # two nearly transparent Gaussians and one huge one must be pruned
        store.a_raw[0:2] = -10.0
        store.l_raw[2, :3] = 0.0
    config = DensifyConfig(grad_threshold=0.0, percent_dense=0.3, max_gaussians=40, max_sigma_fraction=1.0)
    sigma_before = store.marginal_sigma().max(dim=1).values
    expected_split = sigma_before > config.percent_dense * 2.0
    survivors = ~expected_split & (store.opacity() >= config.min_opacity) & (sigma_before <= 2.0)
    kept_mu = store.mu.data[survivors].clone()
    stats = densify_and_prune(
        store, optimizer, config, extent=2.0, box_lower=torch.full((3,), -1.0), box_upper=torch.full((3,), 1.0)
    )
    assert stats["n_before"] == 12 and stats["n_after"] == store.n
    assert stats["n_after"] == 12 - stats["n_split"] + stats["n_cloned"] + 2 * stats["n_split"] - stats["n_pruned"]
    assert stats["n_pruned"] >= 3 and stats["n_split"] == int(expected_split.sum())
    assert torch.all(store.opacity() >= config.min_opacity)
    assert torch.all(store.marginal_sigma().max(dim=1).values <= 2.0)
    for group in optimizer.param_groups:  # the optimizer now owns the resized parameters with carried moments
        parameter = group["params"][0]
        assert parameter is getattr(store, group["name"]) and parameter.shape[0] == store.n
        state = optimizer.state[parameter]
        assert state["exp_avg"].shape == parameter.shape and state["exp_avg_sq"].shape == parameter.shape
    zero_rows = int((optimizer.state[store.mu]["exp_avg"] == 0).all(dim=1).sum())
    assert zero_rows >= stats["n_cloned"] + 2 * stats["n_split"] - stats["n_pruned"]
    for row in kept_mu:  # untouched survivors keep their values
        assert any(torch.allclose(row, candidate) for candidate in store.mu.data)
    assert (
        torch.all(store.grad_accum == 0) and torch.all(store.grad_count == 0) and store.grad_accum.shape == (store.n,)
    )
    reset_opacity(store, optimizer, 0.01)
    assert torch.all(store.opacity() <= 0.01 + 1e-6)
    state = optimizer.state[store.a_raw]
    assert torch.all(state["exp_avg"] == 0) and any(g["params"][0] is store.a_raw for g in optimizer.param_groups)


def test_adam_surgery_without_state_and_resize_bookkeeping():
    store = _store(6, dtype=torch.float32)
    optimizer = _optimizer(store)
    keep = torch.tensor([True, False, True, True, False, True])
    appended = {name: getattr(store, name).data[:2].clone() for name in ("mu", "l_raw", "c_raw", "a_raw")}
    adam_surgery(optimizer, store, keep, appended)
    assert store.n == 6 and store.grad_accum.shape == (6,)
    assert all(g["params"][0] is getattr(store, g["name"]) for g in optimizer.param_groups)
    with pytest.raises(ValueError):
        DensifyConfig(grad_statistic="screen")
    with pytest.raises(ValueError):
        GaussianStore(torch.zeros(3, 3), torch.zeros(3, 6), torch.zeros(3), torch.zeros(3), beta=0.0)


def test_numpy_points_agree_with_plane_frame():
    plane = _plane()
    rows, cols = torch.tensor([0.0, 11.0]), torch.tensor([0.0, 15.0])
    points = plane.points(rows, cols).numpy()
    expected = (
        plane.origin.numpy()
        + np.outer(cols.numpy() * 0.08, plane.rotation[:, 0].numpy())
        + np.outer(rows.numpy() * 0.1, plane.rotation[:, 1].numpy())
    )
    np.testing.assert_allclose(points, expected)


# ----------------------------------------------------------------------------- module and reconstructor

from dataclasses import replace  # noqa: E402

from sonovision.data.types import Sweep  # noqa: E402
from sonovision.geometry.transforms import grid_from_sweep, make_pose, rotation_matrix  # noqa: E402
from sonovision.recon.base import IntegrationStatus  # noqa: E402
from sonovision.recon.ultragauss import UltraGaussReconstructor, dominant_beam_axis  # noqa: E402
from sonovision.training.ultragauss_module import (  # noqa: E402
    UltraGaussModule,
    WallClockSnapshot,
    snapshot_names,
)


def _sweep(n: int = 8):
    rng = np.random.default_rng(0)
    poses = np.stack([make_pose(rotation_matrix("y", 0.3), [7, -4, 2.0 * i]) for i in range(n)])
    images = rng.random((n, 8, 10), dtype=np.float32)
    return Sweep(images, poses, (1, 2), "fixture", pose_source="simulated", metadata={"synthetic": True})


def _adapter(tmp_path, **model):
    return UltraGaussReconstructor(
        tmp_path,
        model={
            "n_gaussians": 150,
            "pair_budget": 5000,
            "densify": {"start": 1, "interval": 2, "opacity_reset_interval": 0},
            **model,
        },
        steps_per_epoch=4,
        validation_fraction=0.25,
        device="cpu",
        grid_spacing_xyz=(2, 2, 2),
    )


def _module(**kwargs) -> UltraGaussModule:
    defaults = dict(
        shape_hw=[8, 10],
        spacing_rc=[1.0, 2.0],
        input_sha256="digest",
        centre_mm=[0.0, 0.0, 0.0],
        scale_mm=10.0,
        box_lower=[-1.0, -1.0, -1.0],
        box_upper=[1.0, 1.0, 1.0],
        n_gaussians=50,
        pair_budget=1000,
    )
    return UltraGaussModule(**{**defaults, **kwargs})


def test_module_validates_hyperparameters_and_normalises_geometry():
    for bad in ({"loss": "huber"}, {"alpha_bg": 0.0}, {"chi2_p": 1.5}, {"n_gaussians": 0}, {"source_revision": "x"}):
        with pytest.raises(ValueError):
            _module(**bad)
    module = _module(centre_mm=[5.0, -3.0, 1.0], scale_mm=20.0)
    pose = torch.tensor(make_pose(rotation_matrix("x", 0.2), [5.0, -3.0, 11.0]), dtype=torch.float32)
    plane = module.plane(pose, (8, 10), (1.0, 2.0))
    torch.testing.assert_close(plane.origin, torch.tensor([0.0, 0.0, 0.5]))
    assert plane.spacing_rc == (0.05, 0.1) and plane.shape_hw == (8, 10)
    assert module.alpha_bg().item() == pytest.approx(0.01) and module.c_bg().item() == pytest.approx(0.5)
    assert module.densify_config.max_gaussians == 200
    # sigma_max_fraction sets epsilon = 1 / (fraction * extent)^2; 0 disables the cap (exact Eq 11).
    assert module.store.epsilon == pytest.approx(1.0 / (0.1 * module.extent) ** 2)
    assert torch.all(module.store.marginal_sigma() <= 0.1 * module.extent + 1e-6)
    assert _module(sigma_max_fraction=0.0).store.epsilon == 0.0
    with pytest.raises(ValueError):
        _module(sigma_max_fraction=-1.0)


def test_grid_evaluation_equals_rendering_voxel_centres_without_shadow():
    module = _module()
    sweep = _sweep()
    grid = grid_from_sweep(sweep, (2, 2, 2), margin_mm=2)
    volume = module.evaluate_grid(grid)
    assert volume.shape == grid.shape_zyx
    centres = torch.as_tensor(grid.voxel_centers_world()[3], dtype=torch.float32)  # one z-slice, [H, W, 3]
    origin = grid.index_to_world(np.array([0.0, 0.0, 3.0]))
    pose = torch.as_tensor(make_pose(grid.direction, origin), dtype=torch.float32)
    rendered = module.render_plane(pose, grid.shape_zyx[1:], (grid.spacing_xyz[1], grid.spacing_xyz[0]), shadow=False)
    np.testing.assert_allclose(volume[3], rendered.detach().numpy(), atol=1e-6)
    plane = module.plane(pose, grid.shape_zyx[1:], (grid.spacing_xyz[1], grid.spacing_xyz[0]))
    np.testing.assert_allclose(plane.all_points().numpy() * 10.0, centres.numpy(), atol=1e-4)


def test_grid_evaluation_with_a_beam_axis_applies_the_shadow_along_that_axis():
    # A near-unit chi-square cutoff makes every box cover the plane, so the mixture at a voxel centre no longer
    # depends on which plane orientation rendered it and the shadow is the only difference.
    module = _module(chi2_p=0.9999999)
    grid = grid_from_sweep(_sweep(), (2, 2, 2), margin_mm=2)
    unshadowed = module.evaluate_grid(grid)
    depth, height, width = grid.shape_zyx
    alpha = np.stack(
        [
            module.render(
                torch.as_tensor(
                    make_pose(grid.direction, grid.index_to_world(np.array([0.0, 0.0, float(k)]))), dtype=torch.float32
                ),
                (height, width),
                (grid.spacing_xyz[1], grid.spacing_xyz[0]),
                shadow=False,
            )
            .alpha_hat.detach()
            .numpy()
            for k in range(depth)
        ]
    )
    for axis in (0, 1, 2):
        for sign in (1, -1):
            shadowed = module.evaluate_grid(grid, beam_axis=(axis, sign))
            array_axis = 2 - axis  # grid axes are x, y, z; the array is z, y, x
            ordered = np.flip(alpha, array_axis) if sign < 0 else alpha
            transmittance = np.exp(-np.cumsum(ordered / alpha.shape[array_axis], axis=array_axis))
            if sign < 0:
                transmittance = np.flip(transmittance, array_axis)
            assert shadowed.shape == unshadowed.shape
            np.testing.assert_allclose(shadowed, unshadowed * transmittance, atol=1e-5)
            assert not np.allclose(shadowed, unshadowed)
    with pytest.raises(ValueError):
        module.evaluate_grid(grid, beam_axis=(3, 1))
    unshadowed_model = _module(chi2_p=0.9999999, shadow=False)
    np.testing.assert_allclose(unshadowed_model.evaluate_grid(grid), unshadowed_model.evaluate_grid(grid, None))
    with pytest.raises(ValueError, match="without the shadow term"):
        unshadowed_model.evaluate_grid(grid, beam_axis=(1, 1))


def test_dominant_beam_axis_snaps_to_the_nearest_grid_axis_within_tolerance():
    grid = grid_from_sweep(_sweep(), (2, 2, 2), margin_mm=2)

    def poses(rotation):
        return np.stack([make_pose(rotation, [0.0, 0.0, 2.0 * i]) for i in range(4)])

    assert dominant_beam_axis(_sweep().poses, grid, 5.0) == ((1, 1), 0.0)  # beams along +y
    (axis, sign), angle = dominant_beam_axis(poses(rotation_matrix("z", math.radians(3))), grid, 5.0)
    assert (axis, sign) == (1, 1) and angle == pytest.approx(3.0, abs=1e-6)
    assert dominant_beam_axis(poses(rotation_matrix("z", math.radians(10))), grid, 5.0) is None
    assert dominant_beam_axis(poses(rotation_matrix("z", math.radians(90))), grid, 5.0)[0] == (0, -1)
    assert dominant_beam_axis(poses(rotation_matrix("x", math.radians(90))), grid, 5.0)[0] == (2, 1)
    opposing = np.concatenate([poses(np.eye(3)), poses(rotation_matrix("z", math.pi))])
    assert dominant_beam_axis(opposing, grid, 5.0) is None
    for bad in ({"volume_shadow": "on"}, {"beam_axis_tolerance_deg": -1.0}):
        with pytest.raises(ValueError):
            UltraGaussReconstructor("unused", **bad)


def test_fit_densifies_renders_natively_reloads_with_new_count_and_guards_inputs(tmp_path):
    sweep = _sweep()
    adapter = _adapter(tmp_path / "fit")
    training, validation = adapter._partition(sweep)
    assert set(training.frame_ids).isdisjoint(validation.frame_ids)
    assert adapter.default_grid(sweep).same_geometry(grid_from_sweep(training, (2, 2, 2), margin_mm=2))
    result = adapter.fit(sweep)
    assert result.method.status == IntegrationStatus.ADAPTED and result.render_mode == "model"
    assert result.pose_source == "simulated" and not adapter.supports_pose_estimation
    assert result.volume.array.shape == result.volume.grid.shape_zyx
    assert result.volume.array.min() >= 0 and result.volume.array.max() <= 1
    assert result.extras["n_density_events"] >= 1 and result.extras["n_gaussians"] != 150
    rendered = result.render_plane(sweep.poses[0], sweep.frame_shape_hw, sweep.spacing_rc)
    assert rendered.shape == sweep.frame_shape_hw and np.isfinite(rendered).all()
    membership = json.loads((tmp_path / "fit" / "fixture" / "membership.json").read_text())
    assert membership["fitting_frame_ids"] == training.frame_ids and membership["paper_unspecified"]
    # The fixture's beams run along +y, so the exported volume carries the shadow along the grid y axis.
    assert membership["volume_beam_axis"] == [1, 1] and membership["volume_beam_angle_deg"] == 0.0
    assert "shadow (Eq 15) integrated along the grid +y axis" in result.volume.metadata["volume_semantics"]
    plain = UltraGaussReconstructor(
        tmp_path / "plain",
        model=adapter.model,
        trainer=adapter.trainer_options,
        validation_fraction=0.25,
        device="cpu",
        grid_spacing_xyz=(2, 2, 2),
        checkpoint_path=result.extras["checkpoint_path"],
        volume_shadow="off",
    ).fit(sweep)
    assert plain.extras["volume_beam_axis"] is None and "without shadow" in plain.volume.metadata["volume_semantics"]
    assert not np.allclose(plain.volume.array, result.volume.array)
    # A model fitted without the shadow term exports its full render: no beam axis, whatever volume_shadow says.
    unshadowed = _adapter(tmp_path / "noshadow", shadow=False).fit(sweep)
    assert unshadowed.extras["volume_beam_axis"] is None
    assert "fitted without the shadow term" in unshadowed.volume.metadata["volume_semantics"]
    inferred = UltraGaussReconstructor(
        tmp_path / "noshadow-reload",
        checkpoint_path=unshadowed.extras["checkpoint_path"],
        validation_fraction=0.25,
        grid_spacing_xyz=(2, 2, 2),
        device="cpu",
    ).fit(sweep)
    assert inferred.extras["volume_beam_axis"] is None
    assert "fitted without the shadow term" in inferred.volume.metadata["volume_semantics"]
    np.testing.assert_array_equal(inferred.volume.array, unshadowed.volume.array)
    assert "reference_should_not_flow" not in json.dumps(membership)
    events = json.loads((tmp_path / "fit" / "fixture" / "density_events.json").read_text())
    assert events["n_gaussians"] == result.extras["n_gaussians"]
    # Inference from the checkpoint rebuilds the store at the saved count and reproduces the renderer.
    reload = _adapter(tmp_path / "reload")
    reload.checkpoint_path = result.extras["checkpoint_path"]
    again = reload.fit(sweep)
    assert again.extras["n_gaussians"] == result.extras["n_gaussians"]
    plane = (sweep.poses[1], sweep.frame_shape_hw, sweep.spacing_rc)
    np.testing.assert_allclose(again.render_plane(*plane), result.render_plane(*plane), atol=1e-6)
    with pytest.raises(ValueError, match="fingerprint"):
        reload.fit(replace(sweep, images=sweep.images * 0.5))
    other = _adapter(tmp_path / "other", shadow=False)
    other.checkpoint_path = result.extras["checkpoint_path"]
    with pytest.raises(ValueError, match="differs from checkpoint"):
        other.fit(sweep)


def test_wall_clock_snapshots_are_written_once_per_budget(tmp_path):
    sweep = _sweep()
    adapter = _adapter(tmp_path / "snap", densify={"enabled": False})
    adapter.snapshot_minutes = [1e-9, 1e-8]  # elapse immediately
    result = adapter.fit(sweep)
    saved = result.extras["snapshots"]
    assert len(saved) == 2 and all(Path(path).is_file() for path in saved.values())
    assert len(set(saved.values())) == 2  # one file per budget, not one file written twice
    callback = WallClockSnapshot(tmp_path, [0.0, -1.0])
    assert callback.pending == []


def test_snapshot_budgets_map_to_distinct_checkpoint_names(tmp_path):
    assert snapshot_names([20, 5]) == {5.0: "snapshot_t05min.ckpt", 20.0: "snapshot_t20min.ckpt"}
    assert list(snapshot_names([5, 5.4, 0.07, 0.02, 0, -1, 5.0]).values()) == [
        "snapshot_t0.02min.ckpt",
        "snapshot_t0.07min.ckpt",
        "snapshot_t05min.ckpt",
        "snapshot_t5.4min.ckpt",
    ]
    with pytest.raises(ValueError, match="distinct checkpoint names"):
        snapshot_names([5.0000001, 5.0000002])
    with pytest.raises(ValueError, match="distinct checkpoint names"):
        UltraGaussReconstructor(tmp_path, snapshot_minutes=[5.0000001, 5.0000002])


def test_checkpoint_restores_the_next_random_density_split(tmp_path):
    module = _module(
        n_gaussians=4,
        densify={
            "start": 0,
            "stop": 10,
            "interval": 1,
            "grad_threshold": 0.0,
            "percent_dense": 0.0,
            "max_gaussians": 64,
            "max_sigma_fraction": 100.0,
            "margin": 100.0,
        },
    )
    optimizer = module.configure_optimizers()
    module.store.grad_accum.fill_(1)
    module.store.grad_count.fill_(1)
    module._density_control(optimizer, 1)
    checkpoint = {
        "state_dict": module.state_dict(),
        "hyper_parameters": dict(module.hparams),
        "pytorch-lightning_version": lightning_version,
    }
    module.on_save_checkpoint(checkpoint)
    path = tmp_path / "density.ckpt"
    torch.save(checkpoint, path)
    restored = UltraGaussModule.load_from_checkpoint(path, weights_only=True)
    restored_optimizer = restored.configure_optimizers()
    torch.testing.assert_close(module.store.mu, restored.store.mu, rtol=0, atol=0)
    for model, opt in ((module, optimizer), (restored, restored_optimizer)):
        model.store.grad_accum.fill_(1)
        model.store.grad_count.fill_(1)
        model._density_control(opt, 2)
    assert module.store.n == restored.store.n == 16
    torch.testing.assert_close(module.store.mu, restored.store.mu, rtol=0, atol=0)
    checkpoint.pop("densify_rng_state")
    with pytest.warns(UserWarning, match="Legacy.*RNG state"):
        restored.on_load_checkpoint(checkpoint)


def test_fp32_guard_refuses_mixed_precision(tmp_path):
    adapter = _adapter(tmp_path / "half", densify={"enabled": False})
    adapter.trainer_options = {
        "_target_": "lightning.pytorch.Trainer",
        "accelerator": "cpu",
        "devices": 1,
        "max_epochs": 1,
        "max_steps": -1,
        "precision": "bf16-mixed",
        "enable_progress_bar": False,
        "log_every_n_steps": 1,
    }
    with pytest.raises(RuntimeError, match="float32 only"):
        adapter.fit(_sweep())


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_gpu_pair_rasteriser_speed_and_memory_at_paper_scale():
    """Paper scale on one frame: N = 100k with the U[4,5] init, 160x128 frame; forward+backward in < 1 s, < 4 GB."""
    device = torch.device("cuda")
    generator = torch.Generator().manual_seed(0)
    store = init_gaussians(100_000, torch.full((3,), -1.0), torch.full((3,), 1.0), generator=generator).to(device)
    pose = torch.eye(4, device=device)
    pose[:3, 3] = torch.tensor([-0.5, -0.6, 0.05], device=device)
    plane = PlaneFrame.from_pose(pose, (160, 128), (0.0075, 0.0075))
    bg_alpha, bg_colour = torch.tensor(0.01, device=device), torch.tensor(0.0, device=device)
    target = torch.rand(160, 128, device=device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    import time

    start = time.perf_counter()
    for _ in range(3):
        output = render_plane_image(store, plane, bg_alpha, bg_colour, pair_budget=4_000_000)
        l1_dssim(output.image, target).backward()
        store.zero_grad()
    torch.cuda.synchronize()
    seconds = (time.perf_counter() - start) / 3
    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
    assert output.bounds.n_accepted > 0 and output.n_pairs > 0
    assert seconds < 1.0, f"{seconds:.3f} s per forward+backward"
    assert peak_gb < 4.0, f"{peak_gb:.2f} GB peak"
