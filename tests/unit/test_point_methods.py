"""Tanish's benchmark point methods (bench/methods) ported into the package.

Parity tests compare our plane renders on withheld poses with his ``predict`` / ``fit_predict`` on the same training
and query points (built by his ``bench.problem.make_team_problem``) while ``bench/`` still lives in the repository.
"""

import json

import numpy as np
import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from sonovision.data.types import Sweep, VolumeGrid
from sonovision.recon.base import IntegrationStatus
from sonovision.recon.fourier_mlp import FourierMLPReconstructor, resolve_device
from sonovision.recon.gaussian_field import GaussianFieldReconstructor
from sonovision.recon.hashgrid import HashGridReconstructor
from sonovision.recon.idw import IDWReconstructor, training_points

TINY_GRID = VolumeGrid((2, 2, 2), (10.0, 10.0, 10.0))
COARSE = {"grid_spacing_xyz": (4.0, 4.0, 4.0)}
needs_cuda_init = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="bench hashgrid/gaussian_field call torch.cuda.synchronize() unconditionally"
)

# Defaults of bench/run.py METHODS (his published results). Both the classes and the configs must reproduce them.
BENCH_DEFAULTS = {
    "idw": (IDWReconstructor, {"k": 4, "workers": 4}),
    "nearest": (IDWReconstructor, {"k": 1, "workers": 4}),
    "fourier_mlp": (
        FourierMLPReconstructor,
        {"n_freq": 6, "width": 128, "steps": 2500, "batch": 4096, "lr": 1e-3, "log_every": 250, "eval_chunk": 32768},
    ),
    "hashgrid": (
        HashGridReconstructor,
        {
            "levels": 12,
            "features": 2,
            "width": 64,
            "log2_table": 17,
            "base_res": 16,
            "max_res": 512,
            "steps": 3000,
            "batch": 8192,
            "lr": 1e-2,
            "mlp_lr": None,
            "weight_decay": 1e-6,
            "betas": (0.9, 0.99),
            "eps": 1e-15,
            "log_every": 250,
            "margin_mm": 2.0,
            "eval_chunk": 65536,
        },
    ),
    "gaussian_field": (
        GaussianFieldReconstructor,
        {
            "n_gaussians": 2048,
            "init_log_scale": -3.2,
            "init_weight": 0.02,
            "steps": 10000,
            "batch": 2048,
            "lr": 5e-4,
            "log_every": 250,
            "eval_chunk": 4096,
        },
    ),
}

# Cheap CPU instances for the pipeline smoke tests (same code paths, few steps, coarse grid).
SMOKE = {
    "idw": lambda: IDWReconstructor(**COARSE),
    "nearest": lambda: IDWReconstructor(k=1, **COARSE),
    "fourier_mlp": lambda: FourierMLPReconstructor(steps=5, device="cpu", **COARSE),
    "hashgrid": lambda: HashGridReconstructor(steps=5, device="cpu", **COARSE),
    "gaussian_field": lambda: GaussianFieldReconstructor(steps=5, n_gaussians=256, device="cpu", **COARSE),
}


@pytest.fixture(scope="module")
def bench_problem():
    return pytest.importorskip("bench.problem", reason="bench/ (Tanish's harness) is no longer in the repository")


@pytest.fixture(scope="module")
def split(tiny_case):
    """Withhold three consecutive frames of the first sweep; the orthogonal sweep still crosses them."""
    sweep = tiny_case.sweep
    test_idx = np.array([4, 5, 6])
    train_idx = np.setdiff1d(np.arange(len(sweep)), test_idx)
    return sweep, train_idx, test_idx


def _fit_and_render(recon, split):
    sweep, train_idx, test_idx = split
    result = recon.fit(sweep.subset(train_idx), TINY_GRID)
    withheld = sweep.subset(test_idx)
    rendered = np.stack(
        [result.render_plane(pose, withheld.frame_shape_hw, withheld.spacing_rc) for pose in withheld.poses]
    )
    return result, rendered


def _expected(problem, pred):
    return np.asarray(pred, dtype=np.float32).reshape(problem.n_test, *problem.shape_hw)


# ----------------------------------------------------------------------------- parity with bench/methods
def test_training_points_match_bench_problem(bench_problem, split):
    sweep, train_idx, test_idx = split
    problem = bench_problem.make_team_problem(sweep, train_idx, test_idx)
    xyz, val = training_points(sweep.subset(train_idx))
    np.testing.assert_array_equal(xyz, problem.train_xyz)
    np.testing.assert_array_equal(val, problem.train_val)
    assert val.dtype == problem.train_val.dtype


@pytest.mark.parametrize("k", [1, 4])
def test_idw_matches_benchmark(bench_problem, split, k):
    from bench.methods import idw

    problem = bench_problem.make_team_problem(*split)
    expected, nearest = idw.predict(problem.train_xyz, problem.train_val, problem.query_xyz, k=k)
    result, rendered = _fit_and_render(IDWReconstructor(k=k), split)
    np.testing.assert_allclose(rendered, _expected(problem, expected), atol=1e-5, rtol=0)
    np.testing.assert_allclose(result.extras["nearest_distance_mm"](problem.query_xyz), nearest, rtol=1e-12)
    assert result.extras["kd_tree_points"] == len(problem.train_xyz)
    assert result.method.name == ("nearest" if k == 1 else "idw")


def test_fourier_mlp_matches_benchmark(bench_problem, split):
    from bench.methods import fourier_mlp

    problem = bench_problem.make_team_problem(*split)
    expected, extra, _ = fourier_mlp.fit_predict(
        problem.train_xyz, problem.train_val, problem.query_xyz, seed=3, steps=30, device="cpu"
    )
    result, rendered = _fit_and_render(FourierMLPReconstructor(steps=30, seed=3, device="cpu"), split)
    np.testing.assert_allclose(rendered, _expected(problem, expected), atol=1e-5, rtol=0)
    np.testing.assert_allclose(result.extras["loss_history"], extra["loss_history"], rtol=1e-6)


@needs_cuda_init
def test_hashgrid_matches_benchmark(bench_problem, split):
    from bench.methods import hashgrid

    problem = bench_problem.make_team_problem(*split)
    expected, extra = hashgrid.fit_predict(problem, seed=3, steps=30, device="cpu")
    result, rendered = _fit_and_render(HashGridReconstructor(steps=30, seed=3, device="cpu"), split)
    np.testing.assert_allclose(rendered, _expected(problem, expected), atol=1e-5, rtol=0)
    np.testing.assert_allclose(result.extras["loss_history"], extra["loss_history"], rtol=1e-6)


@needs_cuda_init
def test_gaussian_field_matches_benchmark(bench_problem, split):
    from bench.methods import gaussian_field

    problem = bench_problem.make_team_problem(*split)
    expected, extra = gaussian_field.fit_predict(problem, seed=3, steps=30, device="cpu")
    result, rendered = _fit_and_render(GaussianFieldReconstructor(steps=30, seed=3, device="cpu"), split)
    np.testing.assert_allclose(rendered, _expected(problem, expected), atol=1e-5, rtol=0)
    np.testing.assert_allclose(result.extras["loss_history"], extra["loss_history"], rtol=1e-6)
    assert result.extras["n_gaussians_effective"] == 2048


# ----------------------------------------------------------------------------- pipeline smoke
@pytest.mark.parametrize("name", list(SMOKE))
def test_fit_exports_grid_volume_and_model_renderer(tiny_case, name):
    sweep = tiny_case.sweep
    recon = SMOKE[name]()
    grid = recon.default_grid(sweep)
    result = recon.fit(sweep)
    assert result.volume.grid.same_geometry(grid)
    assert result.volume.array.shape == grid.shape_zyx
    assert result.volume.array.dtype == np.float32
    assert result.volume.array.min() >= 0 and result.volume.array.max() <= 1
    assert result.method.status == IntegrationStatus.SIMPLIFIED
    assert result.method.name == name
    assert result.pose_source == sweep.pose_source
    np.testing.assert_array_equal(result.poses, sweep.poses)
    assert result.poses is not sweep.poses
    assert result.render_mode == "model"
    plane = result.render_plane(sweep.poses[0], sweep.frame_shape_hw, sweep.spacing_rc)
    assert plane.shape == sweep.frame_shape_hw and plane.dtype == np.float32 and np.isfinite(plane).all()
    h, w = sweep.frame_shape_hw
    assert result.extras["n_training_points"] == sweep.n_frames * h * w
    assert result.extras["device"] == "cpu"
    assert result.extras["optimisation_seconds"] >= 0
    assert result.fit_seconds > 0
    json.dumps(result.summary())  # run_case writes this to metadata
    if name in ("idw", "nearest"):
        assert result.extras["kd_tree_points"] == result.extras["n_training_points"]
    else:
        assert result.extras["loss_history"] == [[0, pytest.approx(result.extras["loss_history"][0][1])]]
        assert result.extras["seed"] == 0


@pytest.mark.parametrize("k", [1, 4])
def test_idw_reproduces_training_pixels_at_training_poses(tiny_case, k):
    sweep = tiny_case.sweep.subset([0, 13])
    result = IDWReconstructor(k=k, **COARSE).fit(sweep)
    plane = result.render_plane(sweep.poses[1], sweep.frame_shape_hw, sweep.spacing_rc)
    # The pixel itself sits at distance 0 (weight 1e12) and dominates its three 1.6 mm neighbours.
    np.testing.assert_allclose(plane, sweep.images[1], atol=1e-6)


def test_fits_are_deterministic_for_a_seed_and_differ_across_seeds(tiny_case):
    sweep = tiny_case.sweep.subset(range(0, 24, 4))
    a = FourierMLPReconstructor(steps=5, seed=1, device="cpu", **COARSE).fit(sweep)
    b = FourierMLPReconstructor(steps=5, seed=1, device="cpu", **COARSE).fit(sweep)
    c = FourierMLPReconstructor(steps=5, seed=2, device="cpu", **COARSE).fit(sweep)
    np.testing.assert_array_equal(a.volume.array, b.volume.array)
    assert not np.array_equal(a.volume.array, c.volume.array)


# ----------------------------------------------------------------------------- configs and defaults
@pytest.mark.parametrize("name", list(BENCH_DEFAULTS))
def test_class_defaults_and_config_reproduce_benchmark_defaults(name):
    cls, expected = BENCH_DEFAULTS[name]
    root = OmegaConf.create({"seed": 0, "device": "cpu", "recon": OmegaConf.load(f"configs/recon/{name}.yaml")})
    model = instantiate(root.recon)
    assert isinstance(model, cls)
    assert model.info.name == name
    assert model.grid_spacing_xyz == (1.0, 1.0, 1.0) and model.grid_margin_mm == 2.0
    for key, value in expected.items():
        assert getattr(model, key) == value, key
        if name != "nearest":
            assert getattr(cls(), key) == value, key
    if cls is not IDWReconstructor:
        assert model.seed == 0 and model.device == "cpu"
        assert cls().seed == 0 and cls().device == "auto"


# ----------------------------------------------------------------------------- validation
@pytest.mark.parametrize(
    ("cls", "kwargs"),
    [
        (IDWReconstructor, {"k": 0}),
        (IDWReconstructor, {"k": 2.5}),
        (IDWReconstructor, {"k": True}),
        (IDWReconstructor, {"workers": 0}),
        (IDWReconstructor, {"grid_spacing_xyz": (0, 1, 1)}),
        (FourierMLPReconstructor, {"n_freq": 0}),
        (FourierMLPReconstructor, {"width": 0}),
        (FourierMLPReconstructor, {"steps": 0}),
        (FourierMLPReconstructor, {"batch": 0}),
        (FourierMLPReconstructor, {"lr": 0}),
        (FourierMLPReconstructor, {"lr": float("nan")}),
        (FourierMLPReconstructor, {"log_every": 0}),
        (FourierMLPReconstructor, {"seed": -1}),
        (FourierMLPReconstructor, {"device": "tpu"}),
        (FourierMLPReconstructor, {"eval_chunk": 0}),
        (HashGridReconstructor, {"levels": 1}),
        (HashGridReconstructor, {"features": 0}),
        (HashGridReconstructor, {"log2_table": 0}),
        (HashGridReconstructor, {"base_res": 0}),
        (HashGridReconstructor, {"max_res": 8}),
        (HashGridReconstructor, {"mlp_lr": 0}),
        (HashGridReconstructor, {"weight_decay": -1}),
        (HashGridReconstructor, {"betas": (1.0, 0.99)}),
        (HashGridReconstructor, {"betas": (0.9,)}),
        (HashGridReconstructor, {"eps": 0}),
        (HashGridReconstructor, {"margin_mm": -1}),
        (GaussianFieldReconstructor, {"n_gaussians": 0}),
        (GaussianFieldReconstructor, {"init_log_scale": float("inf")}),
        (GaussianFieldReconstructor, {"init_weight": float("nan")}),
        (GaussianFieldReconstructor, {"batch": 0}),
    ],
)
def test_invalid_hyperparameters_are_rejected(cls, kwargs):
    with pytest.raises(ValueError):
        cls(**kwargs)


def test_k_larger_than_training_set_is_rejected():
    sweep = Sweep(np.full((1, 2, 2), 0.5, np.float32), np.eye(4)[None], (1, 1), "four-pixels")
    with pytest.raises(ValueError, match="exceeds"):
        IDWReconstructor(k=5).fit(sweep, TINY_GRID)


def test_device_resolution(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == "cpu"
    assert resolve_device("cpu") == "cpu"
    with pytest.raises(ValueError, match="CUDA"):
        resolve_device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == "cuda"
