"""Adapted renderer physics, canonical geometry and real Lightning optimization."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from sonovision.data.types import Sweep
from sonovision.geometry.transforms import frame_pixel_centers_world, grid_from_sweep, make_pose, rotation_matrix
from sonovision.recon.base import IntegrationStatus
from sonovision.recon.studio import StudioReconstructor
from sonovision.recon.studio_core import StudioField, frame_points_m, studio_render_maps
from sonovision.training.recon_module import StudioModule


def _sweep():
    poses = np.stack([make_pose(rotation_matrix("y", 0.3), [7, -4, i]) for i in range(8)])
    return Sweep(
        np.full((8, 8, 10), 0.05, np.float32),
        poses,
        (1, 2),
        "fixture",
        pose_source="simulated",
        metadata={"synthetic": True, "reference_should_not_flow": "secret"},
    )


def _adapter(tmp_path, **kwargs):
    return StudioReconstructor(
        tmp_path,
        model={"depth": 2, "width": 8, "multires": 2, "learning_rate": 0.01},
        steps_per_epoch=4,
        validation_fraction=0.25,
        device="cpu",
        **kwargs,
    )


def test_canonical_frame_sampling_preserves_rotated_anisotropic_world_mm():
    sweep = _sweep()
    points = frame_points_m(torch.from_numpy(sweep.poses[0]), sweep.frame_shape_hw, sweep.spacing_rc)
    expected = frame_pixel_centers_world(sweep.poses[0], sweep.frame_shape_hw, sweep.spacing_rc)
    np.testing.assert_allclose(points.numpy().transpose(1, 0, 2) * 1000, expected, atol=1e-12)


def test_renderer_attenuation_transmission_and_unused_channels_have_explicit_semantics():
    raw = torch.zeros(6, 8, 5, requires_grad=True)
    maps = studio_render_maps(raw)
    assert maps["intensity_map"].shape == (1, 1, 8, 6)
    torch.testing.assert_close(maps["attenuation_total"], torch.ones(1, 1, 8, 6))
    expected = (0.5 ** torch.arange(8))[:, None].expand(8, 6)
    torch.testing.assert_close(maps["reflection_total"][0, 0], expected)
    assert maps["intensity_map"][0, 0, 0].min() > 1  # upstream unnormalized amplification, never silently clipped
    maps["intensity_map"].sum().backward()
    assert torch.isfinite(raw.grad).all() and raw.grad[..., 1:3].abs().sum() > 0
    assert raw.grad[..., 3:].abs().sum() == 0  # upstream outputs 3 and 4 are unused


def test_validation_seed_replays_speckle_without_mutating_training_rng():
    module = StudioModule([8, 10], [1, 2], "fixture", depth=2, width=8)
    pose = torch.eye(4)
    state = torch.random.get_rng_state().clone()
    a = module.render_maps(pose, (8, 10), (1, 2), seed=21)["intensity_map"]
    assert torch.equal(state, torch.random.get_rng_state())
    b = module.render_maps(pose, (8, 10), (1, 2), seed=21)["intensity_map"]
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    c = module.render_maps(pose, (8, 10), (1, 2), seed=22)["intensity_map"]
    assert not torch.equal(a, c)


def test_export_preserves_explicit_source_pose_tolerance(tmp_path):
    sweep = _sweep()
    poses = sweep.poses.copy()
    poses[:, :3, 1] += 0.005 * poses[:, :3, 0]
    sweep = replace(sweep, poses=poses, metadata={**sweep.metadata, "rigid_atol": 0.02})
    result = _adapter(tmp_path).fit(sweep)
    np.testing.assert_array_equal(result.poses, poses)
    assert np.isfinite(result.volume.array).all()
    assert result.render_mode == "model"
    assert result.volume.array.max() > 0


def test_actual_reconstruction_optimization_reload_resume_and_leakage_guard(tmp_path):
    sweep = _sweep()
    adapter = _adapter(tmp_path / "train", diagnostics=True)
    training, validation = adapter._partition(sweep)
    assert set(training.frame_ids).isdisjoint(validation.frame_ids)
    assert adapter.default_grid(sweep).same_geometry(grid_from_sweep(training, (2, 2, 2), margin_mm=2))
    result = adapter.fit(sweep)
    assert result.method.status == IntegrationStatus.ADAPTED and result.render_mode == "model"
    np.testing.assert_array_equal(result.poses, sweep.poses)  # known input poses are never refined
    assert result.volume.grid.same_geometry(adapter.default_grid(sweep))
    assert result.volume.array.min() >= 0 and result.volume.array.max() <= 1
    checkpoint = result.extras["checkpoint_path"]
    trained = StudioModule.load_from_checkpoint(checkpoint, weights_only=True)
    pose = torch.tensor(training.poses[0], dtype=torch.float32)
    # seed_everything(0) in adapter initializes the actual network reproducibly.
    torch.manual_seed(0)
    before = StudioModule(**dict(trained.hparams))
    target = torch.tensor(training.images[0])
    initial = before.render_maps(pose, (8, 10), (1, 2), seed=123)["intensity_map"][0, 0]
    final = trained.render_maps(pose, (8, 10), (1, 2), seed=123)["intensity_map"][0, 0]
    assert torch.mean((final - target) ** 2) < torch.mean((initial - target) ** 2)
    restored = _adapter(tmp_path / "load", checkpoint_path=checkpoint).fit(sweep)
    np.testing.assert_array_equal(
        result.render_plane(sweep.poses[0], (8, 10), (1, 2)), restored.render_plane(sweep.poses[0], (8, 10), (1, 2))
    )
    changed = replace(sweep, images=sweep.images * 0.5)
    with pytest.raises(ValueError, match="fingerprint"):
        _adapter(tmp_path / "leak", checkpoint_path=checkpoint).fit(changed)
    resumed = _adapter(
        tmp_path / "resume",
        resume_from=checkpoint,
        trainer={
            "_target_": "lightning.pytorch.Trainer",
            "accelerator": "cpu",
            "devices": 1,
            "max_epochs": 2,
            "max_steps": -1,
            "enable_progress_bar": False,
        },
    ).fit(sweep)
    stats = json.loads((tmp_path / "resume/fixture/training.json").read_text())
    assert stats["global_step"] == 8
    assert resumed.extras["checkpoint_sha256"] != result.extras["checkpoint_sha256"]
    root = tmp_path / "train/fixture"
    assert (root / "diagnostics/index.html").is_file()
    assert (root / "diagnostics/epoch_0000/frame_00.png").is_file()
    membership = json.loads((root / "membership.json").read_text())
    assert "reference_should_not_flow" not in str(membership)
    assert membership["fitting_frame_ids"] == training.frame_ids


@pytest.mark.parametrize("kwargs", [{"depth": 5}, {"depth": 1}, {"width": 0}, {"multires": -1}])
def test_invalid_upstream_network_shapes_are_rejected(kwargs):
    with pytest.raises(ValueError):
        StudioField(**kwargs)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_gpu_renderer_has_finite_parameter_gradients():
    module = StudioModule([8, 10], [1, 2], "fixture", depth=2, width=8).cuda()
    value = module(torch.eye(4, device="cuda")).square().mean()
    value.backward()
    assert all(torch.isfinite(p.grad).all() for p in module.parameters() if p.grad is not None)
