"""Adapted ImplicitVol components, physical-coordinate normalisation and real Lightning optimisation."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from sonovision.data.datasets.base import SweepCase
from sonovision.data.types import Sweep
from sonovision.geometry.transforms import frame_pixel_centers_world, grid_from_sweep, make_pose, rotation_matrix
from sonovision.pipeline import run_case
from sonovision.recon.base import IntegrationStatus
from sonovision.recon.cache import cache_key
from sonovision.recon.implicitvol import ImplicitVolReconstructor, coordinate_frame
from sonovision.recon.implicitvol_core import (
    ImplicitVolField,
    PoseRefinement,
    encode_position,
    encoded_dims,
    euler_to_rotation,
    frame_points_mm,
    ssim,
)
from sonovision.training.implicitvol_module import ImplicitVolModule


def _sweep(n: int = 8):
    rng = np.random.default_rng(0)
    poses = np.stack([make_pose(rotation_matrix("y", 0.3), [7, -4, 2.0 * i]) for i in range(n)])
    images = rng.random((n, 8, 10), dtype=np.float32)
    return Sweep(images, poses, (1, 2), "fixture", pose_source="simulated", metadata={"synthetic": True})


def _adapter(tmp_path, **model):
    return ImplicitVolReconstructor(
        tmp_path,
        model={"levels": 2, "width": 8, "learning_rate": 0.01, **model},
        steps_per_epoch=4,
        validation_fraction=0.25,
        device="cpu",
        grid_spacing_xyz=(2, 2, 2),
    )


def test_encoding_matches_upstream_layout_and_dims():
    points = torch.tensor([[0.1, -0.2, 0.3]])
    encoded = encode_position(points, levels=3)
    assert encoded.shape == (1, encoded_dims(3)) == (1, 21)
    torch.testing.assert_close(encoded[0, :3], points[0])
    torch.testing.assert_close(encoded[0, 3:6], torch.sin(points[0]))
    torch.testing.assert_close(encoded[0, 15:18], torch.sin(4 * points[0]))


def test_euler_rotation_is_upstream_z_y_x_order_and_rigid():
    theta = torch.tensor([0.3, -0.4, 0.5])
    expected = rotation_matrix("z", 0.5) @ rotation_matrix("y", -0.4) @ rotation_matrix("x", 0.3)
    rotation = euler_to_rotation(theta)
    np.testing.assert_allclose(rotation.numpy(), expected, atol=1e-6)
    batched = euler_to_rotation(torch.stack([theta, torch.zeros(3)]))
    np.testing.assert_allclose(batched[1].numpy(), np.eye(3), atol=1e-7)


def test_pose_refinement_starts_at_identity_and_moves_in_frame_coordinates():
    refinement = PoseRefinement(3)
    known = torch.tensor(make_pose(rotation_matrix("x", 0.7), [1, 2, 3]), dtype=torch.float32)
    torch.testing.assert_close(refinement(torch.tensor(1), known), known)
    with torch.no_grad():
        refinement.translation[1] = torch.tensor([0.0, 0.0, 5.0])  # along the plane normal
    moved = refinement(torch.tensor(1), known)
    expected = known[:3, 3] + 5 * known[:3, 2]
    torch.testing.assert_close(moved[:3, 3], expected)
    torch.testing.assert_close(moved[:3, :3], known[:3, :3])


def test_frame_points_match_team_pixel_geometry_and_normalisation_spans_unit_box():
    sweep = _sweep()
    points = frame_points_mm(torch.from_numpy(sweep.poses[2]).float(), sweep.frame_shape_hw, sweep.spacing_rc)
    expected = frame_pixel_centers_world(sweep.poses[2], sweep.frame_shape_hw, sweep.spacing_rc)
    np.testing.assert_allclose(points.numpy(), expected, atol=1e-5)
    centre, scale = coordinate_frame(sweep)
    pixels = [frame_pixel_centers_world(p, sweep.frame_shape_hw, sweep.spacing_rc).reshape(-1, 3) for p in sweep.poses]
    normalised = (np.concatenate(pixels) - centre) / scale
    assert np.abs(normalised).max() <= 1.0 and np.abs(normalised).max() > 0.8


def test_field_shapes_and_ssim_properties():
    field = ImplicitVolField(levels=2, width=8)
    assert field(torch.zeros(5, 3)).shape == (5,)
    image = torch.rand(12, 14)
    torch.testing.assert_close(ssim(image, image), torch.tensor(1.0), atol=1e-5, rtol=0)
    assert ssim(image, 1 - image) < ssim(image, image)
    with pytest.raises(ValueError):
        ssim(image, image[:6])


def test_module_rejects_invalid_hyperparameters():
    with pytest.raises(ValueError):
        ImplicitVolModule([8, 10], [1, 2], "d", [0, 0, 0], 10.0, 4, loss="l1")
    with pytest.raises(ValueError):
        ImplicitVolModule([8, 10], [1, 2], "d", [0, 0, 0], 0.0, 4)
    with pytest.raises(ValueError):
        ImplicitVolModule([8, 10], [1, 2], "d", [0, 0, 0], 10.0, 4, source_revision="other")


def test_actual_optimisation_native_rendering_checkpoint_and_leakage_guard(tmp_path):
    sweep = _sweep()
    adapter = _adapter(tmp_path / "fit")
    training, validation = adapter._partition(sweep)
    assert set(training.frame_ids).isdisjoint(validation.frame_ids)
    assert adapter.default_grid(sweep).same_geometry(grid_from_sweep(training, (2, 2, 2), margin_mm=2))
    result = adapter.fit(sweep)
    assert result.method.status == IntegrationStatus.ADAPTED and result.render_mode == "model"
    assert not adapter.supports_pose_estimation and result.pose_source == "simulated"
    np.testing.assert_array_equal(result.poses, sweep.poses)
    assert result.volume.array.shape == result.volume.grid.shape_zyx
    assert result.volume.array.min() >= 0 and result.volume.array.max() <= 1
    rendered = result.render_plane(sweep.poses[0], sweep.frame_shape_hw, sweep.spacing_rc)
    assert rendered.shape == sweep.frame_shape_hw and np.isfinite(rendered).all()
    membership = json.loads((tmp_path / "fit" / "fixture" / "membership.json").read_text())
    assert membership["fitting_frame_ids"] == training.frame_ids
    assert membership["source_revision"] == result.extras["source_revision"]
    assert "reference_should_not_flow" not in json.dumps(membership)
    # Inference from the checkpoint reproduces the renderer; a changed input is refused.
    reload = _adapter(tmp_path / "reload")
    reload.checkpoint_path = result.extras["checkpoint_path"]
    again = reload.fit(sweep)
    assert again.extras["render_device"] == result.extras["render_device"] == "cpu"
    assert again.extras["checkpoint_sha256"] == result.extras["checkpoint_sha256"]
    plane = (sweep.poses[1], sweep.frame_shape_hw, sweep.spacing_rc)
    np.testing.assert_allclose(again.render_plane(*plane), result.render_plane(*plane), atol=1e-6)
    # A checkpoint render is cacheable; the key binds the renderer revision and the membership guard.
    params = reload.cache_params()
    assert params is not None and params["source_revision"] == result.extras["source_revision"]
    key = cache_key(reload, sweep)
    reload.validation_seed = 2
    assert key is not None and cache_key(reload, sweep).key != key.key  # type: ignore[union-attr]
    reload.validation_seed = 1
    with pytest.raises(ValueError, match="fingerprint"):
        reload.fit(replace(sweep, images=sweep.images * 0.5))


def test_pose_refinement_changes_fitting_poses_only_and_reports_estimated_source(tmp_path):
    sweep = _sweep()
    adapter = _adapter(tmp_path / "refine", refine_poses=True, pose_learning_rate=0.05)
    assert adapter.supports_pose_estimation
    training, validation = adapter._partition(sweep)
    result = adapter.fit(sweep)
    assert result.pose_source == "estimated"
    fitting = [sweep.frame_ids.index(f) for f in training.frame_ids]
    held = [sweep.frame_ids.index(f) for f in validation.frame_ids]
    np.testing.assert_array_equal(result.poses[held], sweep.poses[held])
    assert np.abs(result.poses[fitting] - sweep.poses[fitting]).max() > 0
    assert result.extras["max_pose_translation_delta_mm"] > 0
    for pose in result.poses:
        np.testing.assert_allclose(pose[:3, :3] @ pose[:3, :3].T, np.eye(3), atol=1e-5)


def test_checkpoint_inference_keeps_learned_refinement_when_model_overrides_are_omitted(tmp_path):
    sweep = _sweep()
    trained = _adapter(tmp_path / "fit", refine_poses=True, pose_learning_rate=0.05).fit(sweep)
    reload = ImplicitVolReconstructor(
        tmp_path / "reload",
        validation_fraction=0.25,
        checkpoint_path=trained.extras["checkpoint_path"],
        device="cpu",
        grid_spacing_xyz=(2, 2, 2),
    )
    assert reload.model == {}  # the checkpoint, not the caller, says whether poses were refined
    result = reload.fit(sweep)
    assert result.pose_source == "estimated" and result.extras["pose_refinement"] is True
    np.testing.assert_allclose(result.poses, trained.poses, atol=1e-6)
    assert np.abs(result.poses - sweep.poses).max() > 0
    assert result.extras["max_pose_translation_delta_mm"] == pytest.approx(
        trained.extras["max_pose_translation_delta_mm"], abs=1e-6
    )
    membership = json.loads((tmp_path / "reload" / "fixture" / "membership.json").read_text())
    assert membership["pose_refinement"] is True


def test_refinement_maps_acquisition_local_frame_ids_by_position(tmp_path):
    sweep = replace(_sweep(), frame_ids=["0", "1", "2", "3"] * 2, sweep_ids=["A"] * 4 + ["B"] * 4)
    adapter = _adapter(tmp_path, refine_poses=True, pose_learning_rate=0.05)
    training, validation = adapter._partition(sweep)
    result = adapter.fit(sweep)
    trained = ImplicitVolModule.load_from_checkpoint(result.extras["checkpoint_path"], weights_only=True)
    fitting = np.rint(training.poses[:, 2, 3] / 2).astype(int)
    held = np.rint(validation.poses[:, 2, 3] / 2).astype(int)
    np.testing.assert_array_equal(training.metadata["source_frame_indices"], fitting)
    np.testing.assert_allclose(result.poses[fitting], trained.refined_poses(training.poses), atol=1e-6)
    np.testing.assert_array_equal(result.poses[held], sweep.poses[held])
    assert np.abs(result.poses[fitting] - sweep.poses[fitting]).max() > 0


def test_pipeline_scores_optimised_and_internal_validation_planes_separately(tmp_path):
    # Frame ids repeat between the two acquisition sweeps, so only positions identify the held-out planes.
    sweep = replace(_sweep(), frame_ids=["0", "1", "2", "3"] * 2, sweep_ids=["A"] * 4 + ["B"] * 4)
    adapter = _adapter(tmp_path / "fit")
    result = run_case(
        SweepCase(sweep),
        adapter,
        None,
        tmp_path / "run",
        withheld_fraction=0.0,
        evaluation={"reconstruction": {"fitting_planes": True}},
    )
    training, validation = adapter._partition(sweep)
    held = result.reconstruction.extras["validation_frame_indices"]
    assert len(held) == len(validation) == 2
    assert sorted(held + training.metadata["source_frame_indices"]) == list(range(8))
    metrics = {m.name: m for m in result.report.metrics}
    per_frame = [metrics[f"fitting/{i:04d}_{sweep.frame_ids[i]}/psnr"].value for i in range(8)]
    optimised = [value for i, value in enumerate(per_frame) if i not in held]
    assert metrics["fitting_psnr"].value == pytest.approx(np.mean(per_frame))  # unchanged: every fitted frame
    assert metrics["fitting_optimised_psnr"].value == pytest.approx(np.mean(optimised))
    assert metrics["fitting_validation_psnr"].value == pytest.approx(np.mean([per_frame[i] for i in held]))
    assert metrics["fitting_optimised_psnr_defined_count"].value == 6
    assert metrics["fitting_validation_ssim_defined_count"].value == 2
    assert metrics["fitting_optimised_ssim"].defined and metrics["fitting_validation_ssim"].defined
