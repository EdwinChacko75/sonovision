"""Analytic physical-space tests for the conventional compounding baseline."""

import numpy as np
import pytest
from hydra.utils import instantiate
from omegaconf import OmegaConf

from sonovision.data.synthetic import FrameSimConfig, PhantomConfig, SweepSpec, generate_synthetic_case
from sonovision.data.types import Sweep, VolumeGrid
from sonovision.geometry.transforms import make_pose, resample_plane, rotation_matrix, sample_volume_at_world_points
from sonovision.recon.base import IntegrationStatus
from sonovision.recon.compounding import CompoundingReconstructor


def _sweep(images, poses=None, spacing_rc=(1.0, 1.0)):
    images = np.asarray(images, dtype=np.float32)
    if poses is None:
        poses = np.repeat(np.eye(4)[None], len(images), axis=0)
    return Sweep(images, poses, spacing_rc, "analytic", pose_source="simulated")


def test_exact_single_plane_nearest():
    image = np.arange(12, dtype=np.float32).reshape(3, 4) / 12
    sweep = _sweep(image[None])
    grid = VolumeGrid((1, 3, 4), (1, 1, 1))
    result = CompoundingReconstructor(method="nearest", hole_fill_radius_vox=0).fit(sweep, grid)
    np.testing.assert_array_equal(result.volume.array[0], image)
    np.testing.assert_array_equal(result.extras["weights"], 1)
    assert result.volume.grid is grid
    assert result.extras["coverage_fraction"] == 1.0
    assert not result.extras["filled_mask"].any()
    assert result.fit_seconds > 0
    assert result.method.status == IntegrationStatus.SIMPLIFIED
    assert result.pose_source == "simulated"
    np.testing.assert_array_equal(result.poses, sweep.poses)


@pytest.mark.parametrize("method", ["nearest", "distance_weighted", "gaussian"])
def test_overlapping_frames_average_and_ignore_masks(method):
    sweep = _sweep([[[0.2]], [[0.8]]])
    sweep.masks = np.ones_like(sweep.images, dtype=np.uint8)
    result = CompoundingReconstructor(method=method, hole_fill_radius_vox=0).fit(
        sweep, VolumeGrid((1, 1, 1), (1, 1, 1))
    )
    assert result.volume.array.item() == pytest.approx(0.5)
    assert result.extras["weights"].item() > 0
    sweep.masks[:] = 0
    other = CompoundingReconstructor(method=method, hole_fill_radius_vox=0).fit(sweep, result.volume.grid)
    np.testing.assert_array_equal(other.volume.array, result.volume.array)


@pytest.mark.parametrize("method", ["nearest", "distance_weighted", "gaussian"])
def test_out_of_grid_points_do_not_wrap_indices(method):
    sweep = _sweep([[[1]], [[0.3]], [[1]]])
    sweep.poses[:, 0, 3] = [-100, 0, 100]
    result = CompoundingReconstructor(method=method, hole_fill_radius_vox=0).fit(
        sweep, VolumeGrid((1, 1, 2), (1, 1, 1))
    )
    assert result.volume.array[0, 0, 0] == pytest.approx(0.3)
    assert result.volume.array.max() <= 0.3 + 1e-6
    assert np.isfinite(result.volume.array).all()


@pytest.mark.parametrize("method", ["nearest", "distance_weighted", "gaussian"])
def test_rotated_anisotropic_grid_matches_world_geometry(method):
    direction = rotation_matrix("z", 0.47) @ rotation_matrix("y", -0.3)
    grid = VolumeGrid((1, 2, 3), (2, 3, 4), (11, -7, 2), direction)
    image = np.asarray([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], np.float32)
    pose = make_pose(direction, np.asarray(grid.origin_xyz))
    sweep = _sweep(image[None], pose[None], spacing_rc=(3, 2))
    result = CompoundingReconstructor(method=method, kernel_radius_mm=0.9, hole_fill_radius_vox=0).fit(sweep, grid)
    np.testing.assert_allclose(result.volume.array[0], image, atol=1e-6)
    np.testing.assert_array_equal(result.extras["coverage_mask"], True)


@pytest.mark.parametrize("method", ["distance_weighted", "gaussian"])
def test_kernel_has_physical_spherical_support_and_declared_weights(method):
    grid = VolumeGrid((3, 3, 3), (1, 2, 3), (-1, -2, -3))
    result = CompoundingReconstructor(
        method=method, kernel_radius_mm=2.1, gaussian_sigma_mm=1, hole_fill_radius_vox=0
    ).fit(_sweep([[[0.7]]]), grid)
    weights = result.extras["weights"]
    assert weights[1, 1, 1] > weights[1, 1, 2] > weights[1, 2, 1] > 0
    assert weights[2, 1, 1] == 0  # 3 mm away, despite being just one z voxel away
    assert weights[1, 2, 2] == 0  # sqrt(5) mm exceeds radius
    if method == "gaussian":
        assert weights[1, 1, 2] == pytest.approx(np.exp(-0.5))
        assert weights[1, 2, 1] == pytest.approx(np.exp(-2))
    else:
        assert weights[1, 1, 1] == pytest.approx(1000)
        assert weights[1, 1, 2] == pytest.approx(1)
        assert weights[1, 2, 1] == pytest.approx(0.5)
    np.testing.assert_allclose(result.volume.array[weights > 0], 0.7)
    np.testing.assert_array_equal(result.volume.array[weights == 0], 0)


def test_kernel_weights_normalize_unequal_distances():
    sweep = _sweep([[[0]], [[1]]])
    sweep.poses[:, 0, 3] = [0.25, 0.75]
    result = CompoundingReconstructor(method="distance_weighted", hole_fill_radius_vox=0).fit(
        sweep, VolumeGrid((1, 1, 1), (1, 1, 1))
    )
    assert result.volume.array.item() == pytest.approx(0.25)
    assert result.extras["weights"].item() == pytest.approx(4 + 4 / 3)


def test_hole_filling_keeps_observed_weights_and_tracks_new_support():
    grid = VolumeGrid((1, 1, 7), (1, 1, 1))
    sweep = _sweep([[[0.6]]])
    sweep.poses[0, 0, 3] = 3
    model = CompoundingReconstructor(method="nearest", hole_fill_radius_vox=1, hole_fill_passes=2)
    result = model.fit(sweep, grid)
    np.testing.assert_array_equal(
        result.extras["coverage_mask"].ravel(), [False, False, False, True, False, False, False]
    )
    np.testing.assert_array_equal(result.extras["filled_mask"].ravel(), [False, True, True, False, True, True, False])
    np.testing.assert_allclose(result.volume.array.ravel(), [0, 0.6, 0.6, 0.6, 0.6, 0.6, 0])
    assert result.extras["weights"].sum() == 1
    assert result.extras["coverage_fraction"] == pytest.approx(1 / 7)
    assert result.extras["filled_fraction"] == pytest.approx(4 / 7)
    assert result.extras["filled_coverage_fraction"] == pytest.approx(5 / 7)
    assert not np.any(result.extras["filled_mask"] & result.extras["coverage_mask"])


def test_zero_observations_remain_empty_even_with_filling():
    sweep = _sweep([[[1]]])
    sweep.poses[0, :3, 3] = 100
    result = CompoundingReconstructor().fit(sweep, VolumeGrid((2, 2, 2), (1, 1, 1)))
    assert result.extras["coverage_fraction"] == 0
    assert result.extras["filled_coverage_fraction"] == 0
    np.testing.assert_array_equal(result.volume.array, 0)


def test_chunking_is_equivalent_for_duplicate_voxel_contributions():
    sweep = _sweep(np.linspace(0, 1, 60, dtype=np.float32).reshape(3, 4, 5), spacing_rc=(0.2, 0.2))
    grid = VolumeGrid((3, 3, 3), (1, 1, 1))
    a = CompoundingReconstructor(chunk_size=2).fit(sweep, grid)
    b = CompoundingReconstructor(chunk_size=1000).fit(sweep, grid)
    np.testing.assert_allclose(a.volume.array, b.volume.array)
    np.testing.assert_allclose(a.extras["weights"], b.extras["weights"])


def test_synthetic_reconstruction_preserves_covered_echogenicity():
    # No view degradation: quality measures only the geometric reconstruction baseline.
    case = generate_synthetic_case(
        PhantomConfig(shape_zyx=(24, 24, 24), organ_radii_mm=(8, 7, 8)),
        [SweepSpec(n_frames=24, extent_mm=23)],
        FrameSimConfig(
            shape_hw=(24, 24),
            spacing_rc=(1, 1),
            attenuation_per_mm=0,
            view_dependent_interface=0,
            psf_sigma_rc_px=(0, 0),
            speckle_shape=0,
            noise_std=0,
        ),
        seed=7,
    )
    # Explicitly derived only from training sweep geometry, never the reference.
    model = CompoundingReconstructor(method="distance_weighted", hole_fill_radius_vox=0)
    result = model.fit(case.sweep)
    rendered = np.stack(
        [
            resample_plane(result.volume, pose, case.sweep.frame_shape_hw, case.sweep.spacing_rc)
            for pose in case.sweep.poses
        ]
    )
    assert np.mean(np.abs(rendered - case.sweep.images)) < 0.06
    assert np.corrcoef(rendered.ravel(), case.sweep.images.ravel())[0, 1] > 0.9


def test_nearest_half_voxel_edges_and_rounding():
    grid = VolumeGrid((1, 1, 3), (1, 1, 1))
    sweep = _sweep([[[0.1]], [[0.3]], [[0.9]], [[1.0]]])
    sweep.poses[:, 0, 3] = [-0.5, 0.5, 2.49, 2.5]
    result = CompoundingReconstructor(method="nearest", hole_fill_radius_vox=0).fit(sweep, grid)
    np.testing.assert_allclose(result.volume.array.ravel(), [0.1, 0.3, 0.9])
    np.testing.assert_array_equal(result.extras["weights"], 1)


@pytest.mark.parametrize("method", ["distance_weighted", "gaussian"])
def test_kernel_can_overlap_grid_from_outside(method):
    sweep = _sweep([[[0.7]]])
    sweep.poses[0, 0, 3] = -0.75
    result = CompoundingReconstructor(method=method, kernel_radius_mm=1, hole_fill_radius_vox=0).fit(
        sweep, VolumeGrid((1, 1, 3), (1, 1, 1))
    )
    np.testing.assert_allclose(result.volume.array.ravel(), [0.7, 0, 0])
    assert result.extras["weights"][0, 0, 0] > 0


def test_realistic_synthetic_quality_on_observed_reference_support(tiny_case):
    # Reference is consumed after fit only; the reconstruction grid comes solely from frames.
    result = CompoundingReconstructor(grid_spacing_xyz=(1.6, 1.6, 1.6), hole_fill_radius_vox=0).fit(tiny_case.sweep)
    world = result.volume.grid.voxel_centers_world()
    truth = sample_volume_at_world_points(tiny_case.intensity_volume, world)
    indices = tiny_case.intensity_volume.grid.world_to_index(world)
    inside = np.all((indices >= 0) & (indices <= np.asarray(tiny_case.intensity_volume.grid.shape_xyz) - 1), axis=-1)
    support = result.extras["coverage_mask"] & inside
    assert support.sum() > 1000
    assert np.abs(result.volume.array[support] - truth[support]).mean() < 0.1
    assert np.corrcoef(result.volume.array[support], truth[support])[0, 1] > 0.7


def test_hydra_instantiation_uses_existing_configuration():
    model = instantiate(OmegaConf.load("configs/recon/compounding.yaml"))
    result = model.fit(_sweep([[[0.5]]]))
    assert result.volume.array.max() == pytest.approx(0.5)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "invalid"},
        {"kernel_radius_mm": 0},
        {"kernel_radius_mm": np.nan},
        {"gaussian_sigma_mm": -1},
        {"distance_epsilon_mm": 0},
        {"hole_fill_radius_vox": -1},
        {"hole_fill_passes": 1.5},
        {"chunk_size": 0},
    ],
)
def test_invalid_parameters_rejected(kwargs):
    with pytest.raises(ValueError):
        CompoundingReconstructor(**kwargs)


def test_grid_spacing_cap_follows_pixel_size(small_case):
    sweep = small_case.sweep
    capped = CompoundingReconstructor(grid_spacing_cap_mm=1.0).default_grid(sweep)
    expected = min(1.0, float(min(sweep.spacing_rc)))
    assert capped.spacing_xyz == pytest.approx((expected, expected, expected))
    assert CompoundingReconstructor(grid_spacing_cap_mm=0.01).default_grid(sweep).spacing_xyz == pytest.approx(
        (0.01,) * 3
    )
    assert CompoundingReconstructor().default_grid(sweep).spacing_xyz == (1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        CompoundingReconstructor(grid_spacing_cap_mm=0)
