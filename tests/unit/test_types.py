import numpy as np
import pytest

from sonovision.data.types import Sweep, SweepValidationError, Volume, VolumeGrid


def _identity_poses(n: int) -> np.ndarray:
    return np.repeat(np.eye(4)[None], n, axis=0)


def test_volume_grid_index_world_roundtrip():
    grid = VolumeGrid(shape_zyx=(4, 5, 6), spacing_xyz=(0.5, 1.0, 2.0), origin_xyz=(-1.0, 2.0, 3.0))
    ijk = np.array([[0, 0, 0], [5, 4, 3], [1.5, 2.5, 0.25]])
    world = grid.index_to_world(ijk)
    assert np.allclose(world[0], [-1.0, 2.0, 3.0])
    assert np.allclose(world[1], [-1.0 + 5 * 0.5, 2.0 + 4 * 1.0, 3.0 + 3 * 2.0])
    assert np.allclose(grid.world_to_index(world), ijk)
    assert grid.shape_xyz == (6, 5, 4)
    assert grid.spacing_zyx == (2.0, 1.0, 0.5)


def test_volume_grid_rotated_direction():
    rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)  # 90 deg about z
    grid = VolumeGrid(shape_zyx=(2, 3, 4), spacing_xyz=(1, 1, 1), origin_xyz=(0, 0, 0), direction=rot)
    world = grid.index_to_world(np.array([1.0, 0.0, 0.0]))
    assert np.allclose(world, [0.0, 1.0, 0.0])
    assert np.allclose(grid.world_to_index(world), [1.0, 0.0, 0.0])


def test_volume_grid_from_bounds_covers_box():
    grid = VolumeGrid.from_bounds(np.array([0.0, 0.0, 0.0]), np.array([10.0, 5.0, 2.5]), (1.0, 1.0, 1.0), margin_mm=1.0)
    corners = grid.corners_world()
    assert corners.min(axis=0).max() <= -1.0 + 1e-9
    assert np.all(corners.max(axis=0) >= [11.0, 6.0, 3.5])


def test_volume_grid_rejects_bad_direction():
    with pytest.raises(SweepValidationError):
        VolumeGrid(shape_zyx=(2, 2, 2), spacing_xyz=(1, 1, 1), direction=np.ones((3, 3)))
    with pytest.raises(SweepValidationError):
        VolumeGrid(shape_zyx=(2, 2, 0), spacing_xyz=(1, 1, 1))


def test_volume_grid_sitk_roundtrip():
    sitk = pytest.importorskip("SimpleITK")
    grid = VolumeGrid(shape_zyx=(3, 4, 5), spacing_xyz=(0.7, 0.8, 0.9), origin_xyz=(1.0, -2.0, 3.0))
    img = sitk.Image(5, 4, 3, sitk.sitkFloat32)
    params = grid.to_sitk_params()
    img.SetOrigin(params["origin"])
    img.SetSpacing(params["spacing"])
    img.SetDirection(params["direction"])
    phys = img.TransformIndexToPhysicalPoint((2, 1, 0))
    assert np.allclose(phys, grid.index_to_world(np.array([2.0, 1.0, 0.0])))
    arr = sitk.GetArrayFromImage(img)
    assert arr.shape == grid.shape_zyx


def test_volume_validation():
    grid = VolumeGrid(shape_zyx=(2, 3, 4), spacing_xyz=(1, 1, 1))
    Volume(np.zeros((2, 3, 4), np.float32), grid)
    with pytest.raises(SweepValidationError):
        Volume(np.zeros((2, 3, 5), np.float32), grid)
    with pytest.raises(SweepValidationError):
        Volume(np.zeros((2, 3, 4), np.float32), grid, kind="label")
    with pytest.raises(SweepValidationError):
        Volume(np.full((2, 3, 4), np.nan, np.float32), grid)
    lab = Volume(np.ones((2, 3, 4), np.uint8), grid, kind="label", labels={1: "organ"})
    assert lab.kind == "label"
    with pytest.raises(SweepValidationError):
        Volume(np.full((2, 3, 4), 7, np.uint8), grid, kind="label", labels={1: "organ"})


def test_sweep_validation_messages():
    imgs = np.random.default_rng(0).random((3, 8, 9)).astype(np.float32)
    sweep = Sweep(images=imgs, poses=_identity_poses(3), spacing_rc=(0.5, 0.5), subject_id="s")
    assert len(sweep) == 3 and sweep.frame_shape_hw == (8, 9)
    assert sweep.frame_ids == ["0000", "0001", "0002"]
    with pytest.raises(SweepValidationError, match="\\[0, 1\\]"):
        Sweep(images=imgs * 300, poses=_identity_poses(3), spacing_rc=(0.5, 0.5), subject_id="s")
    with pytest.raises(SweepValidationError, match="orthonormal"):
        bad = _identity_poses(3)
        bad[1, 0, 0] = 2.0
        Sweep(images=imgs, poses=bad, spacing_rc=(0.5, 0.5), subject_id="s")
    with pytest.raises(SweepValidationError, match="reflections"):
        bad = _identity_poses(3)
        bad[2, 0, 0] = -1.0
        Sweep(images=imgs, poses=bad, spacing_rc=(0.5, 0.5), subject_id="s")
    with pytest.raises(SweepValidationError, match="floating"):
        Sweep(images=(imgs * 255).astype(np.uint8), poses=_identity_poses(3), spacing_rc=(0.5, 0.5), subject_id="s")
    with pytest.raises(SweepValidationError, match="masks"):
        Sweep(
            images=imgs,
            poses=_identity_poses(3),
            spacing_rc=(0.5, 0.5),
            subject_id="s",
            masks=np.zeros((3, 8, 8), np.uint8),
        )
    with pytest.raises(SweepValidationError):
        Sweep(images=imgs, poses=_identity_poses(3), spacing_rc=(0.5, 0.5), subject_id="")


def test_sweep_subset_and_with_poses():
    imgs = np.zeros((4, 5, 6), np.float32)
    sweep = Sweep(
        images=imgs,
        poses=_identity_poses(4),
        spacing_rc=(1, 1),
        subject_id="s",
        sweep_ids=["a", "a", "b", "b"],
        masks=np.zeros((4, 5, 6), np.uint8),
    )
    sub = sweep.subset([3, 1])
    assert sub.frame_ids == ["0003", "0001"] and sub.sweep_ids == ["b", "a"] and sub.masks.shape == (2, 5, 6)
    new = sweep.with_poses(_identity_poses(4), "estimated")
    assert new.pose_source == "estimated" and sweep.pose_source == "unknown"
