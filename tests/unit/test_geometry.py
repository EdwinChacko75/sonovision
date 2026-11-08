import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from sonovision.data.preprocess import crop_sweep, resize_sweep, to_float01
from sonovision.data.types import SweepValidationError, Volume, VolumeGrid
from sonovision.geometry.torch_sampling import (
    frame_pixel_centers_world_torch,
    sample_volume_torch,
    se3_exp,
    so3_exp,
    world_to_normalized,
)
from sonovision.geometry.transforms import (
    compose,
    frame_corners_world,
    frame_pixel_centers_world,
    grid_from_sweep,
    invert_pose,
    is_rigid,
    make_pose,
    resample_plane,
    rotation_matrix,
    sample_volume_at_world_points,
)


def test_rotation_matrix_matches_scipy():
    for axis in ("x", "y", "z"):
        for angle in (0.0, 0.3, -1.2):
            ours = rotation_matrix(axis, angle)
            ref = Rotation.from_euler(axis, angle).as_matrix()
            assert np.allclose(ours, ref)
    axis_vec = np.array([1.0, 2.0, -0.5])
    ours = rotation_matrix(axis_vec, 0.7)
    ref = Rotation.from_rotvec(0.7 * axis_vec / np.linalg.norm(axis_vec)).as_matrix()
    assert np.allclose(ours, ref)


def test_pose_inverse_and_compose():
    pose = make_pose(rotation_matrix("z", 0.4) @ rotation_matrix("x", -0.2), np.array([1.0, -2.0, 3.0]))
    assert is_rigid(pose)
    assert np.allclose(compose(pose, invert_pose(pose)), np.eye(4))
    assert np.allclose(invert_pose(pose), np.linalg.inv(pose))
    assert not is_rigid(np.diag([2.0, 1.0, 1.0, 1.0]))


def test_frame_pixel_centers_follow_pose():
    pose = make_pose(rotation_matrix("y", np.pi / 2), np.array([10.0, 20.0, 30.0]))
    pts = frame_pixel_centers_world(pose, (3, 4), (2.0, 0.5))
    assert pts.shape == (3, 4, 3)
    assert np.allclose(pts[0, 0], [10.0, 20.0, 30.0])
    # lateral (column) axis of the frame maps to world -z after a +90 deg rotation about y
    assert np.allclose(pts[0, 1] - pts[0, 0], [0.0, 0.0, -0.5])
    # depth (row) axis maps to world +y
    assert np.allclose(pts[1, 0] - pts[0, 0], [0.0, 2.0, 0.0])
    corners = frame_corners_world(pose, (3, 4), (2.0, 0.5))
    assert corners.shape == (4, 3)


def test_resample_plane_recovers_axis_aligned_slice():
    grid = VolumeGrid(shape_zyx=(6, 7, 8), spacing_xyz=(1.0, 1.0, 1.0), origin_xyz=(0.0, 0.0, 0.0))
    arr = np.random.default_rng(1).random((6, 7, 8)).astype(np.float32)
    vol = Volume(arr, grid)
    pose = make_pose(np.eye(3), np.array([0.0, 0.0, 2.0]))  # plane z = 2
    sl = resample_plane(vol, pose, (7, 8), (1.0, 1.0))
    assert np.allclose(sl, arr[2])
    # nearest-neighbour on labels keeps integer dtype
    lab = Volume(arr.astype(np.uint8) * 0 + 3, grid, kind="label")
    sl_lab = resample_plane(lab, pose, (7, 8), (1.0, 1.0), mode="nearest")
    assert sl_lab.dtype == np.uint8 and np.all(sl_lab == 3)
    # outside the grid -> fill value
    far = make_pose(np.eye(3), np.array([0.0, 0.0, 100.0]))
    assert np.all(resample_plane(vol, far, (7, 8), (1.0, 1.0), fill_value=-1.0) == -1.0)


def test_sample_points_matches_torch_sampling():
    grid = VolumeGrid(shape_zyx=(5, 6, 7), spacing_xyz=(0.5, 1.0, 1.5), origin_xyz=(-1.0, 2.0, 0.5))
    arr = np.random.default_rng(2).random((5, 6, 7)).astype(np.float32)
    vol = Volume(arr, grid)
    pts = grid.index_to_world(np.random.default_rng(3).uniform([0, 0, 0], [6, 5, 4], size=(50, 3)))
    ref = sample_volume_at_world_points(vol, pts, mode="linear")
    ours = sample_volume_torch(torch.from_numpy(arr), grid, torch.from_numpy(pts).float())
    assert np.allclose(ours.numpy(), ref, atol=1e-5)
    norm = world_to_normalized(torch.from_numpy(grid.index_to_world(np.array([[0, 0, 0], [6, 5, 4]]))).float(), grid)
    assert torch.allclose(norm, torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]))


def test_torch_frame_centers_match_numpy():
    poses = np.stack(
        [make_pose(rotation_matrix("x", 0.3), [1.0, 2.0, 3.0]), make_pose(rotation_matrix("z", -0.7), [0.0, 0.0, 1.0])]
    )
    ref = np.stack([frame_pixel_centers_world(p, (4, 5), (0.5, 0.25)) for p in poses])
    ours = frame_pixel_centers_world_torch(torch.from_numpy(poses), (4, 5), (0.5, 0.25))
    assert np.allclose(ours.numpy(), ref)


def test_so3_se3_exp_against_scipy():
    w = torch.tensor([[0.0, 0.0, 0.0], [0.2, -0.4, 0.9], [1e-9, 0.0, 0.0]], dtype=torch.float64)
    rot = so3_exp(w)
    for i in range(3):
        assert np.allclose(rot[i].numpy(), Rotation.from_rotvec(w[i].numpy()).as_matrix(), atol=1e-9)
    xi = torch.tensor([[0.1, 0.2, 0.3, 0.0, 0.0, 0.0], [1.0, -2.0, 0.5, 0.3, 0.1, -0.2]], dtype=torch.float64)
    T = se3_exp(xi)
    assert np.allclose(T[0, :3, 3].numpy(), [0.1, 0.2, 0.3]) and np.allclose(T[0, :3, :3].numpy(), np.eye(3))
    # SE(3) exp via matrix exponential of the twist matrix
    from scipy.linalg import expm

    v, ww = xi[1, :3].numpy(), xi[1, 3:].numpy()
    twist = np.zeros((4, 4))
    twist[:3, :3] = np.array([[0, -ww[2], ww[1]], [ww[2], 0, -ww[0]], [-ww[1], ww[0], 0]])
    twist[:3, 3] = v
    assert np.allclose(T[1].numpy(), expm(twist), atol=1e-9)
    assert is_rigid(T[1].numpy(), atol=1e-9)


def test_crop_and_resize_preserve_world_geometry(tiny_case):
    sweep = tiny_case.sweep
    cropped = crop_sweep(sweep, 5, 30, 4, 40)
    assert cropped.frame_shape_hw == (25, 36) and cropped.masks.shape == (len(sweep), 25, 36)
    orig = frame_pixel_centers_world(sweep.poses[3], sweep.frame_shape_hw, sweep.spacing_rc)
    new = frame_pixel_centers_world(cropped.poses[3], cropped.frame_shape_hw, cropped.spacing_rc)
    assert np.allclose(new, orig[5:30, 4:40])
    resized = resize_sweep(sweep, (20, 24))
    assert resized.frame_shape_hw == (20, 24) and np.allclose(resized.spacing_rc, (3.2, 3.2))
    # outer edges fixed: corner (-0.5,-0.5) in pixel units maps to the same world point
    c_orig = frame_corners_world(sweep.poses[0], sweep.frame_shape_hw, sweep.spacing_rc)
    c_new = frame_corners_world(resized.poses[0], resized.frame_shape_hw, resized.spacing_rc)
    assert np.allclose(c_orig, c_new)
    assert resized.images.min() >= 0 and resized.images.max() <= 1
    with pytest.raises(ValueError):
        crop_sweep(sweep, 0, 100, 0, 10)


def test_grid_from_sweep_encloses_all_frames(tiny_case):
    sweep = tiny_case.sweep
    grid = grid_from_sweep(sweep, (1.6, 1.6, 1.6), margin_mm=0.0)
    lo = grid.corners_world().min(axis=0)
    hi = grid.corners_world().max(axis=0)
    for pose in sweep.poses:
        corners = frame_corners_world(pose, sweep.frame_shape_hw, sweep.spacing_rc)
        assert np.all(corners >= lo - 1e-6) and np.all(corners <= hi + 1e-6)


def test_to_float01_dtypes():
    assert np.allclose(to_float01(np.array([[0, 255]], np.uint8)), [[0.0, 1.0]])
    assert to_float01(np.array([[0, 65535]], np.uint16)).max() == 1.0
    out = to_float01(np.array([[[-5.0, 5.0]], [[0.0, 10.0]]]), method="minmax", per_frame=True)
    assert np.allclose(out[:, 0, 0], 0.0) and np.allclose(out[:, 0, 1], 1.0)
    with pytest.raises(SweepValidationError):
        to_float01(np.array([[np.nan, 1.0]]))
