import numpy as np

from sonovision.data.synthetic import PHANTOM_LABELS, SweepSpec, generate_synthetic_case, make_sweep_poses
from sonovision.geometry.transforms import frame_pixel_centers_world, is_rigid, resample_plane


def test_synthetic_case_is_deterministic_and_valid(tiny_case, tiny_phantom_cfg, tiny_frame_cfg):
    sweeps = [
        SweepSpec(kind="linear", n_frames=12, extent_mm=48.0),
        SweepSpec(kind="linear", n_frames=12, extent_mm=48.0, azimuth_deg=90.0),
    ]
    again = generate_synthetic_case(tiny_phantom_cfg, sweeps, tiny_frame_cfg, seed=7, subject_id="tiny")
    assert np.array_equal(again.sweep.images, tiny_case.sweep.images)
    assert np.array_equal(again.label_volume.array, tiny_case.label_volume.array)
    sweep = tiny_case.sweep
    assert sweep.images.dtype == np.float32 and sweep.images.min() >= 0 and sweep.images.max() <= 1
    assert sweep.masks.dtype == np.uint8 and set(np.unique(sweep.masks)) <= {0, 1, 2, 3}
    assert sweep.labels == PHANTOM_LABELS and sweep.pose_source == "simulated"
    assert sweep.metadata["synthetic"] is True
    assert all(is_rigid(p) for p in sweep.poses)
    assert set(np.unique(tiny_case.label_volume.array)) == {0, 1, 2, 3}


def test_masks_match_label_volume_slices(tiny_case):
    sweep = tiny_case.sweep
    for i in (0, 5, 13):
        expected = resample_plane(
            tiny_case.label_volume, sweep.poses[i], sweep.frame_shape_hw, sweep.spacing_rc, mode="nearest"
        )
        assert np.array_equal(expected, sweep.masks[i])


def test_frames_cover_the_organ(tiny_case):
    organ_px = (tiny_case.sweep.masks == 1).sum(axis=(1, 2))
    assert organ_px.max() > 100
    assert (organ_px > 0).mean() > 0.5


def test_sweep_kinds_and_azimuth(tiny_frame_cfg, tiny_phantom_cfg):
    lin = make_sweep_poses(SweepSpec(kind="linear", n_frames=5, extent_mm=20.0), tiny_frame_cfg, tiny_phantom_cfg)
    assert lin.shape == (5, 4, 4)
    assert np.allclose(lin[1:, :3, 3] - lin[:-1, :3, 3], [0.0, 0.0, 5.0])
    fan = make_sweep_poses(SweepSpec(kind="fan", n_frames=5, angle_deg=40.0), tiny_frame_cfg, tiny_phantom_cfg)
    top_centers = [
        frame_pixel_centers_world(p, tiny_frame_cfg.shape_hw, tiny_frame_cfg.spacing_rc)[0].mean(axis=0) for p in fan
    ]
    assert np.allclose(top_centers, top_centers[0], atol=1e-6)  # fan pivots around the probe contact line
    rot = make_sweep_poses(SweepSpec(kind="linear", n_frames=1, azimuth_deg=90.0), tiny_frame_cfg, tiny_phantom_cfg)
    assert np.allclose(np.abs(rot[0, :3, 0]), [0.0, 0.0, 1.0])  # lateral axis now along world z
    assert np.allclose(rot[0, :3, 1], [0.0, 1.0, 0.0])  # depth axis unchanged
