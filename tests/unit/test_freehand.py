"""Hand-held acquisition model: trajectories, tracking error, probe side, TRUSTED freehand adapter."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from sonovision.data import freehand
from sonovision.data.datasets.trusted import TrustedFreehandDataset, TrustedKidneyDataset
from sonovision.data.freehand import FreehandSpec, PoseErrorSpec
from sonovision.data.reslice import FrameSpec, reslice_sweep
from sonovision.data.synthetic import SweepSpec
from sonovision.eval.realism import frame_centres, pass_index, principal_progress, trajectory_stats
from sonovision.geometry.transforms import resample_plane
from sonovision.pipeline import run_case
from sonovision.recon.compounding import CompoundingReconstructor

SHAPE, SPACING = (24, 20), (1.0, 1.0)


def _trajectory(seed=0, **spec):
    return freehand.freehand_trajectory(
        FreehandSpec(**{"extent_mm": 40.0, "n_passes": 3, **spec}),
        SHAPE,
        SPACING,
        np.array([0.0, -30.0, 0.0]),
        np.random.default_rng(seed),
    )


def test_specs_reject_invalid_values():
    with pytest.raises(ValueError, match="n_passes"):
        FreehandSpec(n_passes=0)
    with pytest.raises(ValueError, match="speed_mm_s"):
        FreehandSpec(speed_mm_s=0.0)
    with pytest.raises(ValueError, match="tilt_sd_deg"):
        FreehandSpec(tilt_sd_deg=-1.0)
    with pytest.raises(ValueError, match="drift_mm"):
        PoseErrorSpec(drift_mm=(1.0, 1.0))
    with pytest.raises(ValueError, match="drift_s"):
        PoseErrorSpec(drift_s=0.0)


def test_trajectory_is_deterministic_rigid_and_makes_the_requested_passes():
    a, b, c = _trajectory(0), _trajectory(0), _trajectory(1)
    assert np.array_equal(a.poses, b.poses) and np.array_equal(a.times_s, b.times_s)
    assert not np.array_equal(a.poses[: len(c.poses)], c.poses[: len(a.poses)])
    rot = a.poses[:, :3, :3]
    assert np.allclose(np.einsum("nji,njk->nik", rot, rot), np.eye(3), atol=1e-9)
    assert np.allclose(np.linalg.det(rot), 1.0)
    progress = principal_progress(frame_centres(a.poses, SHAPE, SPACING))
    assert pass_index(progress, hysteresis_mm=10.0).max() == 2  # three passes, two reversals
    assert set(np.unique(a.pass_index)) == {0, 1, 2}
    assert 30.0 < progress.max() - progress.min() <= 45.0
    assert np.all(np.diff(a.times_s) > 0)


def test_trajectory_wobble_and_dropouts_follow_the_spec():
    still = _trajectory(
        0,
        surface_tilt_sd_deg=0.0,
        surface_rock_sd_deg=0.0,
        surface_yaw_sd_deg=0.0,
        tilt_sd_deg=0.0,
        rock_sd_deg=0.0,
        yaw_sd_deg=0.0,
        lateral_sd_mm=0.0,
        pressure_sd_mm=0.0,
        dropout_per_s=0.0,
    )
    beams = still.poses[:, :3, 1]
    assert np.allclose(beams, [0.0, 1.0, 0.0])  # legacy convention: beam along world +y
    assert np.allclose(np.diff(still.times_s), 1 / 20.0)
    wobbly = _trajectory(0, n_passes=6, dropout_per_s=2.0)
    stats = trajectory_stats(wobbly.poses, SHAPE, SPACING, wobbly.times_s)
    assert stats["beam_tilt_deg_p95"] > 5.0 and stats["normal_tilt_deg_p95"] > 2.0
    assert stats["gaps_200ms_per_s"] > 0.0 and np.diff(wobbly.times_s).max() > 0.2


def test_surface_orientation_repeats_on_every_pass():
    """With only skin-following wobble, a revisit of a position has the same orientation."""
    surface_only = _trajectory(
        0,
        n_passes=3,
        tilt_sd_deg=0.0,
        rock_sd_deg=0.0,
        yaw_sd_deg=0.0,
        lateral_sd_mm=0.0,
        pressure_sd_mm=0.0,
        dropout_per_s=0.0,
        turn_s=0.0,
    )
    elevation = surface_only.poses[:, 2, 3]  # azimuth 0: passes progress along world z
    first, second = surface_only.pass_index == 0, surface_only.pass_index == 1
    k = int(np.argmin(np.abs(elevation[first] - 0.0)))
    j = int(np.argmin(np.abs(elevation[second] - elevation[first][k])))
    rot_a, rot_b = surface_only.poses[first][k, :3, :3], surface_only.poses[second][j, :3, :3]
    assert np.degrees(np.arccos(np.clip((np.trace(rot_a.T @ rot_b) - 1) / 2, -1, 1))) < 1.0


def test_beam_alignment_flips_about_the_centre_and_identity_for_legacy():
    centre = np.array([5.0, -7.0, 2.0])
    assert np.array_equal(freehand.beam_alignment(None, centre), np.eye(4))
    assert np.allclose(freehand.beam_alignment([0, 2, 0], centre), np.eye(4))
    flip = freehand.beam_alignment([0, -1, 0], centre)
    assert np.allclose(flip[:3, :3] @ [0, 1, 0], [0, -1, 0])
    assert np.allclose(flip @ [*centre, 1.0], [*centre, 1.0])
    assert np.allclose(freehand.beam_alignment([0, -3, 0], centre), flip)
    with pytest.raises(ValueError, match="beam_world"):
        freehand.beam_alignment([0, 0, 0], centre)
    # Off the y axis the stand-off (measured along y) could put the probe inside the organ box.
    for direction in ([1, 1, 0], [1, 0, 0], [0, 0, -1]):
        with pytest.raises(ValueError, match=r"\+y or -y"):
            freehand.beam_alignment(direction, centre)


def test_smooth_noise_has_the_requested_sd_at_every_time_scale():
    for sigma in (0.1, 0.3, 0.6, 1.0, 4.0, 20.0):
        noise = freehand.smooth_noise(np.random.default_rng(3), 200_000, sigma, sd=2.0)
        assert abs(noise.std() / 2.0 - 1.0) < 0.03, sigma


def test_pose_error_magnitude_determinism_and_zero_spec():
    traj = _trajectory(0, n_passes=6)
    zero = PoseErrorSpec(0, 0, (0, 0, 0), 0, 1.0, (0, 0, 0), 0)
    same = freehand.perturb_poses(traj.poses, traj.times_s, zero, SHAPE, SPACING, np.random.default_rng(0))
    assert np.allclose(same, traj.poses, atol=1e-12)
    spec = PoseErrorSpec()
    a = freehand.perturb_poses(traj.poses, traj.times_s, spec, SHAPE, SPACING, np.random.default_rng(3))
    b = freehand.perturb_poses(traj.poses, traj.times_s, spec, SHAPE, SPACING, np.random.default_rng(3))
    assert np.array_equal(a, b)
    error = np.linalg.norm(frame_centres(a, SHAPE, SPACING) - frame_centres(traj.poses, SHAPE, SPACING), axis=1)
    assert 0.6 < np.median(error) < 2.5  # UltraBones tracked-vs-refined: 1.5 mm median
    rot = a[:, :3, :3]
    assert np.allclose(np.einsum("nji,njk->nik", rot, rot), np.eye(3), atol=1e-12)


def test_freehand_sweep_samples_true_poses_and_carries_observed_ones(tiny_case):
    volume, labels = tiny_case.intensity_volume, tiny_case.label_volume
    specs = [FreehandSpec(extent_mm=30.0, n_passes=2), FreehandSpec(extent_mm=30.0, n_passes=2, azimuth_deg=90.0)]
    kwargs = dict(shape_hw=(30, 32), spacing_rc=(1.6, 1.6), probe_offset_mm=3.0, dataset="t", seed=4)
    sweep = freehand.freehand_sweep(volume, labels, specs, subject_id="s", pose_error=PoseErrorSpec(), **kwargs)
    exact = freehand.freehand_sweep(volume, labels, specs, subject_id="s", pose_error=None, **kwargs)
    true = freehand.true_poses_of(sweep)
    assert true is not None and np.array_equal(true, freehand.true_poses_of(exact))
    assert np.allclose(exact.poses, true) and not np.allclose(sweep.poses, true)
    assert np.array_equal(sweep.images, exact.images)  # images do not depend on the tracking error
    k = len(sweep) // 2
    assert np.allclose(sweep.images[k], np.clip(resample_plane(volume, true[k], (30, 32), (1.6, 1.6)), 0, 1))
    assert set(sweep.sweep_ids) == {"freehand0", "freehand1"}
    assert sweep.metadata["acquisition"] == "resliced_reference_volume"
    assert sweep.metadata["acquisition_model"] == "freehand"
    subset = sweep.subset([k, 0])
    assert np.array_equal(freehand.true_poses_of(subset), true[[k, 0]])
    json.dumps(sweep.metadata, allow_nan=False)
    other_subject = freehand.freehand_sweep(volume, labels, specs, subject_id="t", pose_error=None, **kwargs)
    assert len(other_subject) != len(exact) or not np.allclose(other_subject.poses, exact.poses)


def test_reslice_beam_world_keeps_legacy_bitwise_and_flips_the_probe_side(tiny_case):
    volume, labels = tiny_case.intensity_volume, tiny_case.label_volume
    sweeps = [SweepSpec(kind="linear", n_frames=5, extent_mm=20.0)]
    frame = FrameSpec((24, 28), (1.6, 1.6), 3.0)
    legacy = reslice_sweep(volume, labels, sweeps, frame, "s", dataset="t")
    same = reslice_sweep(volume, labels, sweeps, frame, "s", dataset="t", beam_world=None)
    assert np.array_equal(legacy.poses, same.poses) and "beam_world" not in legacy.metadata
    flipped = reslice_sweep(volume, labels, sweeps, frame, "s", dataset="t", beam_world=[0, -1, 0])
    assert np.allclose(flipped.poses[:, :3, 1], [0.0, -1.0, 0.0])
    lo = np.asarray(legacy.metadata["placement_bounds_mm"]["min_xyz"])
    hi = np.asarray(legacy.metadata["placement_bounds_mm"]["max_xyz"])
    # The contact line moves from below the label box (low y) to above it (high y).
    assert np.all(legacy.poses[:, 1, 3] < lo[1]) and np.all(flipped.poses[:, 1, 3] > hi[1])
    assert flipped.metadata["beam_world"] == [0.0, -1.0, 0.0]


@pytest.fixture
def trusted_root(tmp_path):
    """Two invented kidneys in the TRUSTED layout (no real data in Git)."""
    root = tmp_path / "TRUSTED_dataset_for_nsd"
    images = root / "US_DATA" / "US_images"
    images.mkdir(parents=True)
    (root / "US_DATA" / "US_masks" / "GT_estimated_masksUS").mkdir(parents=True)
    rng = np.random.default_rng(2)
    for subject in ("206L", "250R"):
        shape = (40, 36, 32)
        affine = np.diag([-0.8, -0.8, 0.8, 1.0])  # TRUSTED's direction signs
        image = rng.integers(1, 256, shape, dtype=np.uint8)
        mask = np.zeros(shape, dtype=np.float32)
        mask[12:28, 12:24, 10:22] = 1.0
        nib.save(nib.Nifti1Image(image, affine), images / f"{subject}_imgUS.nii.gz")
        nib.save(
            nib.Nifti1Image(mask, affine), root / "US_DATA/US_masks/GT_estimated_masksUS" / f"{subject}_maskUS.nii.gz"
        )
    return root


def _freehand_dataset(root, **kwargs):
    defaults = dict(
        sweeps=[{"extent_mm": 10.0, "n_passes": 2, "speed_mm_s": 20.0}],
        frame={"shape_hw": (20, 16), "spacing_rc": (0.8, 0.8), "probe_offset_mm": 1.0},
        pose_error={},
    )
    return TrustedFreehandDataset(root, **{**defaults, **kwargs})


def test_trusted_freehand_dataset_loads_with_source_probe_side(trusted_root):
    dataset = _freehand_dataset(trusted_root)
    assert dataset.beam_world == (0.0, -1.0, 0.0) and isinstance(dataset.pose_error, PoseErrorSpec)
    assert dataset.describe()["acquisition_model"] == "freehand"
    case = dataset.load("206L")
    assert case.metadata["acquisition"] == "resliced_reference_volume"
    true = freehand.true_poses_of(case.sweep)
    mean_beam = true[:, :3, 1].mean(axis=0) / np.linalg.norm(true[:, :3, 1].mean(axis=0))
    assert np.degrees(np.arccos(mean_beam @ [0, -1, 0])) < 30.0  # beam leaves the original probe side (+ wobble)
    assert not np.allclose(case.sweep.poses, true)
    assert np.allclose(_freehand_dataset(trusted_root, pose_error=None).load("206L").sweep.poses, true)
    again = _freehand_dataset(trusted_root).load("206L").sweep
    assert np.array_equal(again.poses, case.sweep.poses) and np.array_equal(again.images, case.sweep.images)
    legacy = TrustedKidneyDataset(
        trusted_root, sweeps=[SweepSpec(kind="linear", n_frames=4, extent_mm=6.0)], frame=dict(dataset.frame.__dict__)
    )
    assert legacy.beam_world is None and np.allclose(legacy.load("206L").sweep.poses[:, :3, 1], [0, 1, 0])
    assert "beam_world" not in legacy.describe()  # the locked protocol's dataset.json is unchanged
    flipped = TrustedKidneyDataset(
        trusted_root, sweeps=legacy.sweeps, frame=dict(dataset.frame.__dict__), beam_world=[0, -1, 0]
    )
    assert flipped.describe()["beam_world"] == [0.0, -1.0, 0.0]
    with pytest.raises(ValueError, match="beam_world"):
        TrustedKidneyDataset(trusted_root, sweeps=legacy.sweeps, beam_world=[1, 0, 0])


def test_trusted_freehand_config_composes_and_pipeline_runs(trusted_root, tmp_path):
    config_dir = str(Path(__file__).resolve().parents[2] / "configs")
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(
            config_name="config",
            overrides=[
                "data=trusted_freehand",
                f"data.root={trusted_root}",
                "data.downsample=1",
                "data.frame.shape_hw=[20,16]",
                "data.frame.spacing_rc=[0.8,0.8]",
                "data.frame.probe_offset_mm=1.0",
                "data.sweeps=[{extent_mm:10.0,n_passes:2,speed_mm_s:20.0},{extent_mm:10.0,n_passes:2,azimuth_deg:90.0}]",
                f"data.cache_dir={tmp_path / 'cache'}",
            ],
        )
    dataset = instantiate(cfg.data)
    assert isinstance(dataset, TrustedFreehandDataset) and dataset.subject_ids == ["206L", "250R"]
    result = run_case(
        dataset.load("250R"),
        CompoundingReconstructor(method="nearest", grid_spacing_xyz=(1.6, 1.6, 1.6)),
        None,
        tmp_path / "run",
        withheld_sweep_ids=["freehand1"],
    )
    names = {m.name for m in result.report.metrics}
    assert "reference/ssim" in names  # frames still come from the reference volume
    fitting = json.loads((tmp_path / "run" / "fitting.npz.json").read_text())
    assert "frames" not in fitting["metadata"]  # the reconstructor never sees the true poses
