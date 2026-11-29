"""Realism scorecard: trajectory statistics, pass detection, frame-pair consistency, pose error."""

from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter

from sonovision.data.types import Sweep
from sonovision.eval import realism
from sonovision.geometry.transforms import make_pose, resample_plane


def _linear_poses(n, step_mm, start=0.0):
    return np.stack([make_pose(np.eye(3), [0.0, 0.0, start + i * step_mm]) for i in range(n)])


def test_pass_index_counts_reversals_and_ignores_jitter():
    rng = np.random.default_rng(0)
    progress = np.concatenate([np.linspace(0, 60, 40), np.linspace(60, 0, 40), np.linspace(0, 60, 40)])
    passes = realism.pass_index(progress + rng.normal(0, 1.0, progress.shape), hysteresis_mm=10.0)
    assert passes.max() == 2 and passes[0] == 0 and passes[-1] == 2
    assert np.all(np.diff(passes) >= 0)
    assert realism.pass_index(rng.normal(0, 2.0, 200), hysteresis_mm=15.0).max() == 0


def test_trajectory_stats_of_an_ideal_linear_sweep():
    stats = realism.trajectory_stats(_linear_poses(11, 1.5), (20, 16), (1.0, 1.0), times_s=np.arange(11) * 0.05)
    assert stats["n_frames"] == 11 and np.isclose(stats["extent_mm"], 15.0)
    assert np.isclose(stats["out_of_plane_mm_median"], 1.5) and np.isclose(stats["in_plane_mm_median"], 0.0)
    assert stats["rotation_deg_median"] == 0.0 and stats["normal_tilt_deg_p95"] == 0.0
    assert stats["reversals"] == 0 and stats["gaps_200ms_per_s"] == 0.0
    assert np.isclose(stats["frame_interval_ms_median"], 50.0) and np.isclose(stats["speed_mm_s_median"], 30.0)


def test_warp_onto_recovers_an_in_plane_shift():
    rng = np.random.default_rng(1)
    image = rng.random((12, 14))
    pose_i = make_pose(np.eye(3), [0.0, 0.0, 0.0])
    pose_j = make_pose(np.eye(3), [2.0, 0.0, 0.0])  # frame j is 2 px to the right
    warped = realism._warp_onto(image, pose_i, pose_i, (1.0, 1.0))
    assert np.allclose(warped, image)
    shifted = realism._warp_onto(image, pose_i, pose_j, (1.0, 1.0))
    assert np.allclose(shifted[:, 2:], image[:, :-2]) and np.all(np.isnan(shifted[:, :2]))


def _two_pass_sweep(tiny_case, second_volume=None):
    """Forward and backward pass over one plane family, 1/3 mm apart; pass 2 optionally from another volume."""
    volume = tiny_case.intensity_volume
    forward = [make_pose(np.eye(3), [-20.0, -18.0, z]) for z in np.linspace(-10, 10, 61)]
    backward = [make_pose(np.eye(3), [-20.0 + 0.3, -18.0, z + 0.1]) for z in np.linspace(10, -10, 61)]
    poses = np.stack(forward + backward)
    sources = [volume] * 61 + [second_volume or volume] * 61
    images = np.stack(
        [np.clip(resample_plane(v, p, (24, 28), (1.6, 1.6)), 0, 1) for v, p in zip(sources, poses, strict=True)]
    )
    times = [f"{1000 + 50 * i}" for i in range(len(poses))]
    meta = {realism.TIMESTAMP_IDS_KEY: True}
    return Sweep(images.astype(np.float32), poses, (1.6, 1.6), "s", frame_ids=times, metadata=meta)


def test_consistency_separates_same_pass_from_revisits(tiny_case):
    resliced = realism.consistency_stats(_two_pass_sweep(tiny_case), hysteresis_mm=5.0, same_pass_window_s=0.3)
    assert resliced["same_pairs"] > 0 and resliced["revisit_pairs"] > 0
    assert resliced["revisit_ncc_median"] > 0.9  # cut from one volume: revisits agree
    # A second pass that sees an unrelated texture (what view-dependent speckle does at the extreme).
    noise = gaussian_filter(np.random.default_rng(2).random(tiny_case.intensity_volume.array.shape), 1.0)
    other = replace(tiny_case.intensity_volume, array=(0.05 + 0.9 * noise).astype(np.float32))
    real_like = realism.consistency_stats(_two_pass_sweep(tiny_case, other), hysteresis_mm=5.0, same_pass_window_s=0.3)
    assert real_like["same_ncc_median"] > 0.5
    assert abs(real_like["revisit_ncc_median"]) < 0.3 and real_like["revisit_to_same_ratio"] < 0.4


def test_turnaround_neighbours_are_not_revisits(tiny_case):
    """Frames either side of a turnaround are in different passes but moments apart: neither same nor revisit."""
    sweep = _two_pass_sweep(tiny_case)  # 6.1 s in all; frames 50 ms apart, passes split at the far end
    short = realism.consistency_stats(sweep, hysteresis_mm=5.0, same_pass_window_s=0.3)
    assert short["revisit_pairs"] > 0
    # A window longer than the whole sweep leaves no pair of passes far enough apart to be a revisit.
    long = realism.consistency_stats(sweep, hysteresis_mm=5.0, same_pass_window_s=10.0)
    assert long["revisit_pairs"] == 0 and long["revisit_to_same_ratio"] is None
    assert long["same_pairs"] > 0


def test_frame_times_from_freehand_metadata_and_timestamp_ids():
    poses = _linear_poses(3, 1.0)
    images = np.full((3, 4, 4), 0.5, dtype=np.float32)
    meta = {"frames": {f"f/{i}": {"time_s": 0.1 * i} for i in range(3)}}
    sweep = Sweep(images, poses, (1.0, 1.0), "s", frame_ids=[f"f/{i}" for i in range(3)], metadata=meta)
    assert np.allclose(realism.sweep_frame_times(sweep), [0.0, 0.1, 0.2])
    flag = {realism.TIMESTAMP_IDS_KEY: True}
    stamped = Sweep(images, poses, (1.0, 1.0), "s", frame_ids=["1000", "1050", "1100"], metadata=flag)
    assert np.allclose(realism.sweep_frame_times(stamped), [1.0, 1.05, 1.1])
    assert np.allclose(realism.sweep_frame_times(stamped.subset([0, 2])), [1.0, 1.1])  # subsets keep the flag
    assert realism.sweep_frame_times(Sweep(images, poses, (1.0, 1.0), "s")) is None
    # Digit ids are not times without the flag: a subset of default ids is all digits and increasing.
    default = Sweep(np.repeat(images, 3, axis=0), _linear_poses(9, 1.0), (1.0, 1.0), "s")
    assert default.subset([0, 3, 7]).frame_ids == ["0000", "0003", "0007"]
    assert realism.sweep_frame_times(default.subset([0, 3, 7])) is None
    assert realism.sweep_frame_times(Sweep(images, poses, (1.0, 1.0), "s", frame_ids=["1000", "1050", "1100"])) is None


def test_pose_error_stats_and_scorecard_families(tiny_case):
    true = _linear_poses(5, 1.0)
    observed = true.copy()
    observed[:, 0, 3] += 2.0
    stats = realism.pose_error_stats(observed, true, (10, 10), (1.0, 1.0))
    assert np.isclose(stats["pose_error_mm_median"], 2.0) and stats["pose_error_deg_median"] == 0.0
    sweep = _two_pass_sweep(tiny_case)
    card = realism.sweep_scorecard(sweep, true_poses=sweep.poses, consistency_options={"hysteresis_mm": 5.0})
    assert set(card) >= {"trajectory", "texture", "pose_error", "consistency"}
    assert card["trajectory"]["0"]["reversals"] == 1 and card["pose_error"]["pose_error_mm_median"] == 0.0
