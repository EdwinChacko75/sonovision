"""Coverage-gap protocol and diagnostics: frame-for-frame parity with Tanish's benchmark (bench/)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from sonovision.data.types import Sweep, Volume, VolumeGrid
from sonovision.eval.protocols import gap_diagnostics, split_block
from sonovision.pipeline import run_case
from sonovision.recon.base import IntegrationStatus, MethodInfo, ReconstructionResult
from sonovision.recon.compounding import CompoundingReconstructor

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
bench_splits = pytest.importorskip("bench.splits")
bench_run = pytest.importorskip("bench.run")
bench_problem = pytest.importorskip("bench.problem")


def _sweep(n: int = 40, h: int = 9, w: int = 8) -> Sweep:
    rng = np.random.default_rng(3)
    images = rng.random((n, h, w), dtype=np.float32)
    images[:, :2, :] = 0.0  # a black band outside the "scan", like a resliced volume border
    poses = np.repeat(np.eye(4)[None], n, axis=0)
    poses[:, 2, 3] = np.arange(n) * 0.7
    masks = (rng.random((n, h, w)) > 0.5).astype(np.uint8) * rng.integers(1, 3, (n, 1, 1)).astype(np.uint8)
    return Sweep(images, poses, (0.5, 0.5), "gap", masks=masks, labels={1: "a", 2: "b"}, sweep_ids=["s0"] * n)


@pytest.mark.parametrize("start,buffer,test_len,n_train", [(10, 0, 5, 20), (10, 3, 5, 12), (0, 2, 4, 30)])
def test_block_split_matches_bench_make_split(start, buffer, test_len, n_train):
    sweep = _sweep()
    fit, held = split_block(sweep, test_start=start, test_len=test_len, buffer=buffer, n_train=n_train)
    his = bench_splits.make_split(len(sweep), start, buffer, test_len, n_train)
    assert [int(f) for f in fit.frame_ids] == his.train.tolist()
    assert [int(f) for f in held.frame_ids] == his.test.tolist()
    assert held.metadata["block"]["mode"] == "block" and fit.metadata["evaluation_role"] == "fitting"
    assert set(fit.frame_ids).isdisjoint(held.frame_ids)


def test_block_split_rejects_bad_blocks_and_drops_other_sweeps():
    sweep = _sweep()
    shifted = sweep.poses[:5].copy()
    shifted[:, 0, 3] += 100
    two = Sweep(
        np.concatenate([sweep.images, sweep.images[:5]]),
        np.concatenate([sweep.poses, shifted]),
        sweep.spacing_rc,
        "gap",
        sweep_ids=["s0"] * 40 + ["s1"] * 5,
    )
    fit, held = split_block(two, sweep_id="s0", test_start=5, test_len=3, buffer=1, n_train=None)
    assert set(fit.sweep_ids) == {"s0"} and set(held.sweep_ids) == {"s0"}
    assert len(fit) == 40 - 3 - 2
    with pytest.raises(ValueError, match="outside"):
        split_block(sweep, test_start=38, test_len=5)
    with pytest.raises(ValueError, match="eligible"):
        split_block(sweep, test_start=5, test_len=5, buffer=0, n_train=36)
    with pytest.raises(ValueError, match="not present"):
        split_block(sweep, sweep_id="zz", test_start=0)
    with pytest.raises(ValueError, match="exactly one"):
        split_block(sweep, test_start=0, test_frac=0.5)
    _, held = split_block(sweep, test_frac=0.35, test_len=6, n_train=None)
    his = bench_splits.make_split(len(sweep), round(0.35 * (len(sweep) - 6)), 0, 6, 30)
    assert [int(f) for f in held.frame_ids] == his.test.tolist()
    assert held.metadata["block"]["test_start"] == round(0.35 * (40 - 6))


def _fake_result(fit: Sweep, prediction_of):
    grid = VolumeGrid((4, 4, 4), (1, 1, 1))
    return ReconstructionResult(
        Volume(np.zeros(grid.shape_zyx, np.float32), grid),
        MethodInfo("fake", IntegrationStatus.SIMPLIFIED, "fixture"),
        0.0,
        fit.poses,
        fit.pose_source,
        plane_renderer=lambda pose, shape_hw, spacing_rc: prediction_of(pose),
    )


def test_gap_diagnostics_match_bench_evidence_label_transfer_fov_psnr_and_oracle_gain():
    sweep = _sweep()
    fit, held = split_block(sweep, test_start=12, test_len=6, buffer=4, n_train=18)
    rng = np.random.default_rng(9)
    by_z = {float(p[2, 3]): i for i, p in enumerate(held.poses)}
    predictions = np.clip(0.8 * held.images + 0.05 + rng.normal(0, 0.02, held.images.shape), 0, 1).astype(np.float32)
    result = _fake_result(fit, lambda pose: predictions[by_z[float(pose[2, 3])]])
    ours = {m.name: m.value for m in gap_diagnostics(result, held, fit)}

    train_idx = [int(f) for f in fit.frame_ids]
    test_idx = [int(f) for f in held.frame_ids]
    problem = bench_problem.make_team_problem(sweep, train_idx, test_idx)
    evidence = bench_run.evidence(problem)
    labels = bench_run.label_evidence(problem, sweep.masks[test_idx])
    assert ours["withheld_nearest_training_mm"] == pytest.approx(evidence["nearest_mm_mean"], abs=1e-9)
    assert ours["withheld_nearest_training_mm_p95"] == pytest.approx(evidence["nearest_mm_p95"], abs=1e-9)
    assert ours["withheld_label_transfer_dice"] == pytest.approx(labels["label_transfer_mean_dice"], abs=1e-9)
    for c, value in labels["label_transfer_dice"].items():
        assert ours[f"withheld_label_transfer_dice_class_{c}"] == pytest.approx(value, abs=1e-9)
    assert ours["withheld_fov_psnr"] == pytest.approx(bench_run.fov_psnr(predictions, held.images), abs=1e-6)
    gain = bench_run.oracle_gain(predictions, held.images)
    assert ours["withheld_oracle_gain_a"] == pytest.approx(gain["oracle_gain_a"], abs=1e-9)
    assert ours["withheld_oracle_gain_b"] == pytest.approx(gain["oracle_gain_b"], abs=1e-9)
    assert ours["withheld_oracle_gain_psnr"] == pytest.approx(gain["oracle_gain_psnr_db"], abs=1e-6)
    assert ours["withheld_oracle_gain_ssim"] == pytest.approx(gain["oracle_gain_ssim"], abs=1e-6)


def test_undefined_oracle_gain_keeps_units_for_aggregation():
    sweep = _sweep()
    fit, held = split_block(sweep, test_start=12, test_len=6, buffer=4, n_train=18)
    result = _fake_result(fit, lambda pose: np.zeros(held.frame_shape_hw, np.float32))
    by_name = {m.name: m for m in gap_diagnostics(result, held, fit)}
    assert not by_name["withheld_oracle_gain_psnr"].defined
    assert by_name["withheld_oracle_gain_psnr"].unit == "dB" and by_name["withheld_oracle_gain_ssim"].unit == ""


def test_pipeline_runs_block_protocol_with_gap_diagnostics(tiny_case, tmp_path):
    from sonovision.data.datasets.base import SweepCase

    case = SweepCase(tiny_case.sweep, tiny_case.label_volume, metadata={"synthetic": True})
    first = tiny_case.sweep.sweep_ids[0]
    n_first = tiny_case.sweep.sweep_ids.count(first)
    result = run_case(
        case,
        CompoundingReconstructor(grid_spacing_xyz=(2, 2, 2)),
        None,
        tmp_path,
        withheld_block={"sweep_id": first, "test_start": n_first // 2, "test_len": 2, "buffer": 1, "n_train": None},
        evaluation={"reconstruction": {"gap_diagnostics": True}},
    )
    names = {m.name for m in result.report.metrics}
    assert {"withheld_nearest_training_mm", "withheld_fov_psnr", "withheld_oracle_gain_psnr"} <= names
    assert next(m for m in result.report.metrics if m.name == "withheld_nearest_training_mm").value > 0
    assert result.report.metadata["withheld_policy"]["mode"] == "block"
    assert len(result.report.metadata["withheld_frame_ids"]) == 2
    assert len(result.report.metadata["fitting_frame_ids"]) == n_first - 2 - 2 * 1  # other sweep dropped
    assert (tmp_path / "withheld_rendered.npz").is_file()


def test_bench_oracle_gain_is_the_least_squares_fit_for_low_contrast_float32_predictions():
    rng = np.random.default_rng(0)
    shape = (200, 128, 64)  # cross mode at --downsample 4: enough pixels for polyfit's float32 rcond to bite
    predictions = np.clip(rng.normal(0.4, 0.4 * 0.35, shape), 0, 1).astype(np.float32)
    truth = np.clip(0.7 * predictions + 0.15 + rng.normal(0, 0.02, shape), 0, 1).astype(np.float32)
    gain = bench_run.oracle_gain(predictions, truth)
    # Fitted on float32 the rank-truncated solution is a = 0.53, b = 0.22.
    assert gain["oracle_gain_a"] == pytest.approx(0.7, abs=0.01)
    assert gain["oracle_gain_b"] == pytest.approx(0.15, abs=0.01)
