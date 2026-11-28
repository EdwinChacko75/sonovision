"""Figure pixels and captions must refer to the same scored reconstruction."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
from omegaconf import OmegaConf
from scripts.recon_figures import _checkpoint_for, load_run, planes_figure

from sonovision.data.datasets.base import SweepCase
from sonovision.data.types import Sweep
from sonovision.eval.metrics import psnr
from sonovision.geometry.transforms import resample_plane
from sonovision.pipeline import run_case
from sonovision.recon.compounding import CompoundingReconstructor
from sonovision.recon.idw import IDWReconstructor


def _run(tmp_path, reconstructor=None):
    rng = np.random.default_rng(0)
    poses = np.tile(np.eye(4), (8, 1, 1))
    poses[:, 2, 3] = np.arange(8)
    sweep = Sweep(rng.random((8, 8, 8), dtype=np.float32), poses, (1, 1), "fixture")
    run = tmp_path / "run"
    run_case(
        SweepCase(sweep),
        reconstructor or IDWReconstructor(grid_spacing_xyz=(3, 3, 3)),
        None,
        run / "fixture",
        withheld_fraction=0.25,
    )
    (run / "config.yaml").write_text("recon:\n  _target_: sonovision.recon.idw.IDWReconstructor\n  k: 4\n")
    return run


def test_figures_use_the_saved_scored_planes_and_scores(tmp_path):
    path = _run(tmp_path)
    run = load_run(f"idw={path}", "fixture", tmp_path / "scratch")
    with np.load(path / "fixture/withheld_rendered.npz") as saved:
        predictions = saved["images"]
    for index, pose in enumerate(run.withheld.poses):
        actual = run.render(pose, run.withheld.frame_shape_hw, run.withheld.spacing_rc)
        np.testing.assert_array_equal(actual, predictions[index])
        assert run.frame_scores(index)[0] == psnr(actual, run.withheld.images[index]).value
    volume_plane = resample_plane(
        run.volume, run.withheld.poses[0], run.withheld.frame_shape_hw, run.withheld.spacing_rc
    )
    assert run.render_mode == "model" and not np.allclose(volume_plane, predictions[0])
    with pytest.raises(ValueError, match="not among the saved"):
        run.render(np.eye(4) * 2, run.withheld.frame_shape_hw, run.withheld.spacing_rc)


def test_model_scores_cannot_silently_fall_back_to_a_volume(tmp_path):
    path = _run(tmp_path)
    (path / "fixture/withheld_rendered.npz").unlink()
    with pytest.raises(ValueError, match="model-rendered scores require"):
        load_run(f"idw={path}", "fixture", tmp_path / "scratch")


def test_volume_rendered_runs_can_resample_without_saved_planes(tmp_path):
    path = _run(tmp_path, CompoundingReconstructor(grid_spacing_xyz=(3, 3, 3)))
    (path / "fixture/withheld_rendered.npz").unlink()
    run = load_run(f"compounding={path}", "fixture", tmp_path / "scratch")
    assert run.render_mode == "volume"
    expected = resample_plane(run.volume, run.withheld.poses[0], run.withheld.frame_shape_hw, run.withheld.spacing_rc)
    np.testing.assert_array_equal(run.render(run.withheld.poses[0], expected.shape, run.withheld.spacing_rc), expected)


@pytest.mark.parametrize("bad", [np.zeros((1, 1, 1)), np.full((2, 8, 8), np.nan)])
def test_invalid_saved_predictions_are_rejected(tmp_path, bad):
    path = _run(tmp_path)
    np.savez(path / "fixture/withheld_rendered.npz", images=bad)
    with pytest.raises(ValueError, match="invalid shape or nonfinite"):
        load_run(f"idw={path}", "fixture", tmp_path / "scratch")


def test_report_frame_ids_and_cross_run_geometry_are_checked(tmp_path):
    path = _run(tmp_path)
    run = load_run(f"idw={path}", "fixture", tmp_path / "scratch")
    shifted = run.withheld.poses.copy()
    shifted[:, 0, 3] += 1
    other = replace(run, withheld=replace(run.withheld, poses=shifted))
    with pytest.raises(ValueError, match="must share a protocol"):
        planes_figure([run, other], [0], tmp_path / "figure.png")
    metrics = path / "fixture/metrics.json"
    report = json.loads(metrics.read_text())
    report["metadata"]["withheld_frame_ids"].reverse()
    metrics.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="frame IDs disagree"):
        load_run(f"idw={path}", "fixture", tmp_path / "scratch")


def test_checkpoint_fallback_selects_the_recorded_snapshot_by_hash(tmp_path):
    local = tmp_path / "reconstruction_training/fixture/last.ckpt"
    local.parent.mkdir(parents=True)
    local.write_bytes(b"different later model")
    snapshot = tmp_path / "snapshot_t05.ckpt"
    snapshot.write_bytes(b"the model that was scored")
    cfg = OmegaConf.create({"recon": {"checkpoint_path": str(snapshot)}})
    digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    assert _checkpoint_for(tmp_path, "fixture", cfg, expected_hash=digest) == snapshot
    assert _checkpoint_for(tmp_path, "fixture", cfg, expected_hash="wrong") is None
