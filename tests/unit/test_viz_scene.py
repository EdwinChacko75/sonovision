"""Viewer input: what is shown next to a score must be what was scored, from the run's own files."""

import shutil

import numpy as np
import pytest
from hydra.utils import instantiate
from omegaconf import OmegaConf

from conftest import VIEWER_DATA as DATA
from conftest import VIEWER_SUBJECT as SUBJECT
from conftest import make_viewer_run
from sonovision.eval.metrics import psnr
from sonovision.geometry.transforms import resample_plane
from sonovision.recon.idw import IDWReconstructor
from sonovision.viz.scene import (
    SCORED_SOURCE_TEXT,
    check_comparable,
    common_subjects,
    dataset_citations,
    load_records,
    load_references,
    load_runs,
    load_viewer_run,
)


def _run(root, name, reconstructor, seed=0):
    return make_viewer_run(root, name, reconstructor, seed)


@pytest.fixture(scope="module")
def runs(viewer_runs):
    return viewer_runs


def _copy(run, tmp_path):
    return shutil.copytree(run, tmp_path / run.name)


def test_saved_renders_are_shown_and_their_stored_scores_recompute(runs):
    for name in ("compounding", "idw"):
        run = load_viewer_run(runs[name], SUBJECT, name)
        saved = np.load(runs[name] / SUBJECT / "withheld_rendered.npz")["images"]
        assert run.scored_source == "saved_render" and run.scored is not None
        np.testing.assert_array_equal(run.scored, saved)
        for index in range(run.withheld.n_frames):
            stored = run.frame_scores(index)["psnr"]
            assert stored == psnr(run.scored[index], run.withheld.images[index]).value
        assert run.segmentation is not None and run.segmenter == "Binary threshold"
        assert run.coverage is None or run.coverage.dtype == bool


def test_without_saved_renders_volume_runs_are_exact_and_model_runs_are_flagged(runs, tmp_path):
    compounding = _copy(runs["compounding"], tmp_path)
    saved = np.load(compounding / SUBJECT / "withheld_rendered.npz")["images"]
    (compounding / SUBJECT / "withheld_rendered.npz").unlink()
    run = load_viewer_run(compounding, SUBJECT)
    assert run.render_mode == "volume" and run.scored_source == "volume_reslice"
    np.testing.assert_array_equal(run.scored, saved)

    idw = _copy(runs["idw"], tmp_path)
    saved = np.load(idw / SUBJECT / "withheld_rendered.npz")["images"]
    (idw / SUBJECT / "withheld_rendered.npz").unlink()
    run = load_viewer_run(idw, SUBJECT)
    assert run.render_mode == "model" and run.scored_source == "unscored_volume_reslice"
    assert not np.allclose(run.scored, saved)
    assert "NOT the scored render" in SCORED_SOURCE_TEXT[run.scored_source]
    expected = resample_plane(run.volume, run.withheld.poses[0], run.withheld.frame_shape_hw, run.withheld.spacing_rc)
    np.testing.assert_array_equal(run.scored[0], expected)


@pytest.mark.parametrize("bad", [np.zeros((1, 1, 1), np.float32), "nan"])
def test_invalid_saved_renders_are_refused(runs, tmp_path, bad):
    path = _copy(runs["idw"], tmp_path)
    images = np.load(path / SUBJECT / "withheld_rendered.npz")["images"]
    if isinstance(bad, str):
        bad = np.full_like(images, np.nan)
    np.savez(path / SUBJECT / "withheld_rendered.npz", images=bad)
    with pytest.raises(ValueError, match="invalid shape or nonfinite"):
        load_viewer_run(path, SUBJECT)


def test_frame_scores_and_score_ordered_frames(runs):
    run = load_viewer_run(runs["idw"], SUBJECT)
    scores = [run.frame_scores(i)["psnr"] for i in range(run.withheld.n_frames)]
    assert all(s is not None for s in scores)
    picks = run.frames_by_score("psnr")
    assert scores[picks["worst"]] == min(scores) and scores[picks["best"]] == max(scores)
    assert min(scores) <= scores[picks["median"]] <= max(scores)
    assert set(run.frame_scores(0)) == {"psnr", "ssim", "organ_dice"}
    with pytest.raises(IndexError):
        run.frame_scores(run.withheld.n_frames)


def test_runs_are_compared_only_on_the_same_withheld_frames(runs, tmp_path):
    specs = [(runs["compounding"], "compounding"), (runs["idw"], "idw")]
    loaded = load_runs(specs, SUBJECT)
    assert [r.label for r in loaded] == ["compounding", "idw"]
    assert loaded[0].withheld_frame_ids == loaded[1].withheld_frame_ids
    other = _run(tmp_path, "idw-seed1", IDWReconstructor(grid_spacing_xyz=(1.6, 1.6, 1.6)), seed=1)
    with pytest.raises(ValueError, match="withholds different frames"):
        load_runs([*specs, (other, "idw-seed1")], SUBJECT)
    with pytest.raises(ValueError, match="unique"):
        load_runs([(runs["idw"], "x"), (runs["compounding"], "x")], SUBJECT)
    with pytest.raises(ValueError, match="at least one"):
        check_comparable([])
    with pytest.raises(FileNotFoundError):
        load_viewer_run(runs["idw"], "nobody")


def test_cohort_records_list_common_subjects(runs):
    records = load_records([(runs["compounding"], "c"), (runs["idw"], None)])
    assert [r.label for r in records] == ["c", "idw"]
    assert common_subjects(records) == [SUBJECT]


def test_references_come_from_the_runs_own_adapter_and_scored_lattice(runs):
    run = load_viewer_run(runs["compounding"], SUBJECT)
    references = load_references(run)
    case = instantiate(OmegaConf.create(DATA)).load(SUBJECT)
    np.testing.assert_array_equal(references.intensity.array, case.reference_intensity_volume.array)
    np.testing.assert_array_equal(references.labels.array, case.reference_label_volume.array)
    assert references.labels.labels == {1: "organ", 2: "vessel", 3: "cyst"}
    assert "synthetic" in references.origin
    grid = dict(run.metadata["segmentation_evaluation_grid"])
    grid["origin_xyz"] = [value + 5.0 for value in grid["origin_xyz"]]
    run.metadata["segmentation_evaluation_grid"] = grid
    with pytest.raises(ValueError, match="scored on"):
        load_references(run)


def test_references_need_the_runs_config(runs, tmp_path):
    path = _copy(runs["idw"], tmp_path)
    (path / "config.yaml").unlink()
    with pytest.raises(FileNotFoundError, match=r"config\.yaml"):
        load_references(load_viewer_run(path, SUBJECT))


def test_runs_on_different_planes_with_the_same_ids_are_refused(runs, tmp_path):
    from sonovision.data.io import load_sweep, save_sweep

    shifted = _copy(runs["idw"], tmp_path)
    withheld = load_sweep(shifted / SUBJECT / "withheld.npz")
    poses = withheld.poses.copy()
    poses[:, :3, 3] += poses[:, :3, 2] * 0.3  # half a 0.6 mm slice along each plane's normal
    save_sweep(withheld.with_poses(poses, withheld.pose_source), shifted / SUBJECT / "withheld.npz")
    with pytest.raises(ValueError, match="different frames or planes"):
        load_runs([(runs["idw"], "on"), (shifted, "off")], SUBJECT)


def test_cohort_labels_must_be_unique(runs):
    with pytest.raises(ValueError, match="unique"):
        load_records([(runs["idw"], "x"), (runs["compounding"], "x")])


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"_target_": "collections.OrderedDict"}, "not a SonoVision dataset adapter"),
        ({"_target_": "sonovision.data.datasets.nowhere.Missing"}, "cannot be imported here"),
        ({"_target_": "sonovision.data.datasets.base.SweepCase"}, "not a SonoVision dataset adapter"),
        ({**DATA, "phantom": {"_target_": "collections.OrderedDict"}}, "nested _target_"),
    ],
)
def test_references_build_only_dataset_adapters(runs, tmp_path, data, message):
    path = _copy(runs["idw"], tmp_path)
    OmegaConf.save(OmegaConf.create({"data": data}), path / "config.yaml")
    with pytest.raises(ValueError, match=message):
        load_references(load_viewer_run(path, SUBJECT))


def test_moving_the_data_root_needs_a_recorded_one(runs):
    with pytest.raises(ValueError, match=r"paths\.data_root"):
        load_references(load_viewer_run(runs["idw"], SUBJECT), data_root="/elsewhere")


def test_a_run_opened_as_the_current_directory_keeps_its_name(runs, monkeypatch):
    monkeypatch.chdir(runs["idw"])
    assert load_viewer_run(".", SUBJECT).label == "idw"
    assert [record.label for record in load_records([(".", None)])] == ["idw"]


def test_dataset_citations_come_from_each_runs_dataset_record(tmp_path):
    """TRUSTED's data-use agreement asks for the citation on educational material, the viewer included."""
    import json

    for name, citation in (("a", "Paper A"), ("b", "Paper A"), ("c", "Paper C")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "dataset.json").write_text(json.dumps({"citation": citation}))
    (tmp_path / "d").mkdir()  # no dataset record: nothing to cite
    (tmp_path / "e").mkdir()
    (tmp_path / "e" / "dataset.json").write_text("not json")
    assert dataset_citations([tmp_path / n for n in "abcde"]) == ["Paper A", "Paper C"]


def test_frames_route_runs_open_beside_volume_runs(runs, tmp_path):
    from sonovision.recon.compounding import CompoundingReconstructor
    from sonovision.seg.frames import IntensityFrameSegmenter
    from sonovision.seg.fusion import FrameRouteSegmenter

    frames = make_viewer_run(
        tmp_path,
        "frames",
        CompoundingReconstructor(grid_spacing_xyz=(1.6, 1.6, 1.6), kernel_radius_mm=2.4),
        segmenter=FrameRouteSegmenter(IntensityFrameSegmenter()),
    )
    run = load_viewer_run(frames, SUBJECT)
    assert run.segmentation_route == "frames"
    assert run.segmenter == "frame_intensity+compounding_fusion"
    assert run.segmentation is not None and run.segmentation.grid.same_geometry(run.volume.grid)
    assert (frames / SUBJECT / "foreground_probability.nii.gz").is_file()
    volume_route = load_viewer_run(runs["compounding"], SUBJECT)
    assert volume_route.segmentation_route == "volume"
    check_comparable([volume_route, run])  # same subject and withheld frames: one review session
