"""Threshold tuning on validation subjects, variant scoring, label-error rescoring and the ceiling."""

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from conftest import VIEWER_SUBJECT as SUBJECT
from conftest import make_viewer_run
from sonovision.data.io import load_volume, save_volume
from sonovision.data.types import Volume, VolumeGrid
from sonovision.eval.results_table import RESCORED_FILE, load_run
from sonovision.eval.thresholds import choose_threshold, merge_rescored, threshold_grid, threshold_probability
from sonovision.eval.types import MetricReport, MetricValue
from sonovision.recon.compounding import CompoundingReconstructor
from sonovision.seg.frames import IntensityFrameSegmenter
from sonovision.seg.fusion import FrameRouteSegmenter

REPO = Path(__file__).resolve().parents[2]


def _script(name):
    spec = importlib.util.spec_from_file_location(f"scripts_{name}", REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _recon():
    return CompoundingReconstructor(grid_spacing_xyz=(1.6, 1.6, 1.6), kernel_radius_mm=2.4)


def _splits(run, split):
    splits = {"train": [], "val": [], "test": [], split: [SUBJECT]}
    (run / "splits.json").write_text(json.dumps({"splits": splits}))


@pytest.fixture(scope="module")
def frames_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("frames_runs")
    route = FrameRouteSegmenter(IntensityFrameSegmenter())
    return {
        "val": make_viewer_run(root, "val", _recon(), segmenter=route),
        "test": make_viewer_run(root, "test", _recon(), segmenter=route),
        "test_again": make_viewer_run(root, "test_again", _recon(), segmenter=route),
        "volume": make_viewer_run(root, "volume", _recon()),
    }


def test_grid_and_choice_prefer_the_value_closest_to_half_on_ties():
    assert threshold_grid(0.2, 0.8, 0.05)[:3] == [0.2, 0.25, 0.3] and threshold_grid(0.2, 0.8, 0.05)[-1] == 0.8
    with pytest.raises(ValueError):
        threshold_grid(0.0, 0.8, 0.1)
    choice = choose_threshold({0.3: [0.8, 0.9], 0.45: [0.9, 0.8], 0.6: [0.85, 0.85], 0.4: [0.1, 0.2]})
    assert choice["threshold"] == 0.45  # 0.3, 0.45 and 0.6 tie at 0.85; 0.45 is closest to 0.5
    with pytest.raises(ValueError, match="same"):
        choose_threshold({0.3: [0.8], 0.5: [0.8, 0.9]})
    # Equally far from 0.5 in decimal, not in floating point (abs(0.7 - 0.5) < abs(0.3 - 0.5)): the lower one.
    assert choose_threshold({0.3: [0.9], 0.7: [0.9]})["threshold"] == 0.3
    assert choose_threshold({0.7: [0.9], 0.3: [0.9], 0.2: [0.9]})["threshold"] == 0.3


def test_threshold_probability_and_largest_component():
    grid = VolumeGrid((4, 4, 8), (1.0, 1.0, 1.0))
    probability = np.zeros(grid.shape_zyx, np.float32)
    probability[1:3, 1:3, 0:3] = 0.9
    probability[1:3, 1:3, 6] = 0.6
    volume = Volume(probability, grid)
    both = threshold_probability(volume, 0.5, keep_largest_component=False)
    assert both.kind == "label" and both.array.sum() == 12 + 4
    assert threshold_probability(volume, 0.5, keep_largest_component=True).array.sum() == 12
    assert threshold_probability(volume, 0.7, keep_largest_component=False).array.sum() == 12
    with pytest.raises(ValueError):
        threshold_probability(volume, 1.0, keep_largest_component=False)


def test_merge_keeps_recorded_and_other_sources_and_drops_stale_files(tmp_path):
    case = tmp_path / "s1"
    report = MetricReport("s1", "compounding", [MetricValue("whole_organ_dice", 0.7)])
    report.save(case / "metrics.json")
    merge_rescored(case, [MetricValue("a", 1.0), MetricValue("whole_organ_dice", 0.1)], source="one", notes={"x": 1})
    merge_rescored(case, [MetricValue("b", 2.0), MetricValue("a", 3.0)], source="two", notes={})
    rescored = MetricReport.load(case / RESCORED_FILE)
    assert {m.name: m.value for m in rescored.metrics} == {"a": 3.0, "b": 2.0}  # recorded Dice never replaced
    assert set(rescored.metadata["sources"]) == {"one", "two"}
    # sonovision-results merges it beside this exact metrics.json, without replacing recorded metrics.
    merged = load_run(tmp_path).reports["s1"]
    assert merged.get("whole_organ_dice").value == 0.7 and merged.get("b").value == 2.0
    # A re-run subject (new metrics.json) makes the old file stale: it is replaced, not merged.
    MetricReport("s1", "compounding", [MetricValue("whole_organ_dice", 0.8)]).save(case / "metrics.json")
    merge_rescored(case, [MetricValue("c", 4.0)], source="three", notes={})
    assert [m.name for m in MetricReport.load(case / RESCORED_FILE).metrics] == ["c"]


def _copy(run, tmp_path):
    """A private copy of a shared run, for tests that change files in it."""
    return Path(shutil.copytree(run, tmp_path / run.name))


def _model_splits(tmp_path, split):
    path = tmp_path / "model" / "splits.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"splits": {"train": [], "val": [], "test": [], split: [SUBJECT]}}))
    return path


def test_tuning_needs_the_models_split_and_validation_subjects(frames_runs, tmp_path):
    tune = _script("tune_foreground_threshold")
    val, test = _copy(frames_runs["val"], tmp_path), _copy(frames_runs["test"], tmp_path)
    _splits(val, "val")
    _splits(test, "test")
    # The intensity baseline has no checkpoint, so the model's split must be given.
    with pytest.raises(SystemExit, match="model's training splits"):
        tune.main([str(val), "--grid", "0.3:0.7:0.2"])
    model_val = _model_splits(tmp_path, "val")
    with pytest.raises(SystemExit, match="differs from the model"):  # evaluated on another split
        tune.main([str(test), "--grid", "0.3:0.7:0.2", "--model-splits", str(model_val)])
    model_test = _model_splits(tmp_path / "other", "test")
    with pytest.raises(SystemExit, match="not validation subjects"):  # the model's test kidneys
        tune.main([str(test), "--grid", "0.3:0.7:0.2", "--model-splits", str(model_test)])
    tune.main([str(val), "--grid", "0.3:0.7:0.2", "--model-splits", str(model_val)])
    record = json.loads((val / "threshold.json").read_text())
    assert record["split"] == "val" and record["subjects"] == [SUBJECT]
    assert record["threshold"] in (0.3, 0.5, 0.7) and record["keep_largest_component"] is True
    assert set(record["mean_whole_organ_dice_by_threshold"]) == {"0.3", "0.5", "0.7"}
    assert record["model_splits"] == str(model_val)


def test_fine_grids_keep_every_threshold_apart(frames_runs, tmp_path):
    tune = _script("tune_foreground_threshold")
    val = _copy(frames_runs["val"], tmp_path)
    _splits(val, "val")
    tune.main([str(val), "--grid", "0.4:0.41:0.005", "--model-splits", str(_model_splits(tmp_path, "val"))])
    record = json.loads((val / "threshold.json").read_text())
    assert set(record["mean_whole_organ_dice_by_threshold"]) == {"0.4", "0.405", "0.41"}


def test_variants_refuse_tuning_subjects_reproduce_labels_and_check_identity(frames_runs, tmp_path):
    variants = _script("score_threshold_variants")
    test, again = _copy(frames_runs["test"], tmp_path), _copy(frames_runs["test_again"], tmp_path)
    tuned = {"threshold": 0.45, "keep_largest_component": True, "subjects": [SUBJECT]}
    (tmp_path / "threshold.json").write_text(json.dumps(tuned))
    with pytest.raises(SystemExit, match="used to tune"):
        variants.main([str(test), "--tau-from", str(tmp_path / "threshold.json")])
    tuned["subjects"] = ["another_subject"]
    (tmp_path / "threshold.json").write_text(json.dumps(tuned))
    variants.main([str(test), str(again), "--tau-from", str(tmp_path / "threshold.json"), "--check-identical"])
    rescored = MetricReport.load(test / SUBJECT / RESCORED_FILE)
    names = {m.name for m in rescored.metrics}
    assert {"tuned/whole_organ_dice", "nolcc/whole_organ_dice", "tuned/false_positive_volume_ml"} <= names
    notes = rescored.metadata["sources"]["scripts/score_threshold_variants.py"]
    assert notes["recorded_labels_reproduced"] is True and notes["tuned_threshold"] == 0.45


def test_label_error_rescoring_reproduces_the_recorded_dice(frames_runs, tmp_path):
    rescore = _script("rescore_label_errors")
    run = _copy(frames_runs["volume"], tmp_path)
    rescore.main([str(run)])
    case = run / SUBJECT
    recorded = {m.name for m in MetricReport.load(case / "metrics.json").metrics}
    rescored = MetricReport.load(case / RESCORED_FILE)
    assert "false_positive_volume_ml" in recorded  # current runs record label errors themselves...
    assert not {m.name for m in rescored.metrics} & recorded  # ...so nothing recorded is duplicated
    # An old run without label errors gets them; a tampered label volume is caught by the Dice check.
    report = MetricReport.load(case / "metrics.json")
    report.metrics = [m for m in report.metrics if not m.name.startswith(("false_", "predicted_", "reference_vol"))]
    report.save(case / "metrics.json")
    rescore.main([str(run)])
    added = {m.name for m in MetricReport.load(case / RESCORED_FILE).metrics}
    assert {"false_positive_volume_ml", "false_positive_beyond_10mm_fraction", "predicted_components"} <= added
    labels = load_volume(case / "segmentation.nii.gz")
    flipped = labels.array.copy()
    flipped[tuple(s // 2 for s in flipped.shape)] ^= 1
    save_volume(Volume(flipped, labels.grid, "label", labels.labels, labels.metadata), case / "segmentation.nii.gz")
    with pytest.raises(SystemExit, match="recomputed whole_organ_dice"):
        rescore.main([str(run)])


def test_common_support_rescoring_merges_and_skips_only_its_own_entry(frames_runs, tmp_path):
    rescore = _script("rescore_label_errors")
    common = _script("rescore_common_support")
    run = _copy(frames_runs["volume"], tmp_path)
    case = run / SUBJECT
    report = MetricReport.load(case / "metrics.json")
    report.metrics = [m for m in report.metrics if not m.name.startswith(("false_", "predicted_", "reference_vol"))]
    report.save(case / "metrics.json")
    rescore.main([str(run)])
    assert not common._already_rescored(case)  # another script's file does not count as done
    merge_rescored(case, [MetricValue("rescored_only/common_support_metric", 30.0)], source=common.SOURCE, notes={})
    assert common._already_rescored(case)
    names = {m.name for m in MetricReport.load(case / RESCORED_FILE).metrics}
    # Neither writer wiped the other.
    assert {"false_positive_volume_ml", "rescored_only/common_support_metric"} <= names


def test_ceiling_compounds_expert_masks_on_the_run_grid(frames_runs, tmp_path):
    ceiling = _script("frame_route_ceiling")
    ceiling.main([str(frames_runs["val"]), "--out", str(tmp_path / "ceiling"), "--thresholds", "0.5"])
    record = json.loads((tmp_path / "ceiling" / "ceiling.json").read_text())
    row = record["rows"][0]
    assert row["subject"] == SUBJECT and "evaluation_only" in record
    assert row["ceiling_t0.5_lcc"] > 0.8
    assert 0.0 <= row["label_support_reference_fraction"] <= 1.0


def test_ceiling_refuses_runs_that_name_foreign_code(frames_runs, tmp_path):
    ceiling = _script("frame_route_ceiling")
    run = _copy(frames_runs["val"], tmp_path)
    config = (
        (run / "config.yaml")
        .read_text()
        .replace("sonovision.data.datasets.synthetic.SyntheticSweepDataset", "os.system")
    )
    (run / "config.yaml").write_text(config)
    with pytest.raises(ValueError, match="not a SonoVision dataset adapter"):
        ceiling.main([str(run), "--out", str(tmp_path / "ceiling")])


def test_tuning_refuses_a_partial_validation_run_and_records_the_model(frames_runs, tmp_path):
    from sonovision.eval.thresholds import case_dirs, run_model_fingerprint

    tune = _script("tune_foreground_threshold")
    val = _copy(frames_runs["val"], tmp_path)
    both = {"splits": {"train": [], "val": [SUBJECT, "never_finished"], "test": []}}
    (val / "splits.json").write_text(json.dumps(both))
    model = tmp_path / "model" / "splits.json"
    model.parent.mkdir()
    model.write_text(json.dumps(both))
    with pytest.raises(SystemExit, match=r"\['never_finished'\] have no finished case"):
        tune.main([str(val), "--grid", "0.3:0.7:0.2", "--model-splits", str(model)])
    assert not (val / "threshold.json").exists()
    # The complete run records which model it was tuned for, and git being absent does not lose it.
    _splits(val, "val")
    tune._commit = lambda: None
    tune.main([str(val), "--grid", "0.3:0.7:0.2", "--model-splits", str(_model_splits(tmp_path / "one", "val"))])
    record = json.loads((val / "threshold.json").read_text())
    assert record["model_fingerprint"] == run_model_fingerprint(case_dirs(val)) and record["commit"] is None


def test_commit_lookup_survives_a_missing_git(monkeypatch):
    tune = _script("tune_foreground_threshold")

    def missing(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(tune.subprocess, "check_output", missing)
    assert tune._commit() is None


def _named_model(run, tmp_path, name, fingerprint):
    copy = Path(shutil.copytree(run, tmp_path / name))
    path = copy / SUBJECT / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["frame_segmentation"]["frame_segmenter"]["fingerprint"] = fingerprint
    path.write_text(json.dumps(metadata))
    return copy


def test_variants_refuse_another_models_threshold_and_an_empty_identity_check(frames_runs, tmp_path):
    variants = _script("score_threshold_variants")
    mine = _named_model(frames_runs["test"], tmp_path, "mine", "model-a")
    other = _named_model(frames_runs["test_again"], tmp_path, "other", "model-b")
    tau = tmp_path / "threshold.json"
    tuned = {"threshold": 0.45, "keep_largest_component": True, "subjects": ["x"], "model_fingerprint": "model-a"}
    tau.write_text(json.dumps(tuned))
    with pytest.raises(SystemExit, match="different model"):
        variants.main([str(mine), str(other), "--tau-from", str(tau)])
    assert not (other / SUBJECT / RESCORED_FILE).exists()  # nothing stored under tuned/* for the other model
    # One run: every subject is in one run only, so the identity check compared nothing and must not pass.
    with pytest.raises(SystemExit, match="nothing was compared"):
        variants.main([str(mine), "--tau-from", str(tau), "--check-identical"])
    notes = MetricReport.load(mine / SUBJECT / RESCORED_FILE).metadata["sources"]["scripts/score_threshold_variants.py"]
    assert notes["tau_model_checked"] is True


def test_model_split_is_found_above_a_checkpoints_folder(frames_runs, tmp_path):
    from sonovision.eval.thresholds import model_splits_file

    training = tmp_path / "training"
    (training / "checkpoints").mkdir(parents=True)
    (training / "splits.json").write_text(json.dumps({"splits": {"train": [], "val": [SUBJECT], "test": []}}))
    run = _copy(frames_runs["val"], tmp_path)
    path = run / SUBJECT / "metadata.json"
    metadata = json.loads(path.read_text())
    for name in ("checkpoints/epoch004.ckpt", "last.ckpt"):
        metadata["frame_segmentation"]["frame_segmenter"]["checkpoint"] = str(training / name)
        path.write_text(json.dumps(metadata))
        assert model_splits_file(run / SUBJECT) == training / "splits.json"


def test_concurrent_merges_keep_every_writers_metrics(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    case = tmp_path / "s1"
    MetricReport("s1", "compounding", [MetricValue("whole_organ_dice", 0.7)]).save(case / "metrics.json")

    def write(index):
        merge_rescored(case, [MetricValue(f"m{index}", float(index))], source=f"script{index}", notes={})

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(write, range(40)))
    rescored = MetricReport.load(case / RESCORED_FILE)
    assert {m.name for m in rescored.metrics} == {f"m{i}" for i in range(40)}
    assert len(rescored.metadata["sources"]) == 40 and not list(case.glob("*.tmp"))
