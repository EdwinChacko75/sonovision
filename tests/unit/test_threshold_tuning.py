"""Threshold tuning on validation subjects, variant scoring, label-error rescoring and the ceiling."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from conftest import VIEWER_SUBJECT as SUBJECT
from conftest import make_viewer_run
from sonovision.data.io import load_volume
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


def test_tuning_refuses_non_validation_subjects_and_writes_threshold(frames_runs):
    tune = _script("tune_foreground_threshold")
    _splits(frames_runs["test"], "test")
    with pytest.raises(SystemExit, match="validation"):
        tune.main([str(frames_runs["test"]), "--grid", "0.3:0.7:0.2"])
    _splits(frames_runs["val"], "val")
    tune.main([str(frames_runs["val"]), "--grid", "0.3:0.7:0.2"])
    record = json.loads((frames_runs["val"] / "threshold.json").read_text())
    assert record["split"] == "val" and record["subjects"] == [SUBJECT]
    assert record["threshold"] in (0.3, 0.5, 0.7) and record["keep_largest_component"] is True
    assert set(record["mean_whole_organ_dice_by_threshold"]) == {"0.30", "0.50", "0.70"}


def test_variants_refuse_tuning_subjects_reproduce_labels_and_check_identity(frames_runs, tmp_path):
    variants = _script("score_threshold_variants")
    tuned = {"threshold": 0.45, "keep_largest_component": True, "subjects": [SUBJECT]}
    (tmp_path / "threshold.json").write_text(json.dumps(tuned))
    with pytest.raises(SystemExit, match="used to tune"):
        variants.main([str(frames_runs["test"]), "--tau-from", str(tmp_path / "threshold.json")])
    tuned["subjects"] = ["another_subject"]
    (tmp_path / "threshold.json").write_text(json.dumps(tuned))
    runs = [str(frames_runs["test"]), str(frames_runs["test_again"])]
    variants.main([*runs, "--tau-from", str(tmp_path / "threshold.json"), "--check-identical"])
    rescored = MetricReport.load(frames_runs["test"] / SUBJECT / RESCORED_FILE)
    names = {m.name for m in rescored.metrics}
    assert {"tuned/whole_organ_dice", "nolcc/whole_organ_dice", "tuned/false_positive_volume_ml"} <= names
    notes = rescored.metadata["sources"]["scripts/score_threshold_variants.py"]
    assert notes["recorded_labels_reproduced"] is True and notes["tuned_threshold"] == 0.45


def test_label_error_rescoring_reproduces_the_recorded_dice(frames_runs):
    rescore = _script("rescore_label_errors")
    rescore.main([str(frames_runs["volume"])])
    case = frames_runs["volume"] / SUBJECT
    recorded = {m.name for m in MetricReport.load(case / "metrics.json").metrics}
    rescored = MetricReport.load(case / RESCORED_FILE)
    assert "false_positive_volume_ml" in recorded  # current runs record label errors themselves...
    assert not {m.name for m in rescored.metrics} & recorded  # ...so nothing recorded is duplicated
    # An old run without label errors gets them; a tampered label volume is caught by the Dice check.
    report = MetricReport.load(case / "metrics.json")
    report.metrics = [m for m in report.metrics if not m.name.startswith(("false_", "predicted_", "reference_vol"))]
    report.save(case / "metrics.json")
    rescore.main([str(frames_runs["volume"])])
    added = {m.name for m in MetricReport.load(case / RESCORED_FILE).metrics}
    assert {"false_positive_volume_ml", "false_positive_beyond_10mm_fraction", "predicted_components"} <= added
    labels = load_volume(case / "segmentation.nii.gz")
    flipped = labels.array.copy()
    flipped[tuple(s // 2 for s in flipped.shape)] ^= 1
    from sonovision.data.io import save_volume

    save_volume(Volume(flipped, labels.grid, "label", labels.labels, labels.metadata), case / "segmentation.nii.gz")
    with pytest.raises(SystemExit, match="recomputed whole_organ_dice"):
        rescore.main([str(frames_runs["volume"])])


def test_ceiling_compounds_expert_masks_on_the_run_grid(frames_runs, tmp_path):
    ceiling = _script("frame_route_ceiling")
    ceiling.main([str(frames_runs["val"]), "--out", str(tmp_path / "ceiling"), "--thresholds", "0.5"])
    record = json.loads((tmp_path / "ceiling" / "ceiling.json").read_text())
    row = record["rows"][0]
    assert row["subject"] == SUBJECT and "evaluation_only" in record
    assert row["ceiling_t0.5_lcc"] > 0.8
    assert 0.0 <= row["label_support_reference_fraction"] <= 1.0
