"""Opt-in validation of the actual pinned source assets, never required by CPU CI."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from sonovision.data.datasets.ultra_nerf import SUBJECT, UltraNerfDataset
from sonovision.data.io import load_volume
from sonovision.data.types import SweepValidationError


@pytest.mark.external
def test_actual_simulated_liver_examples_are_intact_and_quarantine_shear():
    root = os.environ.get("SONOVISION_ULTRA_NERF_ROOT")
    if root is None:
        pytest.skip("Set SONOVISION_ULTRA_NERF_ROOT to a prepared local dataset")
    dataset = UltraNerfDataset(root)
    report = dataset.validate()
    case = dataset.load(SUBJECT)
    assert report["source_frames"] == 400 and report["selected_frames"] == 200
    assert report["quarantined_sweeps"] == ["l2"]
    assert report["reconstruction_ready_sweeps"] == ["r2"]
    assert len(case.sweep) == 200 and case.sweep.frame_shape_hw == (512, 256)
    assert case.sweep.masks is None and case.reference_label_volume is None
    audit = {s["sweep_id"]: s for s in report["sweeps"]}
    assert audit["l2"]["max_rotation_gram_error"] > 1e-4
    assert audit["r2"]["max_rotation_gram_error"] < 1e-6
    assert audit["r2"]["geometry_max_abs_error_mm"] < 1e-8
    with pytest.raises(SweepValidationError, match="quarantined"):
        UltraNerfDataset(root, sweeps=["l2", "r2"])


@pytest.mark.external
def test_actual_liver_cli_saves_data_provenance_and_physical_outputs(tmp_path):
    root = os.environ.get("SONOVISION_ULTRA_NERF_ROOT")
    if root is None:
        pytest.skip("Set SONOVISION_ULTRA_NERF_ROOT to a prepared local dataset")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "sonovision.cli.evaluate",
            "+experiment=ultra_nerf_liver_smoke",
            f"data.root={root}",
            f"hydra.run.dir={tmp_path}",
            f"paths.cache_dir={tmp_path}/cache",
        ],
        cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    data = json.loads((tmp_path / "dataset.json").read_text())
    assert data["validation"]["quarantined_sweeps"] == ["l2"]
    assert data["validation"]["selected_frames"] == 20
    subject = tmp_path / SUBJECT
    reconstruction = load_volume(subject / "reconstruction.nii.gz")
    labels = load_volume(subject / "segmentation.nii.gz")
    assert labels.grid.same_geometry(reconstruction.grid)
    report = json.loads((subject / "metrics.json").read_text())
    scores = {m["name"]: m for m in report["metrics"]}
    assert scores["withheld_ssim"]["defined"]
    assert not scores["whole_organ_dice"]["defined"]
    assert len(report["metadata"]["withheld_frame_ids"]) == 4
    assert set(report["metadata"]["fitting_frame_ids"]).isdisjoint(report["metadata"]["withheld_frame_ids"])
    diagnostics = json.loads((subject / "diagnostics/report.json").read_text())
    assert len(diagnostics["frames"]) == 4
    assert not diagnostics["segmentation"]["available"]
    assert not (subject / "diagnostics/segmentation_errors.png").exists()
    assert (subject / "diagnostics/frame_scores.png").is_file()
