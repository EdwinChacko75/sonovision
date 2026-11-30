"""nnU-Net 2D frames export: one case per frame, subject-grouped splits, test subjects never read."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk  # noqa: N813

from sonovision.data.datasets.manifest import save_split
from sonovision.data.datasets.synthetic import SyntheticSweepDataset
from sonovision.training.nnunet_export import FRAME_SLICE_SPACING, IGNORE, grouped_splits, to_nnunet_labels
from sonovision.training.nnunet_frames import export_frame_cases, frame_case_ids

ROOT = Path(__file__).resolve().parents[2]


class Recording(SyntheticSweepDataset):
    """Synthetic subjects that record which ones were loaded."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.loaded = []

    def load(self, subject_id):
        self.loaded.append(subject_id)
        return super().load(subject_id)


def _dataset():
    return Recording(
        n_subjects=4,
        base_seed=300,
        phantom={"shape_zyx": (16, 16, 16), "organ_radii_mm": (5, 5, 5)},
        frames={"shape_hw": (18, 14), "spacing_rc": (0.6, 0.5), "probe_offset_mm": 2},
        sweeps=[{"n_frames": 4, "extent_mm": 10}, {"n_frames": 3, "extent_mm": 10, "azimuth_deg": 90.0}],
    )


def test_case_names_count_frames_within_each_sweep():
    assert frame_case_ids("263L", ["linear0", "linear0", "fan2", "linear0"]) == [
        "263L_linear0_0000",
        "263L_linear0_0001",
        "263L_fan2_0000",
        "263L_linear0_0002",
    ]
    assert frame_case_ids("a_b", ["l 0"]) == ["a-b_l-0_0000"]  # the three parts stay separable


def test_frames_are_cases_grouped_by_subject_and_test_subjects_are_never_read(tmp_path):
    dataset = _dataset()
    split = save_split(tmp_path / "splits.json", dataset.subject_ids, (0.5, 0.25, 0.25), 0, dataset.groups)
    subjects = sorted([*split["train"], *split["val"]])
    out = tmp_path / "Dataset511_Frames"
    manifest = export_frame_cases(dataset, subjects, out, cache_dir=tmp_path / "frames", cache_config={"k": 1})
    assert set(dataset.loaded) == set(subjects) and not set(dataset.loaded) & set(split["test"])
    assert len(manifest["cases"]) == 7 * len(subjects) and manifest["has_ignore"] is False
    assert manifest["frame_shape_hw"] == [18, 14] and manifest["frame_spacing_rc"] == [0.6, 0.5]
    # Every frame of a subject follows its subject: no kidney on both sides, and the fold is the split file.
    folds = grouped_splits(manifest["case_to_subject"], [(split["train"], split["val"])])
    owners = {side: {manifest["case_to_subject"][c] for c in folds[0][side]} for side in ("train", "val")}
    assert owners == {"train": set(split["train"]), "val": set(split["val"])}
    assert not owners["train"] & owners["val"]
    assert len(folds[0]["train"]) == 7 * len(split["train"]) and len(folds[0]["val"]) == 7 * len(split["val"])
    with pytest.raises(ValueError, match="neither side"):
        grouped_splits(manifest["case_to_subject"], [(split["train"], [])])
    # Files: one-slice volumes with the frame's pixel size, labels 0/1 only.
    subject = subjects[0]
    case = f"{subject.replace('_', '-')}_linear0_0002"
    frames = dataset.load(subject).sweep
    image = sitk.ReadImage(str(out / "imagesTr" / f"{case}_0000.nii.gz"))
    labels = sitk.ReadImage(str(out / "labelsTr" / f"{case}.nii.gz"))
    assert image.GetSpacing() == pytest.approx((0.5, 0.6, FRAME_SLICE_SPACING))  # (col, row, slice)
    np.testing.assert_allclose(sitk.GetArrayFromImage(image)[0], frames.images[2], atol=1e-6)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(labels)[0], (frames.masks[2] > 0).astype(np.uint8))
    assert manifest["cases"][case]["sweep_id"] == frames.sweep_ids[2]
    # The ignore label, when a target has one, is the highest label value.
    assert to_nnunet_labels(np.array([-1, 0, 1])).max() == IGNORE == 2
    # A second export reads the frame cache instead of the dataset; workers give the same cases.
    dataset.loaded.clear()
    again = export_frame_cases(
        dataset, subjects, tmp_path / "again", cache_dir=tmp_path / "frames", cache_config={"k": 1}, workers=2
    )
    assert not dataset.loaded and sorted(again["cases"]) == sorted(manifest["cases"])
    assert all(entry["frames_cache_hit"] for entry in again["cases"].values())
    with pytest.raises(ValueError, match="distinct dataset subjects"):
        export_frame_cases(dataset, [subjects[0], subjects[0]], tmp_path / "bad")


def test_export_command_writes_the_dataset_without_test_subjects(tmp_path):
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
        dataset = instantiate(compose(config_name="config", overrides=["data=synthetic_tiny"]).data)
    split = save_split(tmp_path / "splits.json", list(dataset.subject_ids), (0.34, 0.33, 0.33), 0, dataset.groups)

    def export(*extra):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "sonovision.cli.nnunet_frames",
                "data=synthetic_tiny",
                "nnunet=frames2d",
                f"nnunet.splits_file={tmp_path}/splits.json",
                f"nnunet.root={tmp_path}/nnunet",
                f"nnunet.results={tmp_path}/results",
                f"paths.cache_dir={tmp_path}/cache",
                f"training.frames_cache_dir={tmp_path}/cache/frames",
                f"hydra.run.dir={tmp_path}/run",
                "sync.after_run=null",
                *extra,
            ],
            cwd=ROOT,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2"},
            text=True,
            capture_output=True,
            timeout=300,
            check=True,
        )

    export()
    dataset_dir = tmp_path / "nnunet" / "raw" / "Dataset511_TrustedKidneyFrames2D"
    record = json.loads((dataset_dir / "sonovision_export.json").read_text())
    assert set(record["case_to_subject"].values()) == {*split["train"], *split["val"]}
    assert not set(record["case_to_subject"].values()) & set(split["test"])
    folds = json.loads((dataset_dir / "splits_final.json").read_text())
    assert len(folds) == 1
    for side in ("train", "val"):
        assert {record["case_to_subject"][c] for c in folds[0][side]} == set(split[side])
    dataset_json = json.loads((dataset_dir / "dataset.json").read_text())
    assert dataset_json["numTraining"] == len(record["cases"]) == len(list((dataset_dir / "imagesTr").iterdir()))
    assert dataset_json["labels"] == {"background": 0, "kidney": 1} and dataset_json["file_ending"] == ".nii.gz"
    assert dataset_json["channel_names"] == {"0": "US"}
    with pytest.raises(subprocess.CalledProcessError):
        export()  # refuses to write into the existing export
    with pytest.raises(subprocess.CalledProcessError):
        export("nnunet.overwrite=true", "nnunet.protocol=trusted_cv")  # every frame of every subject: not allowed here
    assert not [p for p in dataset_dir.parent.iterdir() if p.name.startswith(".")]  # no staging leftovers
