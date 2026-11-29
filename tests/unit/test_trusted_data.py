"""TRUSTED adapter on an invented miniature layout (no real patient data in Git)."""

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from sonovision.data.datasets.base import save_npz_atomically, subject_level_split
from sonovision.data.datasets.trusted import TrustedKidneyDataset, downsample_volume
from sonovision.data.synthetic import SweepSpec
from sonovision.data.types import SweepValidationError, Volume, VolumeGrid
from sonovision.pipeline import run_case
from sonovision.recon.compounding import CompoundingReconstructor
from sonovision.training.seg_data import SegmentationDataModule

SUBJECTS = ("206L", "206R", "220R", "250L", "250R", "263R")


@pytest.fixture
def trusted_root(tmp_path):
    root = tmp_path / "TRUSTED_dataset_for_nsd"
    images = root / "US_DATA" / "US_images"
    images.mkdir(parents=True)
    for ann in ("GT_estimated_masksUS", "Annotator1", "Annotator2"):
        (root / "US_DATA" / "US_masks" / ann).mkdir(parents=True)
    rng = np.random.default_rng(5)
    for n, subject in enumerate(SUBJECTS):
        shape = (28, 24, 20)
        affine = np.diag([0.5, 0.5, 0.5, 1.0])
        affine[0, 0] = -0.5  # LPS-style flipped first axis, as real scanners often write
        affine[:3, 3] = (10.0 + n, -20.0, 5.0)
        image = rng.integers(0, 256, shape, dtype=np.uint8)
        # Real TRUSTED masks are float 0/1 volumes carrying ~1e-13 numerical noise.
        mask = np.zeros(shape, dtype=np.float32)
        mask[6:22, 5:19, 4:16] = 1.0
        mask[0, 0, 0], mask[6, 5, 4] = 5.7e-14, 0.99999994
        nib.save(nib.Nifti1Image(image, affine), images / f"{subject}_imgUS.nii.gz")
        nib.save(
            nib.Nifti1Image(mask, affine), root / "US_DATA/US_masks/GT_estimated_masksUS" / f"{subject}_maskUS.nii.gz"
        )
        nib.save(
            nib.Nifti1Image(mask.astype(np.float64), affine),
            root / "US_DATA/US_masks/Annotator1" / f"{subject}1_maskUS.nii.gz",
        )
        nib.save(nib.Nifti1Image(mask, affine), root / "US_DATA/US_masks/Annotator2" / f"{subject}2_maskUS.nii.gz")
    return root


def _dataset(root, **kwargs):
    defaults = dict(
        sweeps=[
            SweepSpec(kind="linear", n_frames=6, extent_mm=8.0),
            SweepSpec(kind="fan", n_frames=4, angle_deg=30, azimuth_deg=90),
        ],
        frame={"shape_hw": (16, 12), "spacing_rc": (0.8, 0.8), "probe_offset_mm": 1.0},
    )
    return TrustedKidneyDataset(root, **{**defaults, **kwargs})


def test_discovers_subjects_groups_by_patient_and_validates_layout(trusted_root):
    dataset = _dataset(trusted_root)
    assert dataset.subject_ids == sorted(SUBJECTS)
    assert dataset.groups == {s: s[:-1] for s in SUBJECTS}
    assert dataset.patients == ["206", "220", "250", "263"]
    assert dataset.reference_labels_trainable and not dataset.is_synthetic and dataset.labels == {1: "kidney"}
    assert dataset.describe()["n_patients"] == 4
    with pytest.raises(KeyError):
        _dataset(trusted_root, subjects=["999L"])
    with pytest.raises(ValueError, match="annotator"):
        _dataset(trusted_root, annotator="Annotator9")
    (trusted_root / "US_DATA/US_masks/Annotator2/263R2_maskUS.nii.gz").unlink()
    with pytest.raises(SweepValidationError, match="Missing Annotator2"):
        _dataset(trusted_root, annotator="Annotator2")
    with pytest.raises(SweepValidationError, match="layout"):
        _dataset(trusted_root / "nope")


def test_load_reslices_real_texture_with_exact_masks_and_references(trusted_root):
    case = _dataset(trusted_root).load("206L")
    sweep = case.sweep
    assert sweep.subject_id == "206L" and sweep.n_frames == 10 and sweep.frame_shape_hw == (16, 12)
    assert sweep.has_masks and sweep.labels == {1: "kidney"} and sweep.pose_source == "simulated"
    assert sweep.metadata["dataset"] == "trusted_kidney_us" and sweep.metadata["synthetic"] is False
    assert sweep.metadata["patient"] == "206" and sweep.metadata["side"] == "L"
    assert case.has_reference_labels and case.reference_label_volume.kind == "label"
    assert case.reference_intensity_volume.grid.same_geometry(case.reference_label_volume.grid)
    assert set(np.unique(case.reference_label_volume.array)) == {0, 1}
    assert np.allclose(case.reference_label_volume.grid.direction, np.diag([-1, 1, 1]))
    assert sweep.masks.any(), "sweeps centred on the kidney must intersect it"
    assert case.metadata["acquisition"] == "resliced_reference_volume"


def test_reference_volumes_skip_the_reslice_and_match_the_loaded_case(trusted_root, tmp_path, monkeypatch):
    dataset = _dataset(trusted_root, cache_dir=tmp_path / "cache")
    case = dataset.load("206L")

    def no_reslice(*args, **kwargs):
        raise AssertionError("reference_volumes must not reslice a sweep")

    monkeypatch.setattr("sonovision.data.datasets.trusted.reslice_sweep", no_reslice)
    for _ in range(2):  # cold, then from the cache written by load()
        intensity, labels = dataset.reference_volumes("206L")
        np.testing.assert_array_equal(intensity.array, case.reference_intensity_volume.array)
        np.testing.assert_array_equal(labels.array, case.reference_label_volume.array)
        assert intensity.grid.same_geometry(case.reference_intensity_volume.grid)
        assert labels.labels == {1: "kidney"} and labels.kind == "label"
    with pytest.raises(KeyError):
        dataset.reference_volumes("999L")


def test_viewer_references_follow_runs_made_on_another_machine(trusted_root, tmp_path):
    from types import SimpleNamespace

    from omegaconf import OmegaConf

    from sonovision.viz.scene import load_references

    elsewhere = "/nonexistent-machine/capstone/data"  # the machine the run was made on
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    data = {
        "_target_": "sonovision.data.datasets.trusted.TrustedKidneyDataset",
        "root": f"{elsewhere}/{trusted_root.name}",
        "cache_dir": f"{elsewhere}/cache/trusted",
        "sweeps": [{"kind": "linear", "n_frames": 6, "extent_mm": 8.0}],
        "frame": {"shape_hw": [16, 12], "spacing_rc": [0.8, 0.8], "probe_offset_mm": 1.0},
    }
    OmegaConf.save(OmegaConf.create({"paths": {"data_root": elsewhere}, "data": data}), run_dir / "config.yaml")
    run = SimpleNamespace(directory=run_dir, subject="206L", metadata={}, label="aws-run")
    with pytest.raises(ValueError, match="layout not found"):  # a ValueError the viewer reports, not a crash
        load_references(run)
    references = load_references(run, data_root=trusted_root.parent)
    expected = _dataset(trusted_root).load("206L")
    np.testing.assert_array_equal(references.labels.array, expected.reference_label_volume.array)
    assert (trusted_root.parent / "cache" / "trusted").is_dir()  # the cache moved with the root


def test_default_reference_volumes_come_from_the_loaded_case(trusted_root):
    from sonovision.data.datasets.base import SweepDataset

    dataset = _dataset(trusted_root)
    case = dataset.load("206R")
    intensity, labels = SweepDataset.reference_volumes(dataset, "206R")
    np.testing.assert_array_equal(intensity.array, case.reference_intensity_volume.array)
    np.testing.assert_array_equal(labels.array, case.reference_label_volume.array)


def test_downsample_keeps_world_positions_and_majority_labels():
    grid = VolumeGrid((8, 6, 4), (0.5, 0.5, 0.5), origin_xyz=(1.0, 2.0, 3.0))
    intensity = Volume(np.arange(8 * 6 * 4, dtype=np.float32).reshape(8, 6, 4) / 200, grid)
    labels = Volume(np.zeros((8, 6, 4), np.uint8), grid, kind="label", labels={1: "kidney"})
    labels.array[2:8, :, :] = 1
    labels.array[2, 0, 0] = 0
    small = downsample_volume(intensity, 2)
    small_labels = downsample_volume(labels, 2)
    assert small.shape_zyx == (4, 3, 2) and np.allclose(small.grid.spacing_xyz, (1.0, 1.0, 1.0))
    # Block centre of the first 2x2x2 block sits half a native voxel further along every axis.
    assert np.allclose(small.grid.origin_xyz, (1.25, 2.25, 3.25))
    assert np.allclose(small.array[0, 0, 0], intensity.array[:2, :2, :2].mean())
    assert (
        small_labels.array.dtype == np.uint8 and small_labels.array[0].max() == 0 and small_labels.array[1:].min() == 1
    )
    assert small_labels.grid.same_geometry(small.grid)
    assert downsample_volume(intensity, 1) is intensity
    with pytest.raises(SweepValidationError):
        downsample_volume(intensity, 9)


def test_downsampled_case_is_consistent(trusted_root):
    full = _dataset(trusted_root).load("220R")
    half = _dataset(trusted_root, downsample=2).load("220R")
    assert half.reference_label_volume.shape_zyx == tuple(n // 2 for n in full.reference_label_volume.shape_zyx)
    assert half.sweep.frame_shape_hw == full.sweep.frame_shape_hw
    assert half.sweep.metadata["downsample"] == 2
    # Same world placement: sweep poses are driven by the (nearly identical) foreground bounds.
    assert np.allclose(half.sweep.poses[:, :3, 3], full.sweep.poses[:, :3, 3], atol=1.0)


def test_grouped_split_and_supervised_training_opt_in(trusted_root, tmp_path):
    dataset = _dataset(trusted_root)
    split = subject_level_split(dataset.subject_ids, (0.5, 0.25, 0.25), seed=1, groups=dataset.groups)
    for name, ids in split.items():
        for other, other_ids in split.items():
            if other != name:
                assert not {s[:-1] for s in ids} & {s[:-1] for s in other_ids}
    module = SegmentationDataModule(
        dataset,
        CompoundingReconstructor(method="nearest", grid_spacing_xyz=(1.6, 1.6, 1.6)),
        splits=split,
        patch_size_zyx=(8, 8, 8),
    )
    assert module.dataset is dataset
    # The manifest written to training_data.json says the targets are real reference labels.
    assert module.manifest["synthetic"] is False and module.manifest["synthetic_supervision"] is False
    assert module.manifest["target_source"] == "dataset_reference_labels"


def test_hydra_config_composes_and_pipeline_runs_end_to_end(trusted_root, tmp_path):
    config_dir = str(Path(__file__).resolve().parents[2] / "configs")
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(
            config_name="config",
            overrides=[
                "+experiment=trusted_smoke",
                f"data.root={trusted_root}",
                "data.downsample=1",
                "data.frame.shape_hw=[16,12]",
                "data.frame.spacing_rc=[0.8,0.8]",
                "data.frame.probe_offset_mm=1.0",
                "data.sweeps=[{kind:linear,n_frames:6,extent_mm:8.0,azimuth_deg:0.0}]",
                "data.subjects=[250L]",
                f"data.cache_dir={tmp_path / 'cache'}",
            ],
        )
    dataset = instantiate(cfg.data)
    assert dataset.subject_ids == ["250L"]
    result = run_case(
        dataset.load("250L"),
        CompoundingReconstructor(method="nearest", grid_spacing_xyz=(1.6, 1.6, 1.6)),
        None,
        tmp_path / "run",
        withheld_fraction=0.2,
    )
    assert result.report.metadata["synthetic"] is False
    assert result.reconstruction.volume.array.max() > 0


def test_cache_round_trips_volumes_and_invalidates_on_source_change(trusted_root, tmp_path):
    cache = tmp_path / "cache"
    first = _dataset(trusted_root, downsample=2, cache_dir=cache).load("263R")
    files = sorted(cache.glob("*.npz"))
    assert len(files) == 1 and files[0].name == "263R_GT_estimated_masksUS_ds2.npz"
    second = _dataset(trusted_root, downsample=2, cache_dir=cache).load("263R")
    assert second.reference_intensity_volume.metadata.get("cache") == str(files[0])
    assert np.array_equal(first.reference_intensity_volume.array, second.reference_intensity_volume.array)
    assert np.array_equal(first.reference_label_volume.array, second.reference_label_volume.array)
    assert first.reference_label_volume.grid.same_geometry(second.reference_label_volume.grid)
    assert np.array_equal(first.sweep.images, second.sweep.images) and np.array_equal(
        first.sweep.masks, second.sweep.masks
    )
    # A changed source file must bypass the stale cache entry.
    with (trusted_root / "US_DATA/US_images/263R_imgUS.nii.gz").open("ab") as handle:
        handle.write(b"\0" * 16)
    third = _dataset(trusted_root, downsample=2, cache_dir=cache).load("263R")
    assert "cache" not in third.reference_intensity_volume.metadata


@pytest.mark.parametrize("source", ["image", "mask"])
def test_cache_invalidates_same_size_same_timestamp_corrections(trusted_root, tmp_path, source):
    dataset = _dataset(trusted_root, cache_dir=tmp_path / "cache")
    path = dataset.image_path("263R") if source == "image" else dataset.mask_path("263R")
    original = path.read_bytes()
    image = nib.load(path)
    corrected = np.asanyarray(image.dataobj).copy()
    if source == "image":
        corrected = 255 - corrected
    else:
        corrected[0, 0, 0] = 1
    replacement = tmp_path / "corrected.nii.gz"
    nib.save(nib.Nifti1Image(corrected, image.affine), replacement)
    payload = replacement.read_bytes()
    size = max(len(original), len(payload))
    path.write_bytes(original.ljust(size, b"\0"))
    first = dataset._volumes("263R")
    timestamp = path.stat().st_mtime_ns
    path.write_bytes(payload.ljust(size, b"\0"))
    os.utime(path, ns=(timestamp, timestamp))
    actual = dataset._volumes("263R")
    expected = _dataset(trusted_root)._volumes("263R")
    assert path.stat().st_size == size and path.stat().st_mtime_ns == timestamp
    assert any(not np.array_equal(a.array, b.array) for a, b in zip(first, actual, strict=True))
    for cached, fresh in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(cached.array, fresh.array)


def test_size_only_legacy_cache_is_rebuilt(trusted_root, tmp_path):
    dataset = _dataset(trusted_root, cache_dir=tmp_path / "cache")
    dataset._volumes("263R")
    path = dataset._cache_path("263R")
    with np.load(path, allow_pickle=False) as record:
        legacy = {name: record[name] for name in record.files if name != "source_sha256"}
    legacy["schema"] = np.int64(1)
    np.savez(path, **legacy)
    intensity, _ = dataset._volumes("263R")
    assert "cache" not in intensity.metadata
    with np.load(path, allow_pickle=False) as rebuilt:
        assert int(rebuilt["schema"]) == 2 and len(rebuilt["source_sha256"]) == 2


def test_zero_fractions_send_every_group_to_test(trusted_root):
    dataset = _dataset(trusted_root)
    split = subject_level_split(dataset.subject_ids, (0.0, 0.0, 1.0), seed=0, groups=dataset.groups)
    assert split["train"] == [] and split["val"] == [] and sorted(split["test"]) == dataset.subject_ids
    split = subject_level_split(dataset.subject_ids, (0.5, 0.0, 0.5), seed=0, groups=dataset.groups)
    assert split["val"] == [] and split["train"] and split["test"]


def test_two_writers_of_one_cold_cache_entry_both_succeed(trusted_root, tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    barrier = threading.Barrier(2, timeout=60)
    savez = np.savez

    def savez_then_wait(*args, **kwargs):
        savez(*args, **kwargs)
        barrier.wait()  # both writers now hold a finished temporary file; neither has renamed it yet

    monkeypatch.setattr(np, "savez", savez_then_wait)
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(_dataset(trusted_root, cache_dir=cache).load, "263R") for _ in range(2)]
        cases = [future.result() for future in futures]
    assert [p.name for p in cache.iterdir()] == ["263R_GT_estimated_masksUS_ds1.npz"]
    assert np.array_equal(cases[0].sweep.images, cases[1].sweep.images)
    monkeypatch.undo()
    cached = _dataset(trusted_root, cache_dir=cache).load("263R")
    assert "cache" in cached.reference_intensity_volume.metadata
    assert np.array_equal(cached.sweep.images, cases[0].sweep.images)


def test_failed_cache_write_leaves_no_partial_entry(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        save_npz_atomically(tmp_path / "entry.npz", values=np.arange(3))
    assert not list(tmp_path.iterdir())
