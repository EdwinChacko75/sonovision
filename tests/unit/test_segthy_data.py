"""SegThy adapter on an invented miniature layout (no volunteer data in Git), with parity against bench/segthy.py."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from sonovision.data.datasets import segthy as module
from sonovision.data.datasets.base import subject_level_split
from sonovision.data.synthetic import SweepSpec
from sonovision.data.types import SweepValidationError
from sonovision.pipeline import run_case
from sonovision.recon.compounding import CompoundingReconstructor

REPO = Path(__file__).resolve().parents[2]
EXPERT = ("004_P1_1_left", "004_P1_2_right", "011_P2_1_left", "019_P1_3_right")
NETWORK = ("005_P2_3_left", "021_P1_1_right")  # the first is one of the misnamed label files


def _volume(rng, shape, affine, labels=False):
    if labels:
        array = np.zeros(shape, dtype=np.uint8)
        array[3:9, 2:10, 2:7] = 1
        array[1:3, 1:4, 1:3] = 4  # carotid stored as 4
        array[9:11, 8:11, 5:8] = 5  # jugular stored as 5
    else:
        array = rng.integers(0, 248, shape, dtype=np.uint8)
    return nib.Nifti1Image(array, affine)


@pytest.fixture
def segthy_root(tmp_path):
    root = tmp_path / "US_volunteer_dataset"
    rng = np.random.default_rng(11)
    shape = (12, 16, 10)  # x, y, z voxels (NIfTI order)
    for source, cases in (("ground_truth_data", EXPERT), ("network_results", NETWORK)):
        (root / source / "US").mkdir(parents=True)
        (root / source / "US_thyroid_label").mkdir(parents=True)
        for n, case in enumerate(cases):
            affine = np.diag([-0.5, -0.5, 0.5, 1.0])  # flipped x/y like the real release
            affine[:3, 3] = (3.0 + n, -7.0, 2.0)
            nib.save(_volume(rng, shape, affine), root / source / "US" / f"{case}_US.nii.gz")
            label_name = module.LABEL_TYPOS.get(case, case)
            nib.save(
                _volume(rng, shape, affine, labels=True), root / source / "US_thyroid_label" / f"{label_name}.nii.gz"
            )
    return root


def _dataset(root, **kwargs):
    return module.SegThyDataset(root, cache_dir=root.parent / "cache", **kwargs)


def test_discovers_cases_maps_typos_groups_volunteers(segthy_root):
    expert = _dataset(segthy_root)
    assert expert.subject_ids == sorted(EXPERT)
    assert expert.groups == {c: c[:3] for c in EXPERT} and expert.volunteers == ["004", "011", "019"]
    assert expert.reference_labels_trainable and expert.labels == {1: "thyroid", 2: "carotid_artery", 3: "jugular_vein"}
    network = _dataset(segthy_root, source="network")
    assert network.subject_ids == sorted(NETWORK)
    assert network.label_path("005_P2_3_left").name == "005_P2_3_lett.nii.gz"
    assert subject_level_split(expert.subject_ids, (0.5, 0.25, 0.25), 0, expert.groups)
    with pytest.raises(KeyError):
        _dataset(segthy_root, subjects=["999_P1_1_left"])
    with pytest.raises(ValueError, match="source"):
        _dataset(segthy_root, source="guess")
    with pytest.raises(SweepValidationError, match="layout"):
        module.SegThyDataset(segthy_root / "nope")
    for bad in ({"downsample": 0}, {"frame_step_mm": 0}, {"layout": "x"}, {"sweeps": ["coronal"]}):
        with pytest.raises(ValueError):
            _dataset(segthy_root, **bad)


def test_volumes_scale_by_247_downsample_and_merge_vessel_labels(segthy_root):
    dataset = _dataset(segthy_root, downsample=2)
    case = dataset.load("004_P1_1_left")
    intensity, labels = case.reference_intensity_volume, case.reference_label_volume
    assert intensity.shape_zyx == (5, 8, 6) and labels.shape_zyx == (5, 8, 6)
    assert intensity.grid.spacing_xyz == pytest.approx((1.0, 1.0, 1.0))
    raw = np.asanyarray(nib.load(segthy_root / "ground_truth_data/US/004_P1_1_left_US.nii.gz").dataobj)
    expected = raw[:12, :16, :10].astype(np.float32).reshape(6, 2, 8, 2, 5, 2).mean((1, 3, 5)) / 247.0
    np.testing.assert_allclose(intensity.array, expected.transpose(2, 1, 0), atol=1e-6)
    assert set(np.unique(labels.array).tolist()) <= {0, 1, 2, 3}
    assert (labels.array == 2).any() and (labels.array == 3).any()  # 4 -> 2, 5 -> 3
    assert case.metadata["volunteer"] == "004" and case.metadata["lobe"] == "left"
    assert case.sweep.metadata["intensity_divisor"] == 247.0
    cached = _dataset(segthy_root, downsample=2).load("004_P1_1_left")
    np.testing.assert_array_equal(cached.reference_intensity_volume.array, intensity.array)
    assert "cache" in cached.reference_intensity_volume.metadata
    dtype_scaled = _dataset(segthy_root, downsample=2, intensity_divisor=None).load("004_P1_1_left")
    np.testing.assert_allclose(dtype_scaled.reference_intensity_volume.array, intensity.array * 247 / 255, atol=1e-6)


@pytest.mark.parametrize("source", ["image", "label"])
def test_cache_invalidates_same_size_same_timestamp_corrections(segthy_root, tmp_path, source):
    dataset = _dataset(segthy_root, downsample=1)
    case = EXPERT[0]
    path = dataset.image_path(case) if source == "image" else dataset.label_path(case)
    original = path.read_bytes()
    image = nib.load(path)
    corrected = np.asanyarray(image.dataobj).copy()
    if source == "image":
        corrected = 247 - corrected
    else:
        corrected[0, 0, 0] = 1
    replacement = tmp_path / "corrected.nii.gz"
    nib.save(nib.Nifti1Image(corrected, image.affine), replacement)
    payload = replacement.read_bytes()
    size = max(len(original), len(payload))
    path.write_bytes(original.ljust(size, b"\0"))
    first = dataset._volumes(case)
    timestamp = path.stat().st_mtime_ns
    path.write_bytes(payload.ljust(size, b"\0"))
    os.utime(path, ns=(timestamp, timestamp))
    actual = dataset._volumes(case)
    expected = module.SegThyDataset(segthy_root, downsample=1)._volumes(case)
    assert path.stat().st_size == size and path.stat().st_mtime_ns == timestamp
    assert any(not np.array_equal(a.array, b.array) for a, b in zip(first, actual, strict=True))
    for cached, fresh in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(cached.array, fresh.array)


def test_axis_aligned_sweeps_match_bench_loader(segthy_root, monkeypatch):
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    bench = pytest.importorskip("bench.segthy")
    monkeypatch.setattr(
        bench, "ROOTS", {"expert": segthy_root / "ground_truth_data", "network": segthy_root / "network_results"}
    )
    for source, case, ds in (("expert", "011_P2_1_left", 2), ("network", "005_P2_3_left", 2)):
        ours = _dataset(segthy_root, source=source, downsample=ds, frame_step_mm=1.0).load(case).sweep
        his, his_labels = bench.load_case(case, downsample=ds, frame_step_mm=1.0, source=source)
        assert ours.frame_shape_hw == his.frame_shape_hw and len(ours) == len(his)
        assert ours.sweep_ids == his.sweep_ids
        np.testing.assert_allclose(ours.images, his.images, atol=1e-6)
        np.testing.assert_array_equal(ours.masks, his.masks)
        np.testing.assert_allclose(ours.poses, his.poses, atol=1e-12)  # index world: identical coordinates
        affine_world = _dataset(segthy_root, source=source, downsample=ds, world="affine").load(case).sweep
        np.testing.assert_allclose(affine_world.images, his.images, atol=1e-6)
        assert np.abs(affine_world.poses[:, :3, 3] - his.poses[:, :3, 3]).max() > 0
        np.testing.assert_array_equal(ours.labels and sorted(ours.labels), sorted(his_labels.labels))


def test_trajectory_layout_and_pipeline_run(segthy_root, tmp_path):
    dataset = _dataset(
        segthy_root,
        downsample=2,
        layout="trajectories",
        sweeps=[SweepSpec(kind="linear", n_frames=5, extent_mm=4.0)],
        frame={"shape_hw": (8, 6), "spacing_rc": (1.0, 1.0), "probe_offset_mm": 0.5},
    )
    case = dataset.load("019_P1_3_right")
    assert len(case.sweep) == 5 and case.sweep.frame_shape_hw == (8, 6) and case.sweep.masks is not None
    axis = _dataset(segthy_root, downsample=2, sweeps=["sagittal"]).load("019_P1_3_right")
    result = run_case(axis, CompoundingReconstructor(grid_spacing_xyz=(1, 1, 1)), None, tmp_path, withheld_fraction=0.2)
    names = {m.name for m in result.report.metrics}
    assert {"withheld_psnr", "reference/ssim", "withheld_dice"} <= names
    assert result.report.metadata["intensity_reference"]


def test_hydra_configs_compose(segthy_root, tmp_path):
    with initialize_config_dir(version_base=None, config_dir=str(REPO / "configs")):
        for name in ("segthy", "segthy_network"):
            cfg = compose(
                config_name="config",
                overrides=[f"data={name}", f"paths.raw_dir={segthy_root.parent}", f"paths.cache_dir={tmp_path}"],
            )
            (segthy_root.parent / "segthy").mkdir(exist_ok=True)
            cfg.data.root = str(segthy_root)
            dataset = instantiate(cfg.data)
            assert dataset.source == ("network" if name.endswith("network") else "expert")
            assert dataset.downsample == 4 and dataset.layout == "axis_aligned"


def test_trajectories_layout_rejects_axis_names(segthy_root):
    with pytest.raises(ValueError, match="trajectories layout needs sweep specifications"):
        _dataset(segthy_root, layout="trajectories", sweeps=["sagittal"])
