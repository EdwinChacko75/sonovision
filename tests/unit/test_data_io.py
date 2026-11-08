"""Physical metadata, provenance, dataset identity and corruption contracts."""

import json

import nibabel as nib
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from sonovision.data.datasets.base import SweepCase
from sonovision.data.datasets.manifest import (
    ManifestSweepDataset,
    load_split,
    save_split,
    validate_split,
    write_manifest,
)
from sonovision.data.datasets.synthetic import SyntheticSweepDataset
from sonovision.data.io import load_case, load_sweep, load_volume, save_case, save_sweep, save_volume
from sonovision.data.types import Sweep, SweepValidationError, Volume, VolumeGrid
from sonovision.geometry.transforms import rotation_matrix


def test_sweep_roundtrip_preserves_input_identity_and_physical_metadata(tmp_path, tiny_case):
    sweep = tiny_case.sweep
    path = tmp_path / "sweep.npz"
    save_sweep(sweep, path)
    restored = load_sweep(path)
    for field in ("images", "poses", "masks"):
        assert np.array_equal(getattr(restored, field), getattr(sweep, field))
    assert restored.spacing_rc == sweep.spacing_rc
    assert restored.frame_ids == sweep.frame_ids
    assert restored.sweep_ids == sweep.sweep_ids
    assert restored.pose_source == "simulated"
    assert restored.labels == sweep.labels
    assert restored.subject_id == sweep.subject_id
    assert restored.metadata["synthetic"] is True
    assert restored.metadata["config"]["seed"] == 7


@pytest.mark.parametrize("kind", ["intensity", "label"])
def test_nifti_roundtrip_rotated_anisotropic_grid(tmp_path, kind):
    grid = VolumeGrid((3, 4, 5), (0.7, 1.4, 2.3), (12.25, -4.5, 8.0), rotation_matrix("z", 0.6))
    array = np.arange(grid.n_voxels).reshape(grid.shape_zyx)
    array = array.astype(np.float32) / grid.n_voxels if kind == "intensity" else (array % 3).astype(np.uint8)
    labels = None if kind == "intensity" else {1: "organ", 2: "vessel"}
    volume = Volume(array, grid, kind=kind, labels=labels, metadata={"synthetic": True})
    path = tmp_path / f"{kind}.nii.gz"
    save_volume(volume, path)
    restored = load_volume(path)
    assert np.array_equal(restored.array, volume.array)
    assert restored.kind == kind
    assert restored.labels == labels
    assert restored.metadata == volume.metadata
    assert restored.grid.to_dict() == grid.to_dict()
    nifti = nib.load(path)
    index = np.array([2, 1, 1, 1])
    assert np.allclose((nifti.affine @ index)[:3], grid.index_to_world(index[:3]))
    assert nifti.get_fdata()[2, 1, 1] == array[1, 1, 2]


def test_nifti_rejects_affine_sidecar_disagreement(tmp_path):
    path = tmp_path / "volume.nii.gz"
    save_volume(Volume(np.zeros((3, 4, 5), np.float32), VolumeGrid((3, 4, 5), (1, 2, 3))), path)
    original = nib.load(path)
    affine = original.affine.copy()
    affine[0, 3] = 7.0
    changed = nib.Nifti1Image(np.asarray(original.dataobj), affine, header=original.header.copy())
    changed.set_sform(affine, code=1)
    changed.set_qform(affine, code=1)
    nib.save(changed, path)
    with pytest.raises(SweepValidationError, match="affine"):
        load_volume(path)


def test_nifti_large_world_origin_does_not_allow_relative_disagreement(tmp_path):
    path = tmp_path / "large_origin.nii.gz"
    grid = VolumeGrid((3, 4, 5), (0.7, 1.4, 2.3), (1000000.03, -2000000.02, 3000000.01))
    save_volume(Volume(np.zeros(grid.shape_zyx, np.float32), grid), path)
    # The JSON preserves the exact grid; NIfTI-1 stores its closest float32 affine.
    assert load_volume(path).grid.same_geometry(grid)
    original = nib.load(path)
    affine = original.affine.copy()
    affine[0, 3] += 0.5
    changed = nib.Nifti1Image(np.asarray(original.dataobj), affine, header=original.header.copy())
    # Explicit form writes avoid nibabel's own relative-affine constructor tolerance.
    changed.set_sform(affine, code=1)
    changed.set_qform(affine, code=1)
    nib.save(changed, path)
    assert nib.load(path).affine[0, 3] == affine[0, 3]
    with pytest.raises(SweepValidationError, match="affine"):
        load_volume(path)


def test_sweep_missing_geometry_not_inferred(tmp_path, tiny_case):
    path = tmp_path / "sweep.npz"
    save_sweep(tiny_case.sweep, path)
    sidecar = path.with_name(path.name + ".json")
    record = json.loads(sidecar.read_text())
    del record["spacing_rc"]
    sidecar.write_text(json.dumps(record))
    with pytest.raises(SweepValidationError, match="spacing_rc"):
        load_sweep(path)
    save_sweep(tiny_case.sweep, path)
    np.savez(path, images=tiny_case.sweep.images)
    with pytest.raises(SweepValidationError, match="poses"):
        load_sweep(path)


def test_sweep_corrupt_images_rejected(tmp_path, tiny_case):
    path = tmp_path / "sweep.npz"
    save_sweep(tiny_case.sweep, path)
    images = tiny_case.sweep.images.copy()
    images[0, 0, 0] = np.nan
    np.savez(path, images=images, poses=tiny_case.sweep.poses)
    with pytest.raises(SweepValidationError, match="NaN"):
        load_sweep(path)


def test_case_references_separate_roundtrip(tmp_path, tiny_case):
    case = SweepCase(tiny_case.sweep, tiny_case.label_volume, tiny_case.intensity_volume, {"synthetic": True})
    save_case(case, tmp_path)
    restored = load_case(tmp_path)
    assert np.array_equal(restored.reference_label_volume.array, tiny_case.label_volume.array)
    assert np.array_equal(restored.reference_intensity_volume.array, tiny_case.intensity_volume.array)
    assert not hasattr(restored.sweep, "reference_label_volume")
    assert restored.metadata == case.metadata


def test_subject_manifest_and_splits(tmp_path, tiny_case):
    def with_id(subject):
        old = tiny_case.sweep
        sweep = Sweep(old.images, old.poses, old.spacing_rc, subject, labels=old.labels, metadata={"synthetic": True})
        return SweepCase(sweep)

    manifest = write_manifest([with_id("subject_b"), with_id("subject_a"), with_id("subject_c")], tmp_path)
    dataset = ManifestSweepDataset(manifest)
    assert dataset.subject_ids == ["subject_a", "subject_b", "subject_c"]
    assert dataset.is_synthetic
    assert dataset.load("subject_a").subject_id == "subject_a"
    with pytest.raises(KeyError):
        dataset.load("unknown")
    split = save_split(tmp_path / "split.json", dataset.subject_ids, seed=14)
    assert split == load_split(tmp_path / "split.json", dataset.subject_ids)
    assert all(len(ids) == 1 for ids in split.values())
    assert split == save_split(tmp_path / "same.json", list(reversed(dataset.subject_ids)), seed=14)
    with pytest.raises(SweepValidationError, match="exactly once"):
        validate_split({"train": ["subject_a"], "val": ["subject_a"], "test": ["subject_c"]}, dataset.subject_ids)
    with pytest.raises(SweepValidationError, match="inventory"):
        load_split(tmp_path / "split.json", ["subject_a"])


def test_manifest_rejects_traversal_and_duplicate_subjects(tmp_path, tiny_case):
    case = SweepCase(tiny_case.sweep)
    with pytest.raises(SweepValidationError, match="duplicate"):
        write_manifest([case, case], tmp_path)
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "format": "sonovision.dataset",
                "name": "bad",
                "subjects": [{"subject_id": "s", "case_directory": "../outside"}],
            }
        )
    )
    with pytest.raises(SweepValidationError, match="inside"):
        ManifestSweepDataset(path)


def test_hydra_synthetic_tiny_is_deterministic(tmp_path):
    from pathlib import Path

    configs = str(Path(__file__).resolve().parents[2] / "configs")
    with initialize_config_dir(version_base="1.3", config_dir=configs):
        cfg = compose(config_name="config", overrides=["data=synthetic_tiny"])
        dataset = instantiate(cfg.data)
    assert isinstance(dataset, SyntheticSweepDataset)
    persisted = dataset.load(dataset.subject_ids[0])
    save_case(persisted, tmp_path / "hydra_case")
    restored = load_case(tmp_path / "hydra_case")
    assert np.array_equal(restored.sweep.images, persisted.sweep.images)
    assert len(dataset) == 3
    case = dataset.load(dataset.subject_ids[0])
    again = dataset.load(dataset.subject_ids[0])
    other = dataset.load(dataset.subject_ids[1])
    assert case.sweep.images.shape == (24, 40, 48)
    assert np.array_equal(case.sweep.images, again.sweep.images)
    assert not np.array_equal(case.sweep.images, other.sweep.images)
    assert case.reference_label_volume.kind == "label"
    with pytest.raises(KeyError):
        dataset.load("unknown")
