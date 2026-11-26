"""Reslicing real volumes into posed frames, NIfTI geometry, and grouped splits."""

import nibabel as nib
import numpy as np
import pytest

from sonovision.data import reslice
from sonovision.data.datasets.base import subject_level_split
from sonovision.data.synthetic import SweepSpec
from sonovision.data.types import SweepValidationError, Volume, VolumeGrid
from sonovision.geometry.transforms import frame_pixel_centers_world, resample_plane, sample_volume_at_world_points


def _affine(spacing, origin, flip_x=False):
    affine = np.diag([*spacing, 1.0])
    if flip_x:
        affine[0, 0] *= -1
    affine[:3, 3] = origin
    return affine


def test_grid_from_affine_keeps_spacing_origin_and_flipped_direction():
    grid = reslice.grid_from_affine(_affine((0.3, 0.4, 0.5), (-10.0, 5.0, 2.0), flip_x=True), (20, 30, 40))
    assert grid.shape_zyx == (40, 30, 20)
    assert np.allclose(grid.spacing_xyz, (0.3, 0.4, 0.5))
    assert np.allclose(grid.origin_xyz, (-10.0, 5.0, 2.0))
    assert np.allclose(grid.direction, np.diag([-1.0, 1.0, 1.0]))
    # Index (1,0,0) moves towards -x in world under the flipped axis.
    assert np.allclose(grid.index_to_world(np.array([1.0, 0.0, 0.0])), (-10.3, 5.0, 2.0))


def test_grid_from_affine_rejects_shear():
    affine = _affine((1.0, 1.0, 1.0), (0.0, 0.0, 0.0))
    affine[0, 1] = 0.2
    with pytest.raises(SweepValidationError, match="sheared"):
        reslice.grid_from_affine(affine, (4, 4, 4))


@pytest.fixture
def kidney_nifti(tmp_path):
    """Invented uint8 volume + 0/255 mask with a non-trivial affine; no real data in Git."""
    rng = np.random.default_rng(3)
    shape_xyz = (24, 20, 16)
    image = rng.integers(0, 256, shape_xyz, dtype=np.uint8)
    mask = np.zeros(shape_xyz, dtype=np.uint8)
    mask[6:18, 5:15, 4:12] = 255
    affine = _affine((0.5, 0.6, 0.7), (3.0, -4.0, 10.0), flip_x=True)
    nib.save(nib.Nifti1Image(image, affine), tmp_path / "us.nii.gz")
    nib.save(nib.Nifti1Image(mask, affine), tmp_path / "mask.nii.gz")
    return tmp_path, image, mask


def test_nifti_loaders_scale_remap_and_share_geometry(kidney_nifti):
    root, image, mask = kidney_nifti
    intensity = reslice.load_nifti_intensity(root / "us.nii.gz")
    labels = reslice.load_nifti_labels(root / "mask.nii.gz", {255: 1}, {1: "kidney"})
    assert intensity.kind == "intensity" and intensity.array.dtype == np.float32
    assert np.allclose(intensity.array, image.transpose(2, 1, 0) / 255)
    assert intensity.metadata["intensity_scaling"] == "uint8/255"
    assert labels.kind == "label" and set(np.unique(labels.array)) == {0, 1}
    assert np.array_equal(labels.array, (mask.transpose(2, 1, 0) > 0).astype(np.uint8))
    assert labels.grid.same_geometry(intensity.grid)
    with pytest.raises(SweepValidationError, match="unmapped"):
        reslice.load_nifti_labels(root / "mask.nii.gz", {7: 1}, {1: "kidney"})
    # Float masks: integer-valued with numerical noise is accepted; interpolated values are not.
    affine = _affine((0.5, 0.6, 0.7), (3.0, -4.0, 10.0), flip_x=True)
    noisy = (mask > 0).astype(np.float32)
    noisy[0, 0, 0] = 3e-14
    nib.save(nib.Nifti1Image(noisy, affine), root / "float_mask.nii.gz")
    assert np.array_equal(
        reslice.load_nifti_labels(root / "float_mask.nii.gz", {1: 1}, {1: "kidney"}).array, labels.array
    )
    noisy[1, 1, 1] = 0.4
    nib.save(nib.Nifti1Image(noisy, affine), root / "interp_mask.nii.gz")
    with pytest.raises(SweepValidationError, match="non-integer"):
        reslice.load_nifti_labels(root / "interp_mask.nii.gz", {1: 1}, {1: "kidney"})


def test_reslice_sweep_masks_match_reference_at_every_pose(kidney_nifti):
    root, _, _ = kidney_nifti
    intensity = reslice.load_nifti_intensity(root / "us.nii.gz")
    labels = reslice.load_nifti_labels(root / "mask.nii.gz", {255: 1}, {1: "kidney"})
    frame = reslice.FrameSpec(shape_hw=(12, 10), spacing_rc=(0.6, 0.6), probe_offset_mm=1.0)
    specs = [
        SweepSpec(kind="linear", n_frames=5, extent_mm=6.0),
        SweepSpec(kind="fan", n_frames=4, angle_deg=30, azimuth_deg=45),
    ]
    sweep = reslice.reslice_sweep(intensity, labels, specs, frame, "s1", dataset="unit")
    assert sweep.n_frames == 9 and sweep.frame_shape_hw == (12, 10) and sweep.has_masks
    assert sweep.sweep_ids[:5] == ["linear0"] * 5 and sweep.sweep_ids[5:] == ["fan1"] * 4
    assert sweep.metadata["synthetic"] is False and sweep.metadata["acquisition"] == reslice.ACQUISITION
    assert sweep.labels == {1: "kidney"} and sweep.pose_source == "simulated"
    # Masks are exactly the reference label resampled at the recorded poses; images are untouched samples.
    for i, pose in enumerate(sweep.poses):
        expected_mask = resample_plane(labels, pose, frame.shape_hw, frame.spacing_rc, mode="nearest", fill_value=0)
        assert np.array_equal(sweep.masks[i], expected_mask)
        pts = frame_pixel_centers_world(pose, frame.shape_hw, frame.spacing_rc)
        assert np.allclose(sweep.images[i], sample_volume_at_world_points(intensity, pts, mode="linear"), atol=1e-6)
    assert any(m.any() for m in sweep.masks), "sweeps placed around the foreground must cut through it"
    assert len(sweep.metadata["frame_valid_fraction"]) == 9
    assert all(0.0 <= v <= 1.0 for v in sweep.metadata["frame_valid_fraction"])


def test_frame_validity_marks_pixels_outside_the_volume():
    grid = VolumeGrid((10, 10, 10), (1.0, 1.0, 1.0))
    pose = np.eye(4)
    pose[:3, 3] = (-2.0, 0.0, 3.0)  # columns start 2 mm left of the volume
    valid = reslice.frame_validity(grid, pose, (4, 8), (1.0, 1.0))
    assert valid.shape == (4, 8)
    assert not valid[:, :2].any() and valid[:, 2:].all()


def test_reslice_requires_matching_grids_and_foreground():
    grid = VolumeGrid((8, 8, 8), (1.0, 1.0, 1.0))
    intensity = Volume(np.zeros((8, 8, 8), np.float32), grid)
    empty = Volume(np.zeros((8, 8, 8), np.uint8), grid, kind="label", labels={1: "x"})
    frame = reslice.FrameSpec(shape_hw=(4, 4), spacing_rc=(1.0, 1.0))
    with pytest.raises(SweepValidationError, match="foreground"):
        reslice.reslice_sweep(intensity, empty, [SweepSpec(n_frames=2)], frame, "s", dataset="unit")
    other = Volume(np.zeros((8, 8, 8), np.uint8), VolumeGrid((8, 8, 8), (2.0, 2.0, 2.0)), kind="label")
    with pytest.raises(SweepValidationError, match="one physical grid"):
        reslice.reslice_sweep(intensity, other, [SweepSpec(n_frames=2)], frame, "s", dataset="unit")


def test_grouped_split_keeps_patients_together_and_covers_everyone():
    subjects = [f"p{p:02d}_{side}" for p in range(12) for side in ("L", "R")][:-3]
    groups = {s: s.split("_")[0] for s in subjects}
    split = subject_level_split(subjects, (0.6, 0.2, 0.2), seed=4, groups=groups)
    assert sorted(s for ids in split.values() for s in ids) == sorted(subjects)
    for name in ("train", "val", "test"):
        assert split[name], name
        patients = {groups[s] for s in split[name]}
        others = {groups[s] for other, ids in split.items() if other != name for s in ids}
        assert not patients & others
    assert split == subject_level_split(subjects, (0.6, 0.2, 0.2), seed=4, groups=groups)
    with pytest.raises(ValueError, match="cover every subject"):
        subject_level_split(subjects, groups={subjects[0]: "p00"})
    few = subject_level_split(["a_L", "a_R", "b_L"], groups={"a_L": "a", "a_R": "a", "b_L": "b"})
    assert few["train"] == [] and few["val"] == [] and sorted(few["test"]) == ["a_L", "a_R", "b_L"]
