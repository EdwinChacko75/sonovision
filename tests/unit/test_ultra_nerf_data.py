"""Source format, physical sampling and corruption tests without external datasets."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from skimage.io import imsave

from sonovision.data.datasets import ultra_nerf as module
from sonovision.data.io import load_sweep, load_volume
from sonovision.data.types import SweepValidationError
from sonovision.geometry.transforms import frame_pixel_centers_world, make_pose, rotation_matrix
from sonovision.pipeline import run_case
from sonovision.recon.compounding import CompoundingReconstructor


def git(directory, *args):
    return subprocess.check_output(["git", *args], cwd=directory, text=True).strip()


@pytest.fixture
def example_source(tmp_path, monkeypatch):
    """Small invented format fixture; no real binary assets or labels enter Git."""
    source = tmp_path / "source"
    source.mkdir()
    git(source, "init", "-q")
    git(source, "config", "user.email", "fixture@example.invalid")
    git(source, "config", "user.name", "Test Fixture")
    monkeypatch.setattr(module, "SOURCE_SHAPE", (6, 8, 10))
    (source / "LICENSE").write_text("fixture license evidence")
    monkeypatch.setattr(module, "EVIDENCE", {"LICENSE": module.sha256(source / "LICENSE")})
    for sweep in module.SWEEPS:
        folder = source / "data" / "synthetic_testing" / sweep
        (folder / "images").mkdir(parents=True)
        images = np.random.default_rng(12).integers(0, 256, module.SOURCE_SHAPE, dtype=np.uint8)
        poses = np.stack([make_pose(rotation_matrix("z", 0.3), [3, -5, i]) for i in range(len(images))])
        np.save(folder / "images.npy", images)
        np.save(folder / "poses.npy", poses.astype(np.float32))
        for i, image in enumerate(images):
            imsave(folder / "images" / f"{i}.png", image, check_contrast=False)
    git(source, "add", ".")
    git(source, "commit", "-qm", "invented format fixture")
    monkeypatch.setattr(module, "SOURCE_REVISION", git(source, "rev-parse", "HEAD"))
    monkeypatch.setattr(
        module,
        "ASSETS",
        {
            f"{s}/{n}.npy": module.sha256(source / "data/synthetic_testing" / s / f"{n}.npy")
            for s in module.SWEEPS
            for n in ("images", "poses")
        },
    )
    return source


def prepare(tmp_path, example_source):
    destination = tmp_path / "prepared"
    report = module.prepare_examples(example_source, destination)
    return destination, report


@pytest.mark.parametrize("axis,angle", [("z", 0.7), ("x", -0.3), ("y", 1.1)])
def test_canonical_coordinates_match_upstream_centred_rays_and_inclusive_depth(axis, angle):
    raw = make_pose(rotation_matrix(axis, angle), [12, -30, 70])[None]
    canonical, spacing = module.canonical_geometry(raw, (7, 8), 80, 140)
    points = frame_pixel_centers_world(canonical[0], (7, 8), spacing)
    rows, columns = np.meshgrid(np.arange(7), np.arange(8), indexing="ij")
    local = np.stack([(columns - 4) * 10, rows * 140 / 6, np.zeros_like(rows)], -1)
    expected = local @ raw[0, :3, :3].T + raw[0, :3, 3]
    np.testing.assert_allclose(points, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(points[0, 4], raw[0, :3, 3], atol=1e-12)
    assert np.linalg.norm(points[-1, 4] - points[0, 4]) == pytest.approx(140)
    np.testing.assert_array_equal(raw[0, :3, 3], [12, -30, 70])  # no mutation or metre conversion


def test_prepare_load_preserves_images_and_groups_sweeps_without_references(tmp_path, example_source):
    destination, report = prepare(tmp_path, example_source)
    dataset = module.UltraNerfDataset(destination, sweeps=["l2", "r2"])
    case = dataset.load(module.SUBJECT)
    assert dataset.is_synthetic and dataset.subject_ids == [module.SUBJECT]
    assert case.reference_label_volume is None and case.reference_intensity_volume is None
    assert case.sweep.masks is None and case.sweep.labels is None
    assert len(case.sweep) == 12
    assert len(set(case.sweep.frame_ids)) == 12
    assert case.sweep.sweep_ids == ["l2"] * 6 + ["r2"] * 6
    assert report["source_frames"] == 12
    assert report["selected_frames"] == 6  # preparation explicitly defaults to r2
    assert report["independent_anatomical_calibration"] is False
    assert all(s["geometry_max_abs_error_mm"] < 1e-8 for s in report["sweeps"])
    source = np.load(example_source / "data/synthetic_testing/l2/images.npy")
    np.testing.assert_array_equal(case.sweep.images[:6], source.astype(np.float32) / 255)
    reduced = module.UltraNerfDataset(destination, frame_stride=2, sweeps=["l2", "r2"]).load(module.SUBJECT).sweep
    assert reduced.frame_ids == [f"{s}/{i:04d}" for s in module.SWEEPS for i in (0, 2, 4)]
    with pytest.raises(KeyError):
        dataset.load("new_patient")
    with pytest.raises(FileExistsError):
        module.prepare_examples(example_source, destination)


@pytest.mark.parametrize("fault", ["checksum", "missing_pose", "profile", "split_subject", "path", "evidence"])
def test_manifest_and_assets_reject_corruption(tmp_path, example_source, fault):
    destination, _ = prepare(tmp_path, example_source)
    manifest_path = destination / module.MANIFEST
    manifest = json.loads(manifest_path.read_text())
    if fault == "checksum":
        with (destination / "l2/images.npy").open("ab") as stream:
            stream.write(b"corruption")
    elif fault == "missing_pose":
        (destination / "r2/poses.npy").unlink()
    elif fault == "profile":
        manifest["geometry_profile"] = "guess_spacing"
    elif fault == "split_subject":
        manifest["subject_id"] = "l2_is_a_patient"
    elif fault == "path":
        manifest["sweeps"][0]["images"]["path"] = "../outside.npy"
    else:
        (destination / "source_evidence/LICENSE").write_text("changed source evidence")
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises((SweepValidationError, FileNotFoundError)):
        module.UltraNerfDataset(destination)


@pytest.mark.parametrize("fault", ["nonrigid", "nan_pose", "float_image", "wrong_count", "png_mismatch", "missing_png"])
def test_preparation_rejects_invalid_source_without_creating_output(tmp_path, example_source, monkeypatch, fault):
    folder = example_source / "data/synthetic_testing/r2"
    if fault in {"nonrigid", "nan_pose"}:
        poses = np.load(folder / "poses.npy")
        poses[0, 0, 0] = 2 if fault == "nonrigid" else np.nan
        np.save(folder / "poses.npy", poses)
    elif fault in {"float_image", "wrong_count"}:
        images = np.load(folder / "images.npy")
        images = images.astype(np.float32) if fault == "float_image" else images[:-1]
        np.save(folder / "images.npy", images)
    elif fault == "png_mismatch":
        imsave(folder / "images/0.png", np.zeros((8, 10), np.uint8), check_contrast=False)
    else:
        (folder / "images/0.png").unlink()
    # Commit a deliberately invalid fixture so semantic validation, not Git dirtiness, is exercised.
    git(example_source, "add", "-A")
    git(example_source, "commit", "-qm", "invalid fixture")
    monkeypatch.setattr(module, "SOURCE_REVISION", git(example_source, "rev-parse", "HEAD"))
    monkeypatch.setattr(
        module,
        "ASSETS",
        {
            f"{s}/{n}.npy": module.sha256(example_source / "data/synthetic_testing" / s / f"{n}.npy")
            for s in module.SWEEPS
            for n in ("images", "poses")
        },
    )
    with pytest.raises(SweepValidationError):
        module.prepare_examples(example_source, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_uncommitted_source_and_unknown_revision_rejected(tmp_path, example_source, monkeypatch):
    image = example_source / "data/synthetic_testing/l2/images.npy"
    with image.open("ab") as stream:
        stream.write(b"dirty")
    with pytest.raises(SweepValidationError, match="differ"):
        module.prepare_examples(example_source, tmp_path / "dirty")
    monkeypatch.setattr(module, "SOURCE_REVISION", "unknown")
    with pytest.raises(SweepValidationError, match="pinned"):
        module.prepare_examples(example_source, tmp_path / "unknown")


def test_sheared_sweep_is_preserved_quarantined_and_never_silently_repaired(tmp_path, example_source, monkeypatch):
    path = example_source / "data/synthetic_testing/l2/poses.npy"
    raw = np.load(path)
    raw[0, :3, 1] += 0.01 * raw[0, :3, 0]
    np.save(path, raw)
    git(example_source, "add", ".")
    git(example_source, "commit", "-qm", "fixture with source shear")
    monkeypatch.setattr(module, "SOURCE_REVISION", git(example_source, "rev-parse", "HEAD"))
    monkeypatch.setitem(module.ASSETS, "l2/poses.npy", module.sha256(path))
    destination, report = prepare(tmp_path, example_source)
    assert report["quarantined_sweeps"] == ["l2"]
    assert report["reconstruction_ready_sweeps"] == ["r2"]
    np.testing.assert_array_equal(np.load(destination / "l2/poses.npy"), raw)
    assert set(module.UltraNerfDataset(destination).load(module.SUBJECT).sweep.sweep_ids) == {"r2"}
    with pytest.raises(SweepValidationError, match="quarantined"):
        module.UltraNerfDataset(destination, sweeps=["l2", "r2"])


def test_hydra_adapter_runs_existing_pipeline_without_fabricating_references(tmp_path, example_source):
    destination, _ = prepare(tmp_path, example_source)
    configs = str(Path(__file__).resolve().parents[2] / "configs")
    with initialize_config_dir(version_base="1.3", config_dir=configs):
        cfg = compose(
            config_name="config",
            overrides=[
                "+experiment=ultra_nerf_liver_smoke",
                f"data.root={destination}",
                "data.frame_stride=1",
                "data.sweeps=[l2,r2]",
            ],
        )
    dataset = instantiate(cfg.data)
    result = run_case(
        dataset.load(module.SUBJECT),
        CompoundingReconstructor(method="nearest", grid_spacing_xyz=(4, 4, 4)),
        None,
        tmp_path / "run",
        withheld_fraction=0.2,
    )
    volume = load_volume(result.output_dir / "reconstruction.nii.gz")
    assert volume.grid.same_geometry(result.reconstruction.volume.grid)
    report = result.report
    assert report.metadata["synthetic"]
    assert report.get("withheld_ssim").defined
    assert not report.get("whole_organ_dice").defined
    fit = load_sweep(result.output_dir / "fitting.npz")
    held = load_sweep(result.output_dir / "withheld.npz")
    assert set(fit.frame_ids).isdisjoint(held.frame_ids)
    assert set(fit.sweep_ids) == {"l2", "r2"}
    assert "source_manifest" not in fit.metadata


def test_downsample_geometry_places_pixels_at_block_centres():
    raw = make_pose(rotation_matrix("y", 0.4), [5, 6, 7])[None]
    canonical, spacing = module.canonical_geometry(raw, (8, 12), 80, 139, downsample=4)
    assert spacing == pytest.approx((4 * 139 / 7, 4 * 80 / 12))
    points = frame_pixel_centers_world(canonical[0], (2, 3), spacing)
    rows, columns = np.meshgrid(np.arange(2) * 4 + 1.5, np.arange(3) * 4 + 1.5, indexing="ij")
    local = np.stack([(columns - 6) * 80 / 12, rows * 139 / 7, np.zeros_like(rows)], -1)
    np.testing.assert_allclose(points, local @ raw[0, :3, :3].T + raw[0, :3, 3], atol=1e-12)
    with pytest.raises(SweepValidationError, match="divide"):
        module.canonical_geometry(raw, (8, 12), 80, 139, downsample=5)


def test_dataset_options_downsample_depth_and_rigidity_tolerance(tmp_path, example_source):
    destination, _ = prepare(tmp_path, example_source)
    strict = module.UltraNerfDataset(destination, sweeps=["l2", "r2"])
    bench = module.UltraNerfDataset(destination, sweeps=["l2", "r2"], downsample=2, probe_depth_mm=139, rigid_atol=0.02)
    full, small = strict.load(module.SUBJECT).sweep, bench.load(module.SUBJECT).sweep
    assert small.frame_shape_hw == (4, 5) and len(small) == len(full)
    source = np.load(example_source / "data/synthetic_testing/l2/images.npy").astype(np.float32)
    np.testing.assert_allclose(small.images[:6], source.reshape(6, 4, 2, 5, 2).mean((2, 4)) / 255, atol=1e-7)
    assert small.spacing_rc == pytest.approx((2 * 139 / 7, 2 * 80 / 10))
    assert full.spacing_rc == pytest.approx((140 / 7, 80 / 10))
    assert small.metadata["rigid_atol"] == 0.02 and small.metadata["probe_depth_mm"] == 139
    assert small.subset([0, 1]).metadata["rigid_atol"] == 0.02
    report = bench.validate()
    assert report["downsample"] == 2 and all(s["rigid_atol"] == 0.02 for s in report["sweeps"])
    for bad in ({"downsample": 3}, {"downsample": 0}, {"probe_depth_mm": -1}, {"rigid_atol": 0}):
        with pytest.raises(ValueError):
            module.UltraNerfDataset(destination, **bad)


def test_rigidity_tolerance_admits_slightly_sheared_sweep_only_when_relaxed(tmp_path, example_source):
    poses_path = example_source / "data/synthetic_testing/l2/poses.npy"
    poses = np.load(poses_path)
    poses[:, 0, 0] += 0.008  # UltraNeRF-Studio l2 deviates by up to 0.010 from orthonormal
    np.save(poses_path, poses)
    git(example_source, "commit", "-qam", "sheared l2")
    import pytest as _pytest

    _pytest.MonkeyPatch().setattr(module, "SOURCE_REVISION", git(example_source, "rev-parse", "HEAD"))
    module.ASSETS["l2/poses.npy"] = module.sha256(poses_path)
    destination, report = prepare(tmp_path, example_source)
    assert report["quarantined_sweeps"] == ["l2"]
    with pytest.raises(SweepValidationError, match="quarantined"):
        module.UltraNerfDataset(destination, sweeps=["l2"])
    relaxed = module.UltraNerfDataset(destination, sweeps=["l2", "r2"], rigid_atol=0.02)
    assert relaxed.validate()["quarantined_sweeps"] == []
    assert relaxed.load(module.SUBJECT).sweep.metadata["rigid_atol"] == 0.02
