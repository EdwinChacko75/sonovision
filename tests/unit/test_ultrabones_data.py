"""UltraBones100k adapter on an invented miniature record (no released frames in Git)."""

from __future__ import annotations

import csv
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import trimesh
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from scipy.spatial.transform import Rotation
from skimage.io import imsave

from sonovision.data.datasets import ultrabones as module
from sonovision.data.datasets.base import subject_level_split
from sonovision.data.types import SweepValidationError, Volume, VolumeGrid
from sonovision.eval.metrics import dice
from sonovision.geometry.resample import resample_reference
from sonovision.geometry.transforms import frame_pixel_centers_world
from sonovision.pipeline import run_case
from sonovision.recon.compounding import CompoundingReconstructor

REPO = Path(__file__).resolve().parents[2]
H, W = module.SOURCE_SHAPE_HW
N_FRAMES = 12
BONE_CENTRE = (-45.0, 70.0, 232.0)


def authors_pixels_to_world(row: dict, cols: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Verbatim port of the authors' 3D_reconstruction_from_US.py chain for one frame."""
    t_tracking = np.eye(4)
    t_tracking[:3, :3] = Rotation.from_euler(
        "xyz", [row["euler_x"], row["euler_y"], row["euler_z"]], degrees=True
    ).as_matrix()
    t_tracking[:3, 3] = [row["x"], row["y"], row["z"]]
    calibration = np.eye(4)
    calibration[:3, :3] = Rotation.from_euler("xyz", module.CALIBRATION_EULER, degrees=True).as_matrix()
    calibration[:3, 3] = module.CALIBRATION_T
    t_scale = np.eye(4)
    t_scale[0, 0] = t_scale[1, 1] = module.PIXEL_MM
    pixels = np.stack([cols + 0.5, rows + 0.5, np.zeros_like(cols, float), np.ones_like(cols, float)], 1).T
    return ((t_tracking @ calibration @ t_scale) @ pixels).T[:, :3]


@pytest.fixture(scope="module")
def ultrabones_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("ultrabones") / "extracted"
    rng = np.random.default_rng(4)
    for specimen, records in (
        ("specimen01", {"fibula": ("record01", "record02"), "tibia": ("record03",)}),
        ("specimen02", {"fibula": ("record01",)}),
    ):
        ct = root / specimen / "CT_bone_segmentations"
        ct.mkdir(parents=True)
        box = trimesh.creation.box(extents=(20.0, 30.0, 60.0))
        box.apply_translation(BONE_CENTRE)  # inside the box the fixture's sweeps scan
        for name in ("fibula", "tibia", "foot", "CT_bone_model_merged"):
            box.export(ct / f"{name}.stl")
        for anatomy, names in records.items():
            for record in names:
                rec = root / specimen / "ultrasound_records" / anatomy / record
                for sub in ("UltrasoundImages", "Labels", "Labels_full"):
                    (rec / sub).mkdir(parents=True)
                with (rec / "tracking.csv").open("w", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(
                        [
                            "timestamp",
                            "space_factor",
                            "x",
                            "y",
                            "z",
                            "euler_x",
                            "euler_y",
                            "euler_z",
                            "x_optimized",
                            "y_optimized",
                            "z_optimized",
                            "euler_x_optimized",
                            "euler_y_optimized",
                            "euler_z_optimized",
                            "width",
                            "height",
                        ]
                    )
                    for i in range(N_FRAMES):
                        stamp = 1000 + 47 * i
                        pose = [100.0, 50.0 + 2.0 * i, 200.0, -80.0 + 0.5 * i, -8.0, 85.0]
                        optimised = [v + 0.25 for v in pose]
                        writer.writerow([stamp, module.PIXEL_MM, *pose, *optimised, W, H])
                        image = rng.integers(0, 236, (H, W), dtype=np.uint8)
                        label = np.zeros((H, W), np.uint8)
                        label[400 + i, 300:600] = 255  # a one-pixel bone line, like the released Labels
                        full = np.zeros((H, W), np.uint8)
                        full[398 + i : 403 + i, 300:600] = 255
                        imsave(rec / "UltrasoundImages" / f"{stamp}.png", image, check_contrast=False)
                        imsave(rec / "Labels" / f"{stamp}_label.png", label, check_contrast=False)
                        imsave(rec / "Labels_full" / f"{stamp}_label.png", full, check_contrast=False)
    return root


def _dataset(root, **kwargs):
    return module.UltraBonesDataset(root, cache_dir=root.parent / "cache", **kwargs)


def test_discovery_groups_and_validation(ultrabones_root):
    dataset = _dataset(ultrabones_root)
    assert dataset.subject_ids == [
        "specimen01_fibula_record01",
        "specimen01_fibula_record02",
        "specimen01_tibia_record03",
        "specimen02_fibula_record01",
    ]
    assert dataset.groups["specimen01_tibia_record03"] == "specimen01" and dataset.specimens == [
        "specimen01",
        "specimen02",
    ]
    assert dataset.reference_labels_trainable and not dataset.is_synthetic and dataset.labels == {1: "bone"}
    assert _dataset(ultrabones_root, specimens=["specimen02"]).subject_ids == ["specimen02_fibula_record01"]
    assert _dataset(ultrabones_root, anatomies=["tibia"]).subject_ids == ["specimen01_tibia_record03"]
    assert subject_level_split(dataset.subject_ids, (0.5, 0.0, 0.5), 0, dataset.groups)
    with pytest.raises(KeyError):
        _dataset(ultrabones_root, specimens=["specimen09"])
    with pytest.raises(KeyError):
        _dataset(ultrabones_root, subjects=["specimen01_foot_record09"])
    for bad in (
        {"poses": "guess"},
        {"frame_labels": "x"},
        {"downsample": 0},
        {"reference": "ct"},
        {"anatomies": ["femur"]},
    ):
        with pytest.raises(ValueError):
            _dataset(ultrabones_root, **bad)
    with pytest.raises(SweepValidationError):
        module.UltraBonesDataset(ultrabones_root / "nope")


def test_second_tracking_schema_without_frame_size_columns(ultrabones_root, tmp_path):
    """Specimens 2-14 ship tracking.csv with file_path/sweep_index/error and no width/height columns."""
    root = tmp_path / "extracted"
    shutil.copytree(ultrabones_root, root)
    path = root / "specimen02/ultrasound_records/fibula/record01/tracking.csv"
    rows = list(csv.DictReader(path.open()))
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        pose = ["x", "y", "z", "euler_x", "euler_y", "euler_z"]
        writer.writerow(
            ["timestamp", "file_path", "sweep_index", "space_factor", *pose, "error", *[f"{k}_optimized" for k in pose]]
        )
        for row in rows:
            values = [row[k] for k in pose]
            optimised = [row[f"{k}_optimized"] for k in pose]
            writer.writerow(
                [row["timestamp"], f"{row['timestamp']}.png", 1, row["space_factor"], *values, 0.42, *optimised]
            )
    for poses in ("tracked", "optimized"):
        expected = _dataset(ultrabones_root, poses=poses).load("specimen02_fibula_record01").sweep
        loaded = module.UltraBonesDataset(root, cache_dir=None, poses=poses).load("specimen02_fibula_record01").sweep
        np.testing.assert_array_equal(loaded.poses, expected.poses)
        np.testing.assert_array_equal(loaded.images, expected.images)
        assert loaded.frame_ids == expected.frame_ids
    # A frame of the wrong size is still refused, now from the decoded image.
    imsave(
        root / "specimen02/ultrasound_records/fibula/record01/UltrasoundImages/1000.png",
        np.zeros((H // 2, W), np.uint8),
        check_contrast=False,
    )
    with pytest.raises(SweepValidationError, match="expected"):
        module.UltraBonesDataset(root, cache_dir=None).load("specimen02_fibula_record01")


def _rewrite_tracking(root, edit):
    """Rewrite specimen02 fibula record01's tracking.csv through ``edit(header, rows) -> (header, rows)``."""
    path = root / "specimen02/ultrasound_records/fibula/record01/tracking.csv"
    with path.open() as handle:
        header, *rows = list(csv.reader(handle))
    header, rows = edit(header, rows)
    with path.open("w", newline="") as handle:
        csv.writer(handle).writerows([header, *rows])


def _second_layout(header, rows):
    """The specimens 2-14 layout: file_path/sweep_index after the timestamp, error after the poses, no size."""
    names = [name for name in header if name not in ("width", "height")]
    split = names.index("euler_z") + 1
    out = []
    for row in rows:
        values = [row[header.index(name)] for name in names]
        out.append([values[0], f"{values[0]}.png", "1", *values[1:split], "0.42", *values[split:]])
    return [names[0], "file_path", "sweep_index", *names[1:split], "error", *names[split:]], out


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        # specimen-1 layout: a wrong frame size in the width/height columns is still refused
        (lambda h, r: (h, [[*row[:-1], "400"] for row in r]), "frame size"),
        # second layout: the space_factor that keeps specimens 10 and 11 out (0.057947 mm/px)
        (
            lambda h, r: (
                _second_layout(h, r)[0],
                [[*row[:3], "0.057947", *row[4:]] for row in _second_layout(h, r)[1]],
            ),
            "space_factor 0.057947",
        ),
        # a blank cell or a short row: a SweepValidationError naming the line, not a bare ValueError/TypeError
        (lambda h, r: (h, [r[0], [r[1][0], "", *r[1][2:]], *r[2:]]), "line 3 is malformed"),
        (lambda h, r: (h, [r[0], r[1][:5], *r[2:]]), "line 3 is malformed"),
    ],
    ids=["layout1-bad-height", "layout2-space-factor", "blank-cell", "short-row"],
)
def test_bad_tracking_rows_are_refused_as_validation_errors(ultrabones_root, tmp_path, edit, match):
    root = tmp_path / "extracted"
    shutil.copytree(ultrabones_root, root)
    _rewrite_tracking(root, edit)
    with pytest.raises(SweepValidationError, match=match):
        module.UltraBonesDataset(root, cache_dir=None).load("specimen02_fibula_record01")


def test_poses_reproduce_the_authors_pixel_to_world_chain(ultrabones_root):
    for downsample in (1, 4):
        sweep = (
            _dataset(ultrabones_root, downsample=downsample, subjects=["specimen01_fibula_record01"])
            .load("specimen01_fibula_record01")
            .sweep
        )
        rows = list(
            csv.DictReader((ultrabones_root / "specimen01/ultrasound_records/fibula/record01/tracking.csv").open())
        )
        for index in (0, N_FRAMES - 1):
            row = {k: float(v) for k, v in rows[index].items()}
            points = frame_pixel_centers_world(sweep.poses[index], sweep.frame_shape_hw, sweep.spacing_rc)
            h, w = sweep.frame_shape_hw
            r, c = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
            # retained pixel (r', c') is the mean of source block [r'd, r'd+d) x [c'd, c'd+d): centre at offset (d-1)/2
            expected = authors_pixels_to_world(
                row, (c * downsample + (downsample - 1) / 2).ravel(), (r * downsample + (downsample - 1) / 2).ravel()
            )
            np.testing.assert_allclose(points.reshape(-1, 3), expected, atol=1e-9)
        assert sweep.spacing_rc == pytest.approx((module.PIXEL_MM * downsample,) * 2)
        assert sweep.pose_source == "tracked" and sweep.metadata["acquisition"] == "tracked_freehand"


def test_frames_masks_cache_and_optimised_poses(ultrabones_root):
    dataset = _dataset(ultrabones_root, downsample=4, frame_stride=3)
    case = dataset.load("specimen01_fibula_record02")
    sweep = case.sweep
    assert len(sweep) == 4 and sweep.frame_shape_hw == (H // 4, W // 4)
    assert sweep.frame_ids == ["1000", "1141", "1282", "1423"] and set(sweep.sweep_ids) == {"record02"}
    assert sweep.masks is not None and sweep.masks.max() == 1 and (sweep.masks[0] > 0).sum() == 75  # 300 px line / 4
    assert sweep.images.min() >= 0 and sweep.images.max() <= 235 / 255 + 1e-6
    cached = dataset.load("specimen01_fibula_record02").sweep
    np.testing.assert_array_equal(cached.images, sweep.images)
    np.testing.assert_array_equal(cached.poses, sweep.poses)
    full = (
        _dataset(ultrabones_root, downsample=4, frame_stride=3, frame_labels="Labels_full")
        .load("specimen01_fibula_record02")
        .sweep
    )
    assert (full.masks[0] > 0).sum() > (sweep.masks[0] > 0).sum()
    optimised = (
        _dataset(ultrabones_root, downsample=4, frame_stride=3, poses="optimized")
        .load("specimen01_fibula_record02")
        .sweep
    )
    assert not np.allclose(optimised.poses[:, :3, 3], sweep.poses[:, :3, 3])
    assert case.reference_intensity_volume is None


def test_reference_covers_the_scanned_box_with_background_beyond_the_mesh(ultrabones_root):
    dataset = _dataset(ultrabones_root, downsample=4, reference_voxel_mm=1.0, reference_margin_mm=2.0)
    assert dataset.reference == "merged" and dataset.describe()["reference"] == "merged"  # the main number
    case = dataset.load("specimen01_fibula_record01")
    reference = case.reference_label_volume
    assert reference.kind == "label" and reference.labels == {1: "bone"}
    assert reference.grid.spacing_xyz == (1.0, 1.0, 1.0)
    assert reference.metadata["source"].endswith("CT_bone_model_merged.stl")
    assert reference.metadata["reference_scope"] == "every bone of the specimen"
    full = module.voxelize_mesh(ultrabones_root / "specimen01/CT_bone_segmentations/CT_bone_model_merged.stl", 1.0)
    # the solid box 20 x 30 x 60 mm at 1 mm voxels: exactly its volume, with no extra shell of surface voxels
    assert int(full.array.sum()) == 20 * 30 * 60

    # The lattice is the scanned box (every pixel centre plus the margin), wherever the mesh lies in it.
    first = np.asarray(reference.grid.origin_xyz)
    last = first + (np.asarray(reference.grid.shape_xyz) - 1) * 1.0
    pixels = np.concatenate(
        [
            frame_pixel_centers_world(pose, case.sweep.frame_shape_hw, case.sweep.spacing_rc).reshape(-1, 3)
            for pose in case.sweep.poses
        ]
    )
    lo, hi = reference.metadata["crop_box_mm"]
    np.testing.assert_allclose(lo, pixels.min(0) - 2.0)
    np.testing.assert_allclose(hi, pixels.max(0) + 2.0)
    assert (first <= lo).all() and (last >= hi).all() and (last - first < np.subtract(hi, lo) + 2.0).all()

    # Bone is where the mesh is; the rest of the box, including beyond the mesh's bounding box, is background.
    expected, inside_mesh_box = resample_reference(full, reference.grid)
    np.testing.assert_array_equal(reference.array, expected.array)
    assert reference.array.sum() > 0 and not reference.array[~inside_mesh_box].any()
    assert (~inside_mesh_box).sum() > 1000

    # So bone predicted away from the mesh is scored: it lowers Dice instead of falling off the lattice.
    prediction = reference.array.copy()
    assert dice(prediction > 0, reference.array > 0).value == 1.0
    prediction[~inside_mesh_box] = 1
    assert dice(prediction > 0, reference.array > 0).value < 0.9

    anatomy = _dataset(
        ultrabones_root, downsample=4, reference="anatomy", reference_voxel_mm=1.0, reference_margin_mm=2.0
    ).load("specimen01_fibula_record01")
    per_bone = anatomy.reference_label_volume
    assert per_bone.metadata["source"].endswith("fibula.stl")
    assert per_bone.metadata["reference_scope"] == "the record's own bone only"
    assert per_bone.grid.same_geometry(reference.grid)  # the same scanned box either way


def test_crop_volume_pads_with_background_where_the_box_leaves_the_volume():
    grid = VolumeGrid((4, 3, 2), (0.5, 0.5, 0.5), (10.0, 20.0, 30.0))
    volume = Volume(np.arange(1, 25, dtype=np.float32).reshape(4, 3, 2), grid)
    padded = module.crop_volume(volume, np.array([9.0, 20.0, 30.5]), np.array([11.5, 20.5, 33.0]))
    assert padded.grid.origin_xyz == (9.0, 20.0, 30.5) and padded.grid.shape_xyz == (6, 2, 6)
    assert padded.array.dtype == np.float32 and padded.grid.spacing_xyz == grid.spacing_xyz
    expected = np.zeros((6, 2, 6), np.float32)
    expected[:3, :, 2:4] = volume.array[1:, :2, :]  # the overlap keeps its world position
    np.testing.assert_array_equal(padded.array, expected)
    for lo, hi in (([50.0, 50.0, 50.0], [52.0, 51.0, 51.0]), ([-9.0, 0.0, 0.0], [-7.0, 1.0, 1.0])):
        apart = module.crop_volume(volume, np.array(lo), np.array(hi))
        assert apart.grid.shape_xyz == (5, 3, 3) and not apart.array.any()
    inside = module.crop_volume(volume, np.array([10.0, 20.0, 30.0]), np.array([10.5, 21.0, 31.5]))
    np.testing.assert_array_equal(inside.array, volume.array)


def test_reference_voxels_are_the_voxel_centres_inside_the_mesh(tmp_path):
    rng = np.random.default_rng(7)
    for name, mesh in (
        ("fibula_like", trimesh.creation.cylinder(radius=6.0, height=40.0, sections=96)),
        ("condyle_like", trimesh.creation.icosphere(subdivisions=4, radius=10.0)),
    ):
        mesh.apply_transform(trimesh.transformations.random_rotation_matrix(rng.uniform(size=3)))
        mesh.apply_translation(rng.uniform(80, 220, 3))
        mesh.export(tmp_path / f"{name}.stl")
        volume = module.voxelize_mesh(tmp_path / f"{name}.stl", 0.5)
        # Marking every voxel the surface touches gives +14 % and +10 % here; the reference must not be dilated.
        assert volume.array.sum() * 0.5**3 == pytest.approx(mesh.volume, rel=0.01)
        assert volume.metadata["voxelisation"] == "voxel centres inside the mesh"
        lattice = np.asarray(volume.grid.origin_xyz) / 0.5
        np.testing.assert_allclose(lattice, np.rint(lattice), atol=1e-9)  # centres at multiples of the pitch
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=10.0)
    trimesh.Trimesh(sphere.vertices, sphere.faces[:-40]).export(tmp_path / "open.stl")
    with pytest.raises(SweepValidationError, match="watertight"):
        module.voxelize_mesh(tmp_path / "open.stl", 0.5)


def _replace_keeping_size_and_timestamp(path: Path, payload: bytes) -> None:
    """Swap a file's content without changing its size or mtime (decoders ignore the trailing padding)."""
    before = path.stat()
    assert len(payload) <= before.st_size
    path.write_bytes(payload.ljust(before.st_size, b"\0"))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def test_caches_follow_the_content_of_their_sources(ultrabones_root, tmp_path, monkeypatch):
    root, cache, subject = tmp_path / "extracted", tmp_path / "cache", "specimen02_fibula_record01"
    shutil.copytree(ultrabones_root / "specimen02", root / "specimen02")
    record = root / "specimen02/ultrasound_records/fibula/record01"
    image_path, label_path = record / "UltrasoundImages/1000.png", record / "Labels/1000_label.png"
    mesh_path = root / "specimen02/CT_bone_segmentations/CT_bone_model_merged.stl"
    for path in (image_path, label_path):  # room for a same-size replacement
        path.write_bytes(path.read_bytes().ljust(path.stat().st_size + 4096, b"\0"))

    def load(cache_dir=cache):
        return module.UltraBonesDataset(root, cache_dir=cache_dir, reference_voxel_mm=1.0).load(subject)

    first = load()
    assert sorted(p.name for p in cache.iterdir()) == [
        "specimen02_CT_bone_model_merged_1mm_v2.npz",
        f"{subject}_tracked_Labels_ds4_stride1.npz",
    ]
    with monkeypatch.context() as patched:  # an unchanged record is served without decoding or voxelising again

        def unexpected(*args, **kwargs):
            raise AssertionError("cache entry was not used")

        patched.setattr(module, "imread", unexpected)
        patched.setattr(module, "voxelize_mesh", unexpected)
        again = load()
    np.testing.assert_array_equal(again.sweep.images, first.sweep.images)
    np.testing.assert_array_equal(again.reference_label_volume.array, first.reference_label_volume.array)

    corrected_image = tmp_path / "image.png"
    imsave(corrected_image, np.full((H, W), 200, np.uint8), check_contrast=False)
    _replace_keeping_size_and_timestamp(image_path, corrected_image.read_bytes())
    after_image = load()
    assert after_image.sweep.images[0].min() == pytest.approx(200 / 255)
    np.testing.assert_array_equal(after_image.sweep.images[1:], first.sweep.images[1:])

    corrected_label = tmp_path / "label.png"
    label = np.zeros((H, W), np.uint8)
    label[100:140, 300:600] = 255
    imsave(corrected_label, label, check_contrast=False)
    _replace_keeping_size_and_timestamp(label_path, corrected_label.read_bytes())
    after_label = load()
    assert (after_label.sweep.masks[0] > 0).sum() == 10 * 75 != (first.sweep.masks[0] > 0).sum()

    smaller = trimesh.creation.box(extents=(20.0, 10.0, 60.0))
    smaller.apply_translation(BONE_CENTRE)
    corrected_mesh = tmp_path / "fibula.stl"
    smaller.export(corrected_mesh)
    _replace_keeping_size_and_timestamp(mesh_path, corrected_mesh.read_bytes())
    after_mesh = load()
    fresh = load(cache_dir=None)
    np.testing.assert_array_equal(after_mesh.reference_label_volume.array, fresh.reference_label_volume.array)
    assert after_mesh.reference_label_volume.array.sum() < first.reference_label_volume.array.sum()
    np.testing.assert_array_equal(after_mesh.sweep.images, fresh.sweep.images)
    np.testing.assert_array_equal(after_mesh.sweep.masks, fresh.sweep.masks)
    assert not list(cache.glob("*.tmp"))


def test_pipeline_runs_on_a_record(ultrabones_root, tmp_path):
    case = _dataset(ultrabones_root, downsample=8, frame_stride=2, reference_voxel_mm=1.0).load(
        "specimen01_fibula_record01"
    )
    result = run_case(
        case, CompoundingReconstructor(grid_spacing_xyz=(1.0, 1.0, 1.0)), None, tmp_path, withheld_fraction=0.2
    )
    names = {m.name: m for m in result.report.metrics}
    assert names["withheld_psnr"].defined and names["withheld_dice"].name
    assert not names["reference/ssim"].defined  # no intensity reference for real acquisitions
    assert result.report.metadata["reconstruction"]["pose_source"] == "tracked"


def test_hydra_config_composes(ultrabones_root):
    with initialize_config_dir(version_base=None, config_dir=str(REPO / "configs")):
        cfg = compose(config_name="config", overrides=["data=ultrabones", f"paths.data_root={ultrabones_root.parent}"])
        cfg.data.root = str(ultrabones_root)
        dataset = instantiate(cfg.data)
        assert dataset.downsample == 4 and dataset.poses == "tracked" and len(dataset) == 4
        smoke = compose(config_name="config", overrides=["+experiment=ultrabones_smoke"])
        assert smoke.subjects == ["specimen01_fibula_record01"] and smoke.data.frame_stride == 4


def test_tracked_poses_match_the_loaded_sweep_without_decoding_images(ultrabones_root):
    """The realism scorecard reads whole-record trajectories through tracked_poses()."""
    dataset = _dataset(ultrabones_root, downsample=4)
    subject = "specimen01_fibula_record01"
    times, poses = dataset.tracked_poses(subject)
    sweep = dataset.load(subject).sweep
    assert dataset.frame_shape_hw == sweep.frame_shape_hw == (H // 4, W // 4)
    np.testing.assert_allclose(poses, sweep.poses)
    np.testing.assert_allclose(times * 1000.0, [int(f) for f in sweep.frame_ids])
    # The scorecard reads times from the ids only because the sweep says they are timestamps.
    from sonovision.eval.realism import TIMESTAMP_IDS_KEY, sweep_frame_times

    assert sweep.metadata[TIMESTAMP_IDS_KEY] is True
    np.testing.assert_allclose(sweep_frame_times(sweep.subset([0, 2])), times[[0, 2]])
    strided = _dataset(ultrabones_root, downsample=4, frame_stride=2)
    times2, poses2 = strided.tracked_poses(subject)
    sweep2 = strided.load(subject).sweep
    np.testing.assert_allclose(poses2, sweep2.poses)
    np.testing.assert_allclose(times2 * 1000.0, [int(f) for f in sweep2.frame_ids])
    assert len(times2) == (len(times) + 1) // 2


def test_resliced_twin_keeps_the_record_and_reslices_its_own_volume(ultrabones_root, tmp_path):
    """The twin: same frames, ids, masks and timing; images from the compounded volume at the true poses."""
    from sonovision.data.datasets.ultrabones_twin import UltraBonesTwinDataset
    from sonovision.data.freehand import true_poses_of
    from sonovision.eval.realism import sweep_frame_times
    from sonovision.geometry.transforms import resample_plane

    subject = "specimen01_fibula_record01"
    options = {"downsample": 8, "volume_voxel_mm": 1.0, "volume_kernel_mm": 1.5, "cache_dir": tmp_path / "cache"}
    twin = UltraBonesTwinDataset(ultrabones_root, poses="tracked", **options)
    real = module.UltraBonesDataset(ultrabones_root, downsample=8, cache_dir=None)
    refined = module.UltraBonesDataset(ultrabones_root, downsample=8, cache_dir=None, poses="optimized")
    case, real_sweep, true_sweep = twin.load(subject), real.load(subject).sweep, refined.load(subject).sweep
    sweep = case.sweep
    assert sweep.frame_ids == real_sweep.frame_ids and np.array_equal(sweep.masks, real_sweep.masks)
    np.testing.assert_allclose(sweep.poses, real_sweep.poses)  # carries the tracked poses
    np.testing.assert_allclose(true_poses_of(sweep), true_sweep.poses)  # true = refined poses
    np.testing.assert_allclose(sweep_frame_times(sweep), sweep_frame_times(real_sweep))
    volume = case.reference_intensity_volume
    assert volume is not None and sweep.metadata["acquisition"] == "resliced_reference_volume"
    for i in (0, len(sweep) - 1):
        expected = np.clip(resample_plane(volume, true_sweep.poses[i], sweep.frame_shape_hw, sweep.spacing_rc), 0, 1)
        np.testing.assert_allclose(sweep.images[i], expected, atol=1e-6)
    # Exact-pose twin: same images, and the sweep carries the true poses.
    exact = UltraBonesTwinDataset(ultrabones_root, poses="optimized", **options).load(subject).sweep
    np.testing.assert_array_equal(exact.images, sweep.images)
    np.testing.assert_allclose(exact.poses, true_sweep.poses)
    # The cached volume is reused bit for bit.
    assert list((tmp_path / "cache").glob(f"{subject}_twin_*.npz"))
    again = UltraBonesTwinDataset(ultrabones_root, poses="tracked", **options).load(subject)
    assert again.reference_intensity_volume is not None
    np.testing.assert_array_equal(again.reference_intensity_volume.array, volume.array)
    with pytest.raises(ValueError, match="source_poses"):
        UltraBonesTwinDataset(ultrabones_root, source_poses="refined")


def test_resliced_twin_is_scored_against_its_volume(ultrabones_root, tmp_path):
    from sonovision.data.datasets.ultrabones_twin import UltraBonesTwinDataset

    twin = UltraBonesTwinDataset(ultrabones_root, downsample=8, volume_voxel_mm=1.0, volume_kernel_mm=1.5)
    case = twin.load("specimen01_fibula_record01")
    result = run_case(
        case, CompoundingReconstructor(grid_spacing_xyz=(1.0, 1.0, 1.0)), None, tmp_path, withheld_fraction=0.2
    )
    names = {m.name: m for m in result.report.metrics}
    assert names["withheld_psnr"].defined and names["reference/ssim"].defined
    fitting_meta = (tmp_path / "fitting.npz.json").read_text()
    assert "true_pose" not in fitting_meta  # true poses never reach the reconstruction


def test_realism_experiment_composes_for_real_and_twin(ultrabones_root):
    with initialize_config_dir(version_base=None, config_dir=str(REPO / "configs")):
        for data in ("ultrabones", "ultrabones_twin"):
            cfg = compose(config_name="config", overrides=[f"data={data}", "+experiment=ultrabones_realism"])
            assert cfg.data.downsample == 11 and cfg.split == "all" and cfg.recon.grid_spacing_xyz == [1.0, 1.0, 1.0]
            assert list(cfg.data.specimens) == ["specimen01", "specimen02", "specimen03", "specimen04"]
            cfg.data.root, cfg.data.cache_dir, cfg.data.specimens = str(ultrabones_root), None, ["specimen01"]
            dataset = instantiate(cfg.data)
            names = {"ultrabones": "ultrabones100k", "ultrabones_twin": "ultrabones100k_resliced_twin"}
            assert dataset.name == names[data]
            assert dataset.subject_ids == [
                "specimen01_fibula_record01",
                "specimen01_fibula_record02",
                "specimen01_tibia_record03",
            ]
