"""nnU-Net raw-dataset export: layout, axis/spacing conventions, labels, grouped splits (CPU, no nnunetv2)."""

import json

import numpy as np
import pytest
import SimpleITK as sitk  # noqa: N813

from sonovision.data.datasets.trusted import trusted_cv_folds
from sonovision.data.types import SweepValidationError, Volume, VolumeGrid
from sonovision.training.nnunet_export import (
    FRAME_SLICE_SPACING,
    IGNORE,
    NnUNetPaths,
    dataset_dir_name,
    frame_spacing_xyz,
    grouped_splits,
    read_splits,
    require_axis_aligned,
    to_nnunet_labels,
    write_case,
    write_dataset_json,
    write_frame_case,
    write_splits,
)
from sonovision.training.nnunet_volumes import reference_on_spacing


def test_dataset_dir_name_and_paths(tmp_path):
    assert dataset_dir_name(501, "TrustedKidney3D") == "Dataset501_TrustedKidney3D"
    with pytest.raises(ValueError):
        dataset_dir_name(501, "Trusted_Kidney")  # '_' would break nnU-Net's name parsing
    with pytest.raises(ValueError):
        dataset_dir_name(1000, "X")
    paths = NnUNetPaths.under(tmp_path, tmp_path / "res")
    assert paths.environ() == {
        "nnUNet_raw": str(tmp_path / "raw"),
        "nnUNet_preprocessed": str(tmp_path / "preprocessed"),
        "nnUNet_results": str(tmp_path / "res"),
    }
    assert paths.raw_dataset(501, "A") == tmp_path / "raw" / "Dataset501_A"


def test_labels_map_ignore_to_the_highest_value():
    labels = np.array([-1, 0, 1, 3], dtype=np.int64)
    assert to_nnunet_labels(labels).tolist() == [IGNORE, 0, 1, 1]
    assert to_nnunet_labels(labels).dtype == np.uint8
    with pytest.raises(ValueError):
        to_nnunet_labels(np.array([-2]))
    with pytest.raises(TypeError):
        to_nnunet_labels(np.array([0.5]))


def test_volume_case_round_trips_in_zyx_order(tmp_path):
    rng = np.random.default_rng(0)
    image = rng.random((4, 5, 6)).astype(np.float32)
    labels = np.zeros((4, 5, 6), dtype=np.int64)
    labels[1:3, 2:4, 1:5] = 1
    labels[0] = -1
    entry = write_case(tmp_path, "263L_rec", image, (0.5, 1.0, 2.0), labels, origin_xyz=(1.0, 2.0, 3.0))
    read = sitk.ReadImage(str(tmp_path / "imagesTr" / "263L_rec_0000.nii.gz"))
    # SimpleITK (nnU-Net's default reader) returns [z, y, x], exactly the array the predictor is given.
    np.testing.assert_array_equal(sitk.GetArrayFromImage(read), image)
    assert read.GetSpacing() == (0.5, 1.0, 2.0)
    assert read.GetOrigin() == (1.0, 2.0, 3.0)
    seg = sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / "labelsTr" / "263L_rec.nii.gz")))
    np.testing.assert_array_equal(seg, to_nnunet_labels(labels))
    assert entry["voxels"] == {"background": 4 * 5 * 6 - 30 - 16, "organ": 16, "ignore": 30}
    assert not list(tmp_path.rglob("*.tmp*"))


def test_frame_case_is_one_slice_with_placeholder_spacing(tmp_path):
    frame = np.linspace(0, 1, 12, dtype=np.float32).reshape(3, 4)
    write_case(tmp_path, "263L_linear0_007", frame, (0.6, 0.5), (frame > 0.5).astype(np.int64))
    read = sitk.ReadImage(str(tmp_path / "imagesTr" / "263L_linear0_007_0000.nii.gz"))
    assert sitk.GetArrayFromImage(read).shape == (1, 3, 4)
    assert read.GetSpacing() == pytest.approx((0.6, 0.5, FRAME_SLICE_SPACING))  # NIfTI stores float32


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"labels": None}, ValueError),  # training case without labels
        ({"labels": np.zeros((2, 2), dtype=np.int64), "split": "Ts"}, ValueError),  # test case with labels
        ({"labels": np.zeros((3, 2), dtype=np.int64)}, ValueError),  # shape mismatch
        ({"labels": np.zeros((2, 2), dtype=np.int64), "case_id": "bad id"}, ValueError),
    ],
)
def test_write_case_refuses_inconsistent_inputs(tmp_path, kwargs, error):
    arguments = {"case_id": "c1", "labels": np.zeros((2, 2), dtype=np.int64), **kwargs}
    with pytest.raises(error):
        write_case(tmp_path, arguments.pop("case_id"), np.zeros((2, 2), np.float32), (1.0, 1.0), **arguments)
    with pytest.raises(ValueError):
        write_case(tmp_path, "c2", np.array([[np.nan]], np.float32), (1.0, 1.0), np.zeros((1, 1), np.int64))


def test_dataset_json_declares_ignore_and_zscore_channel(tmp_path):
    content = write_dataset_json(tmp_path, num_training=3, extra={"name": "x"})
    on_disk = json.loads((tmp_path / "dataset.json").read_text())
    assert on_disk == content
    assert content["labels"] == {"background": 0, "kidney": 1, "ignore": 2}
    assert content["channel_names"] == {"0": "US"} and content["file_ending"] == ".nii.gz"


def test_grouped_splits_keep_every_case_of_a_subject_together(tmp_path):
    cases = {"a_rec": "a", "a_ref": "a", "b_rec": "b", "b_ref": "b", "c_rec": "c"}
    splits = grouped_splits(cases, [(["a", "c"], ["b"]), (["b"], ["a", "c"])])
    assert splits[0] == {"train": ["a_rec", "a_ref", "c_rec"], "val": ["b_rec", "b_ref"]}
    assert splits[1]["val"] == ["a_rec", "a_ref", "c_rec"]
    with pytest.raises(ValueError, match="both sides"):
        grouped_splits(cases, [(["a", "b"], ["b"])])
    with pytest.raises(ValueError, match="without exported cases"):
        grouped_splits(cases, [(["a", "b", "c"], ["z"])])
    with pytest.raises(ValueError, match="neither side"):
        grouped_splits(cases, [(["a"], ["b"])])  # c's case would silently drop out
    with pytest.raises(ValueError):
        grouped_splits(cases, [])
    path = write_splits(tmp_path, splits)
    assert path.name == "splits_final.json" and read_splits(tmp_path) == splits
    with pytest.raises(FileNotFoundError, match="random"):
        read_splits(tmp_path / "missing")


README = """
   The 5-fold cross validation splits (patient kidney ID):
    US_cv1 = ['263R', '263L', '794R']
    US_cv2 = ['561R']
"""


def test_trusted_cv_folds_parse_the_readme(tmp_path):
    readme = tmp_path / "README.txt"
    readme.write_text("CT_cv1 = ['263', '794']\n" + README)
    assert trusted_cv_folds(readme) == [["263R", "263L", "794R"], ["561R"]]
    readme.write_text(README.replace("['561R']", "['263R']"))
    with pytest.raises(SweepValidationError, match="folds 1 and 2"):
        trusted_cv_folds(readme)
    readme.write_text(README.replace("['561R']", "['794L']"))
    with pytest.raises(SweepValidationError, match="patient 794"):
        trusted_cv_folds(readme)
    readme.write_text(README + "    US_cv3 = []\n")
    with pytest.raises(SweepValidationError, match="empty"):
        trusted_cv_folds(readme)
    readme.write_text("nothing here")
    with pytest.raises(SweepValidationError):
        trusted_cv_folds(readme)


def test_reference_on_spacing_keeps_geometry_and_labels():
    grid = VolumeGrid(shape_zyx=(21, 11, 31), spacing_xyz=(0.5, 0.5, 0.5), origin_xyz=(10.0, -5.0, 2.0))
    intensity = Volume(np.full(grid.shape_zyx, 0.25, dtype=np.float32), grid, "intensity")
    labels = np.zeros(grid.shape_zyx, dtype=np.uint8)
    labels[4:16, 2:8, 6:24] = 1
    image, target = reference_on_spacing(intensity, Volume(labels, grid, "label", {1: "kidney"}), 1.0)
    assert image.grid.spacing_xyz == (1.0, 1.0, 1.0)
    assert image.grid.origin_xyz == grid.origin_xyz
    assert image.grid.shape_zyx == (11, 6, 16)  # spans the source voxel-centre extent
    np.testing.assert_allclose(image.array, 0.25, atol=1e-6)  # the low-pass filter preserves a constant
    assert set(np.unique(target)) == {0, 1}  # every target voxel lies inside the source box
    # Organ voxels map to the same world positions (2 source voxels per target voxel).
    assert target[3, 2, 5] == 1 and target[0, 0, 0] == 0
    with pytest.raises(ValueError):
        reference_on_spacing(intensity, Volume(labels, grid, "label", {1: "kidney"}), 0.0)


def test_frame_spacing_is_row_col_at_both_ends(tmp_path):
    """Anisotropic pixels: what nnU-Net reads back from a frame file is what predict_frame_stack passes."""
    spacing_rc = (0.6, 0.5)  # (row_mm, col_mm)
    write_frame_case(tmp_path, "k_f000", np.zeros((3, 4), np.float32), spacing_rc, np.zeros((3, 4), np.int64))
    read = sitk.ReadImage(str(tmp_path / "imagesTr" / "k_f000_0000.nii.gz"))
    assert read.GetSpacing() == pytest.approx((0.5, 0.6, FRAME_SLICE_SPACING))  # (col, row, 999) on disk
    reversed_on_read = tuple(reversed(read.GetSpacing()))  # nnU-Net's SimpleITKIO reverses to [z, y, x]
    assert reversed_on_read == pytest.approx(frame_spacing_xyz(spacing_rc)[::-1])  # the predictor's spacing
    assert reversed_on_read == pytest.approx((FRAME_SLICE_SPACING, 0.6, 0.5))
    with pytest.raises(ValueError):
        write_frame_case(tmp_path, "k_f001", np.zeros((1, 3, 4), np.float32), spacing_rc, None)


def test_rotated_source_is_resampled_world_aligned():
    """TRUSTED sources have direction diag(-1, -1, 1); nnU-Net ignores direction, so outputs are world-aligned."""
    flip = np.diag([-1.0, -1.0, 1.0])
    grid = VolumeGrid(shape_zyx=(9, 7, 11), spacing_xyz=(1.0, 1.0, 1.0), origin_xyz=(20.0, 10.0, 0.0), direction=flip)
    labels = np.zeros(grid.shape_zyx, dtype=np.uint8)
    labels[2:5, 1:3, 6:10] = 1  # an off-centre block, so a mirror would move it
    intensity = Volume(labels.astype(np.float32), grid, "intensity")
    image, target = reference_on_spacing(intensity, Volume(labels, grid, "label", {1: "kidney"}), 1.0)
    np.testing.assert_allclose(image.grid.direction, np.eye(3))
    require_axis_aligned(image, "resampled source")
    # Every source voxel keeps its world position: compare by world coordinates, not array indices.
    for ijk in np.argwhere(np.ones(grid.shape_zyx, bool))[:, ::-1]:
        world = grid.index_to_world(ijk.astype(float))
        i, j, k = np.rint(image.grid.world_to_index(world)).astype(int)
        assert target[k, j, i] == labels[ijk[2], ijk[1], ijk[0]]
    with pytest.raises(ValueError, match="rotated grid"):
        require_axis_aligned(intensity, "source")


def test_prepare_passes_a_custom_memory_target_only_with_a_plans_name(tmp_path, monkeypatch):
    from sonovision.cli import nnunet as cli

    raw = tmp_path / "nnunet" / "raw" / "Dataset511_Frames"
    write_dataset_json(raw, num_training=2, has_ignore=False)
    write_splits(raw, [{"train": ["a_0"], "val": ["b_0"]}])
    commands: list[list[str]] = []
    monkeypatch.setattr(cli, "_nnunet_script", lambda name: name)
    monkeypatch.setattr(cli.subprocess, "run", lambda command, **_: commands.append(command))
    base = ["--root", str(tmp_path / "nnunet"), "--results", str(tmp_path / "results"), "--dataset", "511"]
    parser = cli.build_parser()

    cli.prepare(parser.parse_args(["prepare", *base, "--configurations", "2d"]))
    assert "-gpu_memory_target" not in commands[-1] and "-overwrite_plans_name" not in commands[-1]

    args = parser.parse_args(
        ["prepare", *base, "--configurations", "2d", "--gpu-memory-target", "6", "--plans-name", "ResEncM_6G"]
    )
    cli.prepare(args)
    tail = commands[-1][commands[-1].index("--verify_dataset_integrity") + 1 :]
    assert tail == ["-gpu_memory_target", "6", "-overwrite_plans_name", "ResEncM_6G"]
    preprocessed = tmp_path / "nnunet" / "preprocessed" / "Dataset511_Frames"
    assert read_splits(preprocessed) == [{"train": ["a_0"], "val": ["b_0"]}]
    assert (preprocessed / cli.EXPORT_STAMP).is_file()

    # A changed target without its own plans name would overwrite the planner's default plans.
    with pytest.raises(SystemExit, match="--plans-name"):
        cli.prepare(parser.parse_args(["prepare", *base, "--gpu-memory-target", "6"]))
    with pytest.raises(SystemExit, match="positive"):
        cli.prepare(parser.parse_args(["prepare", *base, "--gpu-memory-target", "0", "--plans-name", "x"]))
    assert len(commands) == 2
