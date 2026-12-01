"""nnU-Net raw-dataset export: layout, axis/spacing conventions, labels, grouped splits (CPU, no nnunetv2)."""

import json
import shutil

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


def _fake_planner(preprocessed, calls):
    """Stand-in for nnUNetv2_plan_and_preprocess 2.8.1: the parts of its file handling that prepare relies on."""

    def run(command, **_):
        calls.append(list(command))
        raw = preprocessed.parents[1] / "raw" / preprocessed.name
        preprocessed.mkdir(parents=True, exist_ok=True)
        if (preprocessed / "splits_final.json").is_file():  # nnU-Net's _maybe_copy_splits_file
            assert read_splits(preprocessed) == read_splits(raw)
        fingerprint = preprocessed / "dataset_fingerprint.json"
        if "--clean" in command or not fingerprint.is_file():
            fingerprint.write_text((raw / "splits_final.json").read_text())  # stands for the data's fingerprint
        plans_name = (
            command[command.index("-overwrite_plans_name") + 1] if "-overwrite_plans_name" in command else "Plans"
        )
        configurations = {
            "2d": {"data_identifier": "nnUNetPlans_2d"},
            "3d_fullres": {"data_identifier": "nnUNetPlans_3d_fullres"},
            "3d_bs4": {"inherits_from": "3d_fullres", "batch_size": 4},
        }
        (preprocessed / f"{plans_name}.json").write_text(json.dumps({"configurations": configurations}))
        requested = command[command.index("-c") + 1 : command.index("-np")]
        for configuration in requested:
            folder = preprocessed / configurations[configuration]["data_identifier"]
            if folder.is_dir():  # nnU-Net deletes a data folder before it rebuilds it
                shutil.rmtree(folder)
            folder.mkdir()
            (folder / "case.b2nd").write_text((raw / "splits_final.json").read_text())

    return run


def test_prepare_passes_a_custom_memory_target_only_with_a_plans_name(tmp_path, monkeypatch):
    from sonovision.cli import nnunet as cli

    raw = tmp_path / "nnunet" / "raw" / "Dataset511_Frames"
    write_dataset_json(raw, num_training=2, has_ignore=False)
    write_splits(raw, [{"train": ["a_0"], "val": ["b_0"]}])
    preprocessed = tmp_path / "nnunet" / "preprocessed" / "Dataset511_Frames"
    commands: list[list[str]] = []
    monkeypatch.setattr(cli, "_nnunet_script", lambda name: name)
    monkeypatch.setattr(cli.subprocess, "run", _fake_planner(preprocessed, commands))
    base = ["--root", str(tmp_path / "nnunet"), "--results", str(tmp_path / "results"), "--dataset", "511"]
    parser = cli.build_parser()

    cli.prepare(parser.parse_args(["prepare", *base, "--configurations", "2d", "--processes", "3"]))
    assert "-gpu_memory_target" not in commands[-1] and "-overwrite_plans_name" not in commands[-1]
    # --processes limits fingerprint extraction too, and the fingerprint is always extracted again.
    assert commands[-1][commands[-1].index("-np") + 1] == "3"
    assert commands[-1][commands[-1].index("-npfp") + 1] == "3"
    assert "--clean" in commands[-1]

    args = parser.parse_args(
        ["prepare", *base, "--configurations", "2d", "--gpu-memory-target", "6", "--plans-name", "ResEncM_6G"]
    )
    cli.prepare(args)
    tail = commands[-1][commands[-1].index("--clean") + 1 :]
    assert tail == ["-gpu_memory_target", "6", "-overwrite_plans_name", "ResEncM_6G"]
    assert read_splits(preprocessed) == [{"train": ["a_0"], "val": ["b_0"]}]
    assert (preprocessed / cli.EXPORT_STAMP).is_file()

    # A changed target without its own plans name would overwrite the planner's default plans.
    with pytest.raises(SystemExit, match="--plans-name"):
        cli.prepare(parser.parse_args(["prepare", *base, "--gpu-memory-target", "6"]))
    with pytest.raises(SystemExit, match="positive"):
        cli.prepare(parser.parse_args(["prepare", *base, "--gpu-memory-target", "0", "--plans-name", "x"]))
    assert len(commands) == 2
    # A planner run that writes no plans file is an error, not a stamped success.
    monkeypatch.setattr(cli.subprocess, "run", lambda command, **_: None)
    with pytest.raises(SystemExit, match="no plans file"):
        cli.prepare(parser.parse_args(["prepare", *base, "--configurations", "2d"]))


def test_prepare_after_a_reexport_starts_clean_and_train_checks_each_configuration(tmp_path, monkeypatch):
    """Preprocessed data never outlives its export: not the splits, the fingerprint, or another configuration."""
    from sonovision.cli import nnunet as cli

    name = "Dataset501_Volumes"
    raw = tmp_path / "nnunet" / "raw" / name
    preprocessed = tmp_path / "nnunet" / "preprocessed" / name
    paths = NnUNetPaths.under(tmp_path / "nnunet", tmp_path / "results")
    write_dataset_json(raw, num_training=2)
    write_splits(raw, [{"train": ["a_rec", "a_ref"], "val": ["b_rec", "b_ref"]}])
    commands: list[list[str]] = []
    monkeypatch.setattr(cli, "_nnunet_script", lambda name: name)
    monkeypatch.setattr(cli.subprocess, "run", _fake_planner(preprocessed, commands))
    base = ["--root", str(tmp_path / "nnunet"), "--results", str(tmp_path / "results"), "--dataset", "501"]
    parser = cli.build_parser()

    cli.prepare(parser.parse_args(["prepare", *base, "--configurations", "2d", "3d_fullres"]))
    digest, plans = cli._require_prepared(paths, name, "Plans", "3d_fullres")
    # nnU-Net infers the array format from the files directly in a data folder: only its own may be there.
    assert [p.name for p in (preprocessed / "nnUNetPlans_2d").iterdir() if p.is_file()] == ["case.b2nd"]
    assert cli._require_prepared(paths, name, "Plans", "2d")[0] == digest
    assert cli._require_prepared(paths, name, "Plans", "3d_bs4")[0] == digest  # inherits the 3d_fullres data
    assert cli._data_folder(preprocessed, plans, "3d_lowres") is None
    with pytest.raises(SystemExit, match="no plans Other"):
        cli._require_prepared(paths, name, "Other", "2d")

    # Re-export with other cases and splits (nnU-Net's planner asserts the old splits equal the new ones).
    write_splits(raw, [{"train": ["a_rec"], "val": ["b_rec"]}])
    with pytest.raises(SystemExit, match="rerun prepare"):
        cli._require_prepared(paths, name, "Plans", "2d")
    cli.prepare(parser.parse_args(["prepare", *base, "--configurations", "2d"]))
    assert read_splits(preprocessed) == read_splits(raw)
    assert (preprocessed / "dataset_fingerprint.json").read_text() == (raw / "splits_final.json").read_text()
    assert cli._require_prepared(paths, name, "Plans", "2d")[0] != digest
    # Only 2d was rebuilt: the 3d_fullres arrays of the old export are gone, and train refuses that configuration.
    assert not (preprocessed / "nnUNetPlans_3d_fullres").exists()
    with pytest.raises(SystemExit, match="rerun prepare --configurations 3d_fullres"):
        cli._require_prepared(paths, name, "Plans", "3d_fullres")

    # Same export, another configuration: nothing is removed, and both are then current.
    cli.prepare(parser.parse_args(["prepare", *base, "--configurations", "3d_fullres"]))
    assert (preprocessed / "nnUNetPlans_2d" / "case.b2nd").is_file()
    cli._require_prepared(paths, name, "Plans", "2d")
    cli._require_prepared(paths, name, "Plans", "3d_fullres")

    # A data folder that a crashed rebuild left behind has lost its stamp (nnU-Net empties the folder first).
    def crash(command, **_):
        _fake_planner(preprocessed, commands)(command)
        raise RuntimeError("preprocessing died")

    monkeypatch.setattr(cli.subprocess, "run", crash)
    with pytest.raises(RuntimeError):
        cli.prepare(parser.parse_args(["prepare", *base, "--configurations", "3d_fullres"]))
    cli._require_prepared(paths, name, "Plans", "2d")
    with pytest.raises(SystemExit, match="rerun prepare --configurations 3d_fullres"):
        cli._require_prepared(paths, name, "Plans", "3d_fullres")

    # Preprocessed data without a dataset stamp (made by hand or by an interrupted prepare) is not trusted either.
    (preprocessed / cli.EXPORT_STAMP).unlink()
    monkeypatch.setattr(cli.subprocess, "run", _fake_planner(preprocessed, commands))
    cli.prepare(parser.parse_args(["prepare", *base, "--configurations", "3d_fullres"]))
    assert not (preprocessed / "nnUNetPlans_2d").exists()


def test_continue_needs_a_record_of_the_same_export_and_split(tmp_path):
    from sonovision.cli import nnunet as cli

    record = {"export_sha256": "e1", "splits_sha256": "s1", "seed": None}
    assert cli._require_resumable(tmp_path, record) is None  # no checkpoint: a new training
    (tmp_path / "checkpoint_best.pth").write_bytes(b"")
    with pytest.raises(SystemExit, match="nothing ties it to this export"):
        cli._require_resumable(tmp_path, record)
    # A record written before the study settings existed has none of them: an unseeded resume still works.
    old_record = {"export_sha256": "e1", "splits_sha256": "s1", "status": "running"}
    cli._write_training_record(tmp_path, old_record)
    assert json.loads((tmp_path / cli.TRAINING_RECORD).read_text())["status"] == "running"
    assert [p.name for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []
    assert cli._require_resumable(tmp_path, record) == old_record
    with pytest.raises(SystemExit, match="export_sha256 differ"):
        cli._require_resumable(tmp_path, {**record, "export_sha256": "e2"})
    with pytest.raises(SystemExit, match="splits_sha256 differ"):
        cli._require_resumable(tmp_path, {**record, "splits_sha256": "s2"})
    with pytest.raises(SystemExit, match="seed differ"):  # an unseeded training cannot become a seeded one
        cli._require_resumable(tmp_path, {**record, "seed": 1729})


def test_continue_rejects_other_study_settings(tmp_path):
    from sonovision.cli import nnunet as cli

    record = {
        "export_sha256": "e1",
        "splits_sha256": "s1",
        "seed": 1729,
        "arm": "rec_only",
        "train_cases_sha256": "t1",
        "val_cases_sha256": "v1",
        "configuration_sha256": "c1",
        "initial_weights_sha256": "w1",
    }
    (tmp_path / "checkpoint_latest.pth").write_bytes(b"")
    cli._write_training_record(tmp_path, {**record, "status": "running"})
    assert cli._require_resumable(tmp_path, dict(record))["initial_weights_sha256"] == "w1"
    for key, other in (
        ("seed", 7),
        ("seed", None),
        ("arm", "mixed"),
        ("train_cases_sha256", "t2"),
        ("val_cases_sha256", "v2"),
        ("configuration_sha256", "c2"),
        ("initial_weights_sha256", "w2"),  # the same seed must rebuild the recorded initial weights
    ):
        with pytest.raises(SystemExit, match=f"{key} differ"):
            cli._require_resumable(tmp_path, {**record, key: other})


def test_arm_selects_its_fold_and_refuses_a_mismatch():
    from sonovision.cli.nnunet import _resolve_fold

    export = {"arms": [{"name": "rec_only", "fold": 0}, {"name": "mixed", "fold": 1}]}
    assert _resolve_fold(None, "mixed", export, 2) == (1, "mixed")
    assert _resolve_fold(1, None, export, 2) == (1, "mixed")  # the arm is recorded also when only a fold is given
    with pytest.raises(SystemExit, match="study dataset: pass --arm"):  # no default arm
        _resolve_fold(None, None, export, 2)
    assert _resolve_fold(0, None, export, 2) == (0, "rec_only")
    assert _resolve_fold(1, "mixed", export, 2) == (1, "mixed")
    assert _resolve_fold(None, None, {}, 1) == (0, None)  # a dataset without arms: fold 0, as before
    with pytest.raises(SystemExit, match="arm mixed is fold 1, not fold 0"):
        _resolve_fold(0, "mixed", export, 2)
    with pytest.raises(SystemExit, match="not defined"):
        _resolve_fold(None, "other", export, 2)
    with pytest.raises(SystemExit, match="no arms"):
        _resolve_fold(None, "mixed", {}, 1)
    with pytest.raises(SystemExit, match="fold 2 is not defined"):
        _resolve_fold(2, None, export, 2)


def _base_export(raw, subjects_train=("a", "b"), subjects_val=("c",)):
    """A tiny export in the layout of sonovision-nnunet-export: every subject as _rec and _ref."""
    cases = {}
    for index, subject in enumerate([*subjects_train, *subjects_val]):
        for suffix, source in (("rec", "reconstruction"), ("ref", "reference")):
            image = np.full((4, 5, 6), index + (0.5 if suffix == "ref" else 0.0), dtype=np.float32)
            labels = np.zeros((4, 5, 6), dtype=np.int64)
            labels[1:3, 1:4, 2:5] = 1
            entry = write_case(raw, f"{subject}_{suffix}", image, (1.0, 1.0, 1.0), labels)
            cases[f"{subject}_{suffix}"] = {"subject": subject, "source": source, **entry}
    write_dataset_json(raw, num_training=len(cases), extra={"name": raw.name})
    case_to_subject = {case: entry["subject"] for case, entry in cases.items()}
    folds = [(list(subjects_train), list(subjects_val))]
    write_splits(raw, grouped_splits(case_to_subject, folds))
    manifest = {
        "protocol": "fixed",
        "cases": cases,
        "case_to_subject": case_to_subject,
        "folds_subjects": [{"train": list(subjects_train), "val": list(subjects_val)}],
        "sources": ["reconstruction", "reference"],
        "provenance": {"git_commit": "abc"},
    }
    (raw / "sonovision_export.json").write_text(json.dumps(manifest, indent=2))
    return manifest


SOURCE_ARMS = ["rec_only:reconstruction:reconstruction", "mixed:reconstruction+reference:reconstruction"]


def test_study_dataset_has_one_fold_per_arm_over_the_same_pool(tmp_path):
    from sonovision.training.nnunet_study import case_list_sha256, derive_study_dataset, parse_arm, pool_sha256

    base = tmp_path / "raw" / "Dataset501_Base"
    _base_export(base)
    base_listing = {p.relative_to(base): p.read_bytes() for p in sorted(base.rglob("*")) if p.is_file()}
    target = tmp_path / "raw" / "Dataset503_Study"
    manifest = derive_study_dataset(base, target, [parse_arm(text) for text in SOURCE_ARMS])

    # The base dataset is only read.
    assert {p.relative_to(base): p.read_bytes() for p in sorted(base.rglob("*")) if p.is_file()} == base_listing
    # Same pool: every image and label of the base export, byte for byte (so one fingerprint and one plan).
    all_cases = sorted(manifest["cases"])
    assert len(all_cases) == 6 and pool_sha256(target, all_cases) == pool_sha256(base, all_cases)
    assert manifest["pool"] == {"cases": 6, "files_sha256": pool_sha256(base, all_cases)}
    assert json.loads((target / "dataset.json").read_text())["numTraining"] == 6
    # One fold per arm: the same training subjects, and the same reconstruction-only validation cases.
    assert read_splits(target) == [
        {"train": ["a_rec", "b_rec"], "val": ["c_rec"]},
        {"train": ["a_rec", "a_ref", "b_rec", "b_ref"], "val": ["c_rec"]},
    ]
    rec_only, mixed = manifest["arms"]
    assert (rec_only["name"], rec_only["fold"], mixed["name"], mixed["fold"]) == ("rec_only", 0, "mixed", 1)
    assert rec_only["train_subjects"] == mixed["train_subjects"] == ["a", "b"]
    assert rec_only["val"] == mixed["val"] == ["c_rec"]
    assert rec_only["val_cases_sha256"] == mixed["val_cases_sha256"] == case_list_sha256(["c_rec"])
    assert rec_only["train_cases_sha256"] != mixed["train_cases_sha256"]
    assert set(rec_only["train"]) < set(mixed["train"])
    assert manifest["unused_cases"] == ["c_ref"]  # in the planning pool, used by no arm
    assert manifest["folds_subjects"] == [{"train": ["a", "b"], "val": ["c"]}] * 2
    assert manifest["derived_from"]["dataset"] == "Dataset501_Base" and manifest["protocol"] == "study_arms"
    assert json.loads((target / "sonovision_export.json").read_text()) == manifest
    assert case_list_sha256(["b", "a"]) == case_list_sha256(["a", "b"]) != case_list_sha256(["a"])

    # Deriving again from the same base gives the same manifest (no time stamp, no machine path of its own).
    again = derive_study_dataset(base, tmp_path / "elsewhere" / "Dataset503_Study", [parse_arm(t) for t in SOURCE_ARMS])
    assert again == manifest
    with pytest.raises(FileExistsError):
        derive_study_dataset(base, target, [parse_arm(text) for text in SOURCE_ARMS])
    derive_study_dataset(base, target, [parse_arm(SOURCE_ARMS[0])], overwrite=True)
    assert len(read_splits(target)) == 1
    assert not [p for p in target.parent.iterdir() if p.name.startswith(".")]  # no staging leftovers


def test_study_dataset_refuses_bad_arms_and_bases(tmp_path):
    from sonovision.training.nnunet_study import Arm, arm_folds, derive_study_dataset, parse_arm

    assert parse_arm("mixed:reconstruction+reference:reconstruction") == Arm(
        "mixed", ("reconstruction", "reference"), ("reconstruction",)
    )
    for text in ("mixed", "mixed:reconstruction", ":a:b", "a b:x:y", "m:x+x:y", "m:x+:y"):
        with pytest.raises(ValueError):
            parse_arm(text)
    base = tmp_path / "raw" / "Dataset501_Base"
    manifest = _base_export(base)
    target = tmp_path / "raw" / "Dataset503_Study"
    arms = [parse_arm(text) for text in SOURCE_ARMS]
    with pytest.raises(ValueError, match="unknown source"):
        arm_folds(manifest, [parse_arm("x:frames:reconstruction")])
    with pytest.raises(ValueError, match="unique"):
        arm_folds(manifest, [arms[0], arms[0]])
    with pytest.raises(ValueError, match="at least one arm"):
        arm_folds(manifest, [])
    with pytest.raises(ValueError, match="exactly one fold"):
        arm_folds({**manifest, "folds_subjects": manifest["folds_subjects"] * 2}, arms)
    # An arm must have a case for every subject: here subject b has no source volume.
    partial = {**manifest, "cases": {k: v for k, v in manifest["cases"].items() if k != "b_ref"}}
    with pytest.raises(ValueError, match=r"arm ref: no train case for subject\(s\) \['b'\]"):
        arm_folds(partial, [parse_arm("ref:reference:reconstruction")])
    with pytest.raises(ValueError, match="must not be the base"):
        derive_study_dataset(base, base, arms)
    derive_study_dataset(base, target, arms)
    with pytest.raises(ValueError, match="itself a study dataset"):
        derive_study_dataset(target, tmp_path / "raw" / "Dataset504_Again", arms)
    (base / "labelsTr" / "c_ref.nii.gz").unlink()
    with pytest.raises(FileNotFoundError):
        derive_study_dataset(base, tmp_path / "raw" / "Dataset505_Broken", arms)
    assert not (tmp_path / "raw" / "Dataset505_Broken").exists()
    assert not [p for p in (tmp_path / "raw").iterdir() if p.name.startswith(".")]


def test_derive_command_writes_the_study_dataset_and_plan_only_skips_preprocessing(tmp_path, monkeypatch):
    from sonovision.cli import nnunet as cli

    _base_export(tmp_path / "nnunet" / "raw" / "Dataset501_Base")
    base = ["--root", str(tmp_path / "nnunet"), "--results", str(tmp_path / "results")]
    parser = cli.build_parser()
    arms = [part for text in SOURCE_ARMS for part in ("--arm", text)]
    cli.derive(parser.parse_args(["derive", *base, "--dataset", "501", "--to", "503", "--name", "Study", *arms]))
    study = tmp_path / "nnunet" / "raw" / "Dataset503_Study"
    assert len(read_splits(study)) == 2 and len(list((study / "imagesTr").iterdir())) == 6
    with pytest.raises(SystemExit, match="not empty"):
        cli.derive(parser.parse_args(["derive", *base, "--dataset", "501", "--to", "503", "--name", "Study", *arms]))
    with pytest.raises(SystemExit, match="another dataset id"):
        cli.derive(parser.parse_args(["derive", *base, "--dataset", "501", "--to", "501", "--name", "Study", *arms]))
    with pytest.raises(SystemExit, match="already used"):
        cli.derive(parser.parse_args(["derive", *base, "--dataset", "501", "--to", "503", "--name", "Other", *arms]))

    preprocessed = tmp_path / "nnunet" / "preprocessed" / "Dataset503_Study"
    commands: list[list[str]] = []
    monkeypatch.setattr(cli, "_nnunet_script", lambda name: name)

    def planner(command, **_):
        commands.append(list(command))
        (preprocessed / "Plans.json").write_text(
            json.dumps({"configurations": {"3d_fullres": {"data_identifier": "nnUNetPlans_3d_fullres"}}})
        )

    monkeypatch.setattr(cli.subprocess, "run", planner)
    cli.prepare(parser.parse_args(["prepare", *base, "--dataset", "503", "--plan-only"]))
    assert "--no_pp" in commands[-1]
    assert read_splits(preprocessed) == read_splits(study)  # both arms installed
    paths = NnUNetPaths.under(tmp_path / "nnunet", tmp_path / "results")
    with pytest.raises(SystemExit, match="rerun prepare --configurations 3d_fullres"):
        cli._require_prepared(paths, "Dataset503_Study", "Plans", "3d_fullres")


def test_export_fails_instead_of_hanging_when_a_worker_is_killed(tmp_path, monkeypatch):
    import os
    import signal
    from types import SimpleNamespace

    from sonovision.training import nnunet_volumes

    def export_subject(subject, **_):
        if subject == "b":
            os.kill(os.getpid(), signal.SIGKILL)  # what the kernel's out-of-memory killer does
        return {f"{subject}_rec": {"subject": subject}}

    monkeypatch.setattr(nnunet_volumes, "_export_subject", export_subject)
    dataset = SimpleNamespace(is_synthetic=True, reference_labels_trainable=False, subject_ids=["a", "b", "c"])
    reconstructor = SimpleNamespace(info=SimpleNamespace(to_dict=dict))
    with pytest.raises(RuntimeError, match="worker process died"):
        nnunet_volumes.export_volume_cases(dataset, reconstructor, ["a", "b", "c"], tmp_path, workers=2)
    assert not nnunet_volumes._POOL_STATE
    manifest = nnunet_volumes.export_volume_cases(dataset, reconstructor, ["a", "c"], tmp_path, workers=2)
    assert manifest["case_to_subject"] == {"a_rec": "a", "c_rec": "c"}


def test_fixed_protocol_refuses_a_split_that_separates_one_patients_kidneys(tmp_path):
    from types import SimpleNamespace

    from sonovision.cli.nnunet import protocol_folds
    from sonovision.data.datasets.manifest import save_split

    subjects = ["1L", "1R", "2L", "2R", "3L", "3R"]
    groups = {s: s[:-1] for s in subjects}
    dataset = SimpleNamespace(subject_ids=subjects, groups=groups)
    path = tmp_path / "splits.json"
    split = save_split(path, subjects, (0.34, 0.33, 0.33), 0, groups)
    exported, folds = protocol_folds(dataset, "fixed", str(path))
    assert exported == sorted([*split["train"], *split["val"]]) and folds == [(split["train"], split["val"])]

    # A hand-edited file: one kidney of a training patient moved to test. Coverage and disjointness still hold.
    record = json.loads(path.read_text())
    moved = record["splits"]["train"].pop()
    record["splits"]["test"].append(moved)
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=f"group '{groups[moved]}' is in both"):
        protocol_folds(dataset, "fixed", str(path))
    # Without groups (a dataset with independent subjects) the same file is accepted.
    protocol_folds(SimpleNamespace(subject_ids=subjects, groups=None), "fixed", str(path))
