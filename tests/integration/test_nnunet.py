"""nnU-Net export CLI (CPU, no nnunetv2) and one tiny end-to-end plan/train/predict run (slow, needs nnunetv2)."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from sonovision.data.datasets.manifest import save_split

ROOT = Path(__file__).resolve().parents[2]
TINY = ("+experiment=synthetic_train_smoke", "nnunet.reference_spacing_mm=1.6")


def _split_file(tmp_path: Path) -> tuple[Path, dict[str, list[str]]]:
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
        cfg = compose(config_name="config", overrides=["+experiment=synthetic_train_smoke"])
        dataset = instantiate(cfg.data)
    path = tmp_path / "splits.json"
    split = save_split(path, list(dataset.subject_ids), (0.34, 0.33, 0.33), 0, dataset.groups)
    return path, split


def _export(tmp_path: Path, *extra: str) -> subprocess.CompletedProcess:
    tmp_path.mkdir(parents=True, exist_ok=True)
    splits, _ = _split_file(tmp_path)
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "sonovision.cli.nnunet_export",
            *TINY,
            f"nnunet.splits_file={splits}",
            f"nnunet.root={tmp_path}/nnunet",
            f"nnunet.results={tmp_path}/results",
            f"paths.cache_dir={tmp_path}/cache",
            f"hydra.run.dir={tmp_path}/run",
            *extra,
        ],
        cwd=ROOT,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2"},
        text=True,
        capture_output=True,
        timeout=300,
        check=True,
    )


def test_export_writes_grouped_fixed_split_without_test_subjects(tmp_path):
    _export(tmp_path)
    _, split = _split_file(tmp_path)
    dataset_dir = tmp_path / "nnunet" / "raw" / "Dataset501_TrustedKidney3D"
    cases = sorted(p.name.removesuffix("_0000.nii.gz") for p in (dataset_dir / "imagesTr").iterdir())
    expected = sorted(f"{s}_{suffix}" for s in [*split["train"], *split["val"]] for suffix in ("rec", "ref"))
    assert cases == expected
    assert not any(case.startswith(tuple(split["test"])) for case in cases)
    splits = json.loads((dataset_dir / "splits_final.json").read_text())
    assert splits == [
        {
            "train": sorted(f"{s}_{x}" for s in split["train"] for x in ("rec", "ref")),
            "val": sorted(f"{s}_{x}" for s in split["val"] for x in ("rec", "ref")),
        }
    ]
    dataset_json = json.loads((dataset_dir / "dataset.json").read_text())
    assert dataset_json["numTraining"] == len(cases) and dataset_json["labels"]["ignore"] == 2
    record = json.loads((dataset_dir / "sonovision_export.json").read_text())
    assert record["protocol"] == "fixed" and record["sources"] == ["reconstruction", "reference"]
    assert {entry["source"] for entry in record["cases"].values()} == {"reconstruction", "reference"}
    # A second export into the same folder is refused unless overwrite is set.
    with pytest.raises(subprocess.CalledProcessError):
        _export(tmp_path)
    # A failing overwrite (bad protocol inputs) leaves the existing export untouched.
    with pytest.raises(subprocess.CalledProcessError):
        _export(tmp_path, "nnunet.overwrite=true", "nnunet.splits_file=null")
    assert len(list((dataset_dir / "imagesTr").iterdir())) == len(cases)
    _export(tmp_path, "nnunet.overwrite=true", "nnunet.sources=[reconstruction]")
    assert len(list((dataset_dir / "imagesTr").iterdir())) == len(cases) // 2
    assert not [p for p in dataset_dir.parent.iterdir() if p.name.startswith(".")]  # no staging leftovers


def test_export_refuses_two_spacings_in_one_dataset(tmp_path):
    """The source volumes must be resampled to the reconstruction grid spacing (1.6 mm in the tiny config)."""
    with pytest.raises(subprocess.CalledProcessError) as failure:
        _export(tmp_path, "nnunet.reference_spacing_mm=1.0")
    assert "differs from nnunet.reference_spacing_mm=1" in failure.value.stderr
    assert not (tmp_path / "nnunet" / "raw" / "Dataset501_TrustedKidney3D").exists()
    _export(tmp_path, "nnunet.reference_spacing_mm=1.0", "nnunet.sources=[reference]")  # one source, one spacing


def test_evaluate_refuses_training_subjects_before_any_case_runs(tmp_path, monkeypatch):
    from hydra.utils import get_class

    from sonovision.cli import common

    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
        cfg = compose(
            config_name="config",
            overrides=[
                "+experiment=synthetic_train_smoke",
                "seg=threshold",
                "split=all",
                f"paths.cache_dir={tmp_path}/cache",
            ],
        )
        subjects = list(instantiate(cfg.data).subject_ids)
    assert len(subjects) > 2
    cases: list[str] = []
    monkeypatch.setattr(common, "prepare_run", lambda cfg: tmp_path)
    monkeypatch.setattr(common, "run_case", lambda sweep, *args, **kwargs: cases.append(sweep.subject_id))
    # The last selected subject is a training subject of the model: nothing may run before the refusal.
    monkeypatch.setattr(get_class(cfg.seg._target_), "training_subjects", frozenset(subjects[-1:]), raising=False)
    with pytest.raises(ValueError, match=f"{subjects[-1]}: training subject"):
        common.run(cfg, sync=False)
    assert cases == [] and not (tmp_path / "summary.json").exists()


@pytest.mark.slow
def test_tiny_nnunet_plan_train_predict_round_trip(tmp_path, monkeypatch):
    """Export, plan, preprocess, train 1 short epoch on CPU, then segment through NnUNetSegmenter."""
    pytest.importorskip("nnunetv2")
    import torch
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

    from sonovision.cli import nnunet as cli
    from sonovision.data.types import Volume
    from sonovision.seg.nnunet import NnUNetSegmenter
    from sonovision.training import nnunet_trainers

    class nnUNetTrainer_tinyTest(nnUNetTrainer):  # noqa: N801
        def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cpu")):  # noqa: B008
            super().__init__(plans, configuration, fold, dataset_json, device)
            self.num_epochs, self.num_iterations_per_epoch, self.num_val_iterations_per_epoch = 1, 2, 1

    monkeypatch.setitem(nnunet_trainers.TRAINERS, "nnUNetTrainer_tinyTest", nnUNetTrainer_tinyTest)
    monkeypatch.setenv("nnUNet_n_proc_DA", "1")
    monkeypatch.setenv("nnUNet_def_n_proc", "1")
    _export(tmp_path)
    common = {"root": str(tmp_path / "nnunet"), "results": str(tmp_path / "results"), "dataset": 501}
    cli.prepare(
        argparse.Namespace(**common, planner="nnUNetPlannerResEncM", configurations=["3d_fullres"], processes=1)
    )
    preprocessed = tmp_path / "nnunet" / "preprocessed" / "Dataset501_TrustedKidney3D"
    assert json.loads((preprocessed / "splits_final.json").read_text()) == json.loads(
        (tmp_path / "nnunet" / "raw" / "Dataset501_TrustedKidney3D" / "splits_final.json").read_text()
    )
    train_args = {
        **common,
        "configuration": "3d_fullres",
        "fold": 0,
        "trainer": "nnUNetTrainer_tinyTest",
        "plans": "nnUNetResEncUNetMPlans",
        "device": "cpu",
        "continue_training": False,
    }
    model_dir = (
        tmp_path
        / "results"
        / "Dataset501_TrustedKidney3D"
        / "nnUNetTrainer_tinyTest__nnUNetResEncUNetMPlans__3d_fullres"
    )
    _, split = _split_file(tmp_path)
    # The record is on disk before the first epoch: a training that dies still names its training subjects.
    with monkeypatch.context() as patch:
        patch.setattr(nnUNetTrainer_tinyTest, "run_training", lambda self: (_ for _ in ()).throw(KeyboardInterrupt()))
        with pytest.raises(KeyboardInterrupt):
            cli.train(argparse.Namespace(**train_args))
    record = json.loads((model_dir / "fold_0" / "sonovision_training.json").read_text())
    assert record["status"] == "running" and record["train_subjects"] == sorted(split["train"])
    cli.train(argparse.Namespace(**train_args))
    record = json.loads((model_dir / "fold_0" / "sonovision_training.json").read_text())
    assert record["status"] == "finished"
    assert record["train_cases"] == 2 and record["val_cases"] == 2
    assert record["nnunetv2"] == "2.8.1"  # the pinned version, read from the installed package
    assert record["train_subjects"] == sorted(split["train"]) and record["val_subjects"] == sorted(split["val"])

    segmenter = NnUNetSegmenter(model_dir=model_dir, device="cpu", save_probability=True, foreground_threshold=0.5)
    import SimpleITK as sitk  # noqa: N813

    from sonovision.data.types import VolumeGrid

    image = sitk.ReadImage(str(next((model_dir.parents[2] / "nnunet").glob("**/imagesTr/*_rec_0000.nii.gz"))))
    array = sitk.GetArrayFromImage(image).astype(np.float32)
    grid = VolumeGrid(shape_zyx=array.shape, spacing_xyz=image.GetSpacing())
    result = segmenter.segment(Volume(array, grid, "intensity"))
    assert result.labels.array.shape == array.shape
    probability = result.extras["foreground_probability"]
    assert probability.shape == array.shape and probability.min() >= 0.0 and probability.max() <= 1.0
    assert result.extras["trainer"] == "nnUNetTrainer_tinyTest" and result.extras["mirror_axes"] == [0, 1, 2]
    assert segmenter.training_subjects == frozenset(split["train"])
    assert segmenter.model.training_subjects_known and result.extras["training_subjects_known"] is True
    cli.train(argparse.Namespace(**{**train_args, "continue_training": True}))  # same export: resumes (0 epochs left)

    # A re-export invalidates the preprocessed data: train refuses until prepare runs again.
    _export(tmp_path, "nnunet.overwrite=true", "nnunet.sources=[reconstruction]")
    with pytest.raises(SystemExit, match="rerun prepare"):
        cli.train(argparse.Namespace(**train_args))
    # prepare then works on the changed cases and splits (nnU-Net's planner would assert on the old splits),
    # and plans from the new export's fingerprint.
    old_fingerprint = json.loads((preprocessed / "dataset_fingerprint.json").read_text())
    cli.prepare(
        argparse.Namespace(**common, planner="nnUNetPlannerResEncM", configurations=["3d_fullres"], processes=1)
    )
    new_fingerprint = json.loads((preprocessed / "dataset_fingerprint.json").read_text())
    assert len(new_fingerprint["spacings"]) == len(old_fingerprint["spacings"]) // 2
    assert len(json.loads((preprocessed / "splits_final.json").read_text())[0]["train"]) == 1
    # The old checkpoint was trained on the previous export: --continue refuses it, a fresh training replaces it.
    with pytest.raises(SystemExit, match="another export or split"):
        cli.train(argparse.Namespace(**{**train_args, "continue_training": True}))
    cli.train(argparse.Namespace(**train_args))
    record = json.loads((model_dir / "fold_0" / "sonovision_training.json").read_text())
    assert record["train_cases"] == 1 and record["status"] == "finished"
    # The replaced training's validation predictions (the *_ref cases) are gone, so nnU-Net scored only the new ones.
    scored = json.loads((model_dir / "fold_0" / "validation" / "summary.json").read_text())["metric_per_case"]
    assert len(scored) == 1 and not list((model_dir / "fold_0" / "validation").glob("*_ref.nii.gz"))


@pytest.mark.slow
def test_tiny_2d_frames_lateral_mirror_and_frame_stack(tmp_path, monkeypatch, caplog):
    """2D frames: grouped export, the lateral-only trainer, and frame-stack prediction (one case per frame)."""
    pytest.importorskip("nnunetv2")
    import torch

    from sonovision.cli import nnunet as cli
    from sonovision.seg.nnunet import NnUNetModel
    from sonovision.training import nnunet_trainers
    from sonovision.training.nnunet_export import grouped_splits, write_dataset_json, write_frame_case, write_splits

    class nnUNetTrainer_tinyLateral(nnunet_trainers.nnUNetTrainer_250epochs_lateralMirror):  # noqa: N801
        def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cpu")):  # noqa: B008
            super().__init__(plans, configuration, fold, dataset_json, device)
            self.num_epochs, self.num_iterations_per_epoch, self.num_val_iterations_per_epoch = 1, 2, 1

    monkeypatch.setitem(nnunet_trainers.TRAINERS, "nnUNetTrainer_tinyLateral", nnUNetTrainer_tinyLateral)
    monkeypatch.setenv("nnUNet_n_proc_DA", "1")
    monkeypatch.setenv("nnUNet_def_n_proc", "1")
    raw = tmp_path / "nnunet" / "raw" / "Dataset511_TinyFrames"
    rng = np.random.default_rng(0)
    case_to_subject = {}
    for subject in ("k1", "k2", "k3"):
        for index in range(4):
            frame = rng.random((40, 32)).astype(np.float32) * 0.2
            mask = np.zeros((40, 32), dtype=np.int64)
            mask[10 + index : 25, 8:24] = 1
            frame[mask > 0] += 0.6
            case = f"{subject}_f{index:03d}"
            write_frame_case(raw, case, frame, (0.6, 0.6), mask)  # (row_mm, col_mm)
            case_to_subject[case] = subject
    write_dataset_json(raw, num_training=len(case_to_subject))
    write_splits(raw, grouped_splits(case_to_subject, [(["k1", "k2"], ["k3"])]))
    common = {"root": str(tmp_path / "nnunet"), "results": str(tmp_path / "results"), "dataset": 511}
    cli.prepare(argparse.Namespace(**common, planner="nnUNetPlannerResEncM", configurations=["2d"], processes=1))
    cli.train(
        argparse.Namespace(
            **common,
            configuration="2d",
            fold=0,
            trainer="nnUNetTrainer_tinyLateral",
            plans="nnUNetResEncUNetMPlans",
            device="cpu",
            continue_training=False,
        )
    )
    loads: list[int] = []
    load_state_dict = torch.nn.Module.load_state_dict

    def counting_load(self, *args, **kwargs):
        loads.append(1)
        return load_state_dict(self, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "load_state_dict", counting_load)
    model_dir = tmp_path / "results" / "Dataset511_TinyFrames" / "nnUNetTrainer_tinyLateral__nnUNetResEncUNetMPlans__2d"
    # A hand-written dataset has no sonovision_export.json: the subjects are unknown, never the case names.
    record = json.loads((model_dir / "fold_0" / "sonovision_training.json").read_text())
    assert record["train_subjects"] is None and record["val_subjects"] is None and record["train_cases"] == 8
    with caplog.at_level("WARNING", logger="sonovision.seg.nnunet"):
        model = NnUNetModel(model_dir, device="cpu")
    assert model.training_subjects is None and not model.training_subjects_known
    assert "training subjects of fold(s) 0 are not recorded" in caplog.text
    assert model.describe()["training_subjects_known"] is False
    assert model.is_2d and model.mirror_axes == (1,)  # never a depth flip, in training or at inference
    frames = rng.random((5, 40, 32)).astype(np.float32)
    probabilities = model.predict_frame_stack(frames, (0.6, 0.6))
    assert probabilities.shape == (2, 5, 40, 32)
    # One fold: the weights load once, not once per frame (nnU-Net's predictor reloads them on every call).
    assert len(loads) == 1
    # Several folds still load fold after fold, and average to the same result when the folds are equal.
    twice = NnUNetModel(model_dir, folds=(0, 0), device="cpu").predict_frame_stack(frames[:2], (0.6, 0.6))
    np.testing.assert_allclose(twice, probabilities[:, :2], atol=1e-5)
    assert len(loads) > 3
    np.testing.assert_allclose(probabilities.sum(axis=0), 1.0, atol=1e-4)
    # Each frame is its own nnU-Net case, as in training: its z-score uses that frame's statistics only.
    # Rescaling one frame therefore changes nothing (a z-score ignores scale), for it or its neighbours.
    scaled = frames.copy()
    scaled[2] *= 3.0
    np.testing.assert_allclose(model.predict_frame_stack(scaled, (0.6, 0.6)), probabilities, atol=1e-4)
    alone = model.predict_frame_stack(frames[1:2], (0.6, 0.6))
    np.testing.assert_allclose(alone[:, 0], probabilities[:, 1], atol=1e-5)
    # Passing the stack as ONE case would use sweep-wide statistics: the rescaled frame shifts every frame.
    spacing_zyx = (999.0, 0.6, 0.6)
    as_one_case = model._predict(frames[None], spacing_zyx)
    assert np.abs(model._predict(scaled[None], spacing_zyx) - as_one_case).max() > 1e-3
    with pytest.raises(ValueError):
        model.predict_frame_stack(frames[0], (0.6, 0.6))  # a single frame must be passed as a stack


def test_parallel_export_matches_serial(tmp_path):
    import SimpleITK as sitk  # noqa: N813

    _export(tmp_path / "serial")
    _export(tmp_path / "parallel", "nnunet.workers=2")
    serial = tmp_path / "serial" / "nnunet" / "raw" / "Dataset501_TrustedKidney3D"
    parallel = tmp_path / "parallel" / "nnunet" / "raw" / "Dataset501_TrustedKidney3D"
    files = sorted(p.relative_to(serial) for p in serial.rglob("*.nii.gz"))
    assert files == sorted(p.relative_to(parallel) for p in parallel.rglob("*.nii.gz"))
    for name in files:
        np.testing.assert_array_equal(
            sitk.GetArrayFromImage(sitk.ReadImage(str(serial / name))),
            sitk.GetArrayFromImage(sitk.ReadImage(str(parallel / name))),
        )
    assert json.loads((serial / "splits_final.json").read_text()) == json.loads(
        (parallel / "splits_final.json").read_text()
    )
