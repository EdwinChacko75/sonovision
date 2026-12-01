"""Actual Hydra entrypoints and one complete persisted CPU experiment."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from sonovision.data.io import load_volume

ROOT = Path(__file__).resolve().parents[2]


def cli(command, *arguments):
    return subprocess.run(
        [sys.executable, "-m", f"sonovision.cli.{command}", *arguments],
        cwd=ROOT,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
        text=True,
        capture_output=True,
        timeout=60,
        check=True,
    )


@pytest.mark.parametrize(
    "command", ["synth", "reconstruct", "segment", "evaluate", "benchmark", "viewer", "train", "train_frames"]
)
def test_cli_help_resolves_all_entrypoints(command):
    assert "Hydra" in cli(command, "--help").stdout


def test_actual_hydra_cpu_pipeline(tmp_path):
    result = cli(
        "evaluate", "+experiment=synthetic_smoke", f"hydra.run.dir={tmp_path}", f"paths.cache_dir={tmp_path}/cache"
    )
    assert "Educational" in result.stdout
    summary = json.loads((tmp_path / "summary.json").read_text())
    subject = summary["subjects"][0]
    volume = load_volume(tmp_path / subject / "reconstruction.nii.gz")
    labels = load_volume(tmp_path / subject / "segmentation.nii.gz")
    assert volume.grid.same_geometry(labels.grid)
    assert (tmp_path / "environment.json").is_file()
    assert (tmp_path / "dataset.json").is_file()
    assert (tmp_path / "config.yaml").is_file()
    report = json.loads((tmp_path / subject / "metrics.json").read_text())
    assert report["metadata"]["synthetic"] is True
    assert set(report["metadata"]["fitting_frame_ids"]).isdisjoint(report["metadata"]["withheld_frame_ids"])
    assert summary["metrics"]["whole_organ_dice"]["defined_count"] == 1
    diagnostics = tmp_path / subject / "diagnostics"
    assert (diagnostics / "segmentation_errors.png").is_file()
    assert (diagnostics / "frame_scores.png").is_file()
    assert (diagnostics / "index.html").is_file()


def test_dynunet_threshold_and_probability_are_overridable():
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
        for name in ("dynunet_kidney", "dynunet_tiny", "dynunet_bone"):
            cfg = compose(
                config_name="config",
                overrides=[f"seg={name}", "seg.foreground_threshold=0.4", "seg.save_probability=true"],
            )
            assert cfg.seg.foreground_threshold == 0.4 and cfg.seg.save_probability is True


def test_smoke_experiment_allows_segmenter_replacement():
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
        cfg = compose(config_name="config", overrides=["+experiment=synthetic_smoke", "seg=dynunet_tiny"])
    assert cfg.seg._target_ == "sonovision.seg.dynunet.DynUNetSegmenter"
    assert "min_component_voxels" not in cfg.seg


@pytest.mark.parametrize("experiment", ["ultranerf_studio_smoke", "ultragauss_smoke"])
def test_neural_reconstruction_hydra_fit_and_checkpoint_inference(tmp_path, experiment):
    root = tmp_path / "fit"
    arguments = [
        f"+experiment={experiment}",
        "data=synthetic_tiny",
        "recon.steps_per_epoch=2",
        "trainer.max_steps=2",
        "diagnostics.enabled=false",
        f"paths.cache_dir={tmp_path}/cache",
    ]
    cli("reconstruct", *arguments, f"hydra.run.dir={root}")
    subject = json.loads((root / "summary.json").read_text())["subjects"][0]
    report = json.loads((root / subject / "metrics.json").read_text())
    reconstruction = report["metadata"]["reconstruction"]
    assert reconstruction["render_mode"] == "model"
    assert reconstruction["method"]["status"] == "adapted_reimplementation"
    membership = json.loads((root / "reconstruction_training" / subject / "membership.json").read_text())
    test_ids = set(report["metadata"]["withheld_frame_ids"])
    assert test_ids.isdisjoint(membership["fitting_frame_ids"])
    assert test_ids.isdisjoint(membership["validation_frame_ids"])
    assert set(membership["fitting_frame_ids"]).isdisjoint(membership["validation_frame_ids"])
    checkpoint = reconstruction["extras"]["checkpoint_path"]
    reused = tmp_path / "inference"
    cli("reconstruct", *arguments, f"recon.checkpoint_path={checkpoint}", f"hydra.run.dir={reused}")
    again = json.loads((reused / subject / "metrics.json").read_text())
    assert (
        again["metadata"]["reconstruction"]["extras"]["checkpoint_sha256"]
        == reconstruction["extras"]["checkpoint_sha256"]
    )

    def values(r):
        return {m["name"]: m["value"] for m in r["metrics"] if m["category"] != "runtime"}

    assert values(again) == values(report)
    # The checkpoint render is cached as a volume-only entry; evaluation never takes it as a hit.
    method = again["method"]
    entries = sorted((tmp_path / "cache" / "reconstructions" / method).glob("*.npz.json"))
    assert len(entries) == 1
    sidecar = json.loads(entries[0].read_text())
    assert sidecar["render_mode"] == "model"
    assert sidecar["key_payload"]["params"]["checkpoint_sha256"] == reconstruction["extras"]["checkpoint_sha256"]
    assert again["metadata"]["reconstruction_cache"]["hit"] is False
    assert report["metadata"]["reconstruction_cache"] is None  # the fresh fit is never cached
    third = tmp_path / "inference-again"
    cli("reconstruct", *arguments, f"recon.checkpoint_path={checkpoint}", f"hydra.run.dir={third}")
    once_more = json.loads((third / subject / "metrics.json").read_text())
    assert once_more["metadata"]["reconstruction_cache"]["hit"] is False
    assert once_more["metadata"]["reconstruction"]["render_mode"] == "model"
    assert values(once_more) == values(report)


def test_split_all_runs_every_subject_and_unknown_split_is_rejected(tmp_path):
    result = cli(
        "reconstruct",
        "+experiment=synthetic_smoke",
        "split=all",
        f"hydra.run.dir={tmp_path}",
        f"paths.cache_dir={tmp_path}/cache",
    )
    assert "Educational" in result.stdout
    summary = json.loads((tmp_path / "summary.json").read_text())
    splits = json.loads((tmp_path / "splits.json").read_text())
    everyone = sorted(s for name in ("train", "val", "test") for s in splits["splits"][name])
    assert sorted(summary["subjects"]) == everyone and len(everyone) > 1
    with pytest.raises(subprocess.CalledProcessError):
        cli(
            "reconstruct",
            "+experiment=synthetic_smoke",
            "split=everything",
            f"hydra.run.dir={tmp_path / 'bad'}",
            f"paths.cache_dir={tmp_path}/cache",
        )


def test_evaluate_reuses_cached_reconstruction_across_runs(tmp_path):
    arguments = ["+experiment=synthetic_smoke", "diagnostics.enabled=false", f"paths.cache_dir={tmp_path}/cache"]
    reports = []
    for name in ("first", "second"):
        cli("evaluate", *arguments, f"hydra.run.dir={tmp_path / name}")
        subject = json.loads((tmp_path / name / "summary.json").read_text())["subjects"][0]
        reports.append(json.loads((tmp_path / name / subject / "metrics.json").read_text()))
    first, second = reports

    def values(r):
        return {m["name"]: m["value"] for m in r["metrics"] if m["category"] != "runtime"}

    def runtime(r, name):
        return next(m["value"] for m in r["metrics"] if m["name"] == name)

    assert runtime(first, "reconstruction_cache_hit") == 0 and runtime(second, "reconstruction_cache_hit") == 1
    assert runtime(first, "reconstruction_fit_seconds") == runtime(second, "reconstruction_fit_seconds")
    assert values(first) == values(second)
    cache_record = second["metadata"]["reconstruction_cache"]
    assert cache_record["hit"] is True
    assert cache_record["created_by"]["experiment_name"] == "synthetic_smoke"
    assert cache_record["created_by"]["run_dir"] == str(tmp_path / "first")
    assert Path(cache_record["path"]).is_relative_to(tmp_path / "cache" / "reconstructions" / "compounding")
    cli("evaluate", *arguments, "cache.reconstructions=off", f"hydra.run.dir={tmp_path / 'off'}")
    subject = json.loads((tmp_path / "off" / "summary.json").read_text())["subjects"][0]
    off = json.loads((tmp_path / "off" / subject / "metrics.json").read_text())
    assert off["metadata"]["reconstruction_cache"] is None
    assert runtime(off, "reconstruction_cache_hit") == 0


def test_evaluate_after_run_sync_pushes_records_once_and_synth_never(tmp_path, monkeypatch, fake_aws_installer):
    bin_dir = tmp_path / "bin"
    fake_aws_installer(bin_dir)
    log = tmp_path / "aws.log"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("FAKE_AWS_LOG", str(log))
    root = tmp_path / "outputs"
    cli(
        "evaluate",
        "+experiment=synthetic_smoke",
        "diagnostics.enabled=false",
        "sync.after_run=records",
        "sync.bucket=test-bucket",
        f"paths.output_root={root}",
        f"paths.cache_dir={tmp_path}/cache",
        f"hydra.run.dir={root}/smoke-run",
    )
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) == 1
    assert calls[0][:4] == ["s3", "sync", str(root / "smoke-run"), "s3://test-bucket/outputs/smoke-run"]
    assert "*.json" in calls[0] and "*.ckpt" not in calls[0]
    cli(
        "synth",
        "+experiment=synthetic_smoke",
        "sync.after_run=records",
        f"paths.output_root={root}",
        f"hydra.run.dir={root}/synth-run",
    )
    assert (root / "synth-run" / "dataset").is_dir()
    assert len(log.read_text().splitlines()) == 1  # a dataset manifest is not a run


def test_evaluate_runs_the_frames_route_from_hydra(tmp_path):
    arguments = [
        "+experiment=synthetic_smoke",
        "seg=frames_intensity",
        "diagnostics.enabled=false",
        f"paths.cache_dir={tmp_path}/cache",
    ]
    for name in ("first", "second"):
        cli("evaluate", *arguments, f"hydra.run.dir={tmp_path / name}")
    subject = json.loads((tmp_path / "first" / "summary.json").read_text())["subjects"][0]
    case = tmp_path / "first" / subject
    labels = load_volume(case / "segmentation.nii.gz")
    assert labels.grid.same_geometry(load_volume(case / "reconstruction.nii.gz").grid)
    assert load_volume(case / "foreground_probability.nii.gz").grid.same_geometry(labels.grid)
    metadata = json.loads((case / "metadata.json").read_text())
    assert metadata["segmentation_route"] == "frames"
    assert metadata["frame_segmentation"]["n_frames_segmented"] == len(metadata["fitting_frame_ids"])
    second = json.loads((tmp_path / "second" / subject / "metadata.json").read_text())
    fusion = second["frame_segmentation"]["fusion_cache"]
    assert fusion["hit"] is True
    assert Path(fusion["path"]).parent.name == "compounding.frame_foreground_probability"


FRAMES_2P5D_AUGMENTED = (
    "seg.frame_segmenter.model.in_channels=3",
    "training.aug.gain=[0.75,1.33]",
    "training.aug.gamma=[0.7,1.5]",
    "training.aug.tgc_ramp=0.2",
    "training.aug.blur_sigma_px=1.0",
    "training.aug.blur_probability=0.2",
    "training.aug.speckle_sigma=0.05",
    "training.aug.speckle_probability=0.3",
    "training.aug.rotation_deg=15",
    "training.aug.scale=[0.9,1.1]",
    "training.aug.translation_px=8",
    "training.checkpoint_every_epoch_until=1",
)


@pytest.mark.parametrize(
    "extra", [("training.checkpoint_every_n_epochs=1",), FRAMES_2P5D_AUGMENTED], ids=["parity", "2.5d"]
)
def test_train_frames_then_evaluate_the_frames_route_with_that_checkpoint(tmp_path, extra):
    train = tmp_path / "train"
    cli(
        "train_frames",
        "+experiment=synthetic_frames_smoke",
        f"hydra.run.dir={train}",
        f"paths.cache_dir={tmp_path}/cache",
        *extra,
    )
    checkpoint = train / "last.ckpt"
    assert checkpoint.is_file()
    # Every epoch's metrics are recorded with the checkpoint kept for it (selection by validation kidneys).
    curve = json.loads((train / "training_curve.json").read_text())["epochs"]
    assert [entry["epoch"] for entry in curve] == [0] and curve[0]["checkpoint"] == "epoch000.ckpt"
    assert "val/loss" in curve[0] and (train / "checkpoints" / "epoch000.ckpt").is_file()
    manifest = json.loads((train / "training_data.json").read_text())
    splits = json.loads((train / "splits.json").read_text())["splits"]
    assert set(manifest["subjects"]) == set(splits["train"]) | set(splits["val"])
    assert manifest["test_subjects_loaded"] is False
    metrics = json.loads((train / "training_metrics.json").read_text())
    assert metrics["parameters"] > 0 and metrics["frame_shape_hw"] == [40, 48]
    assert list((train / "checkpoints").glob("epoch*.ckpt"))
    run = tmp_path / "evaluate"
    cli(
        "evaluate",
        "+experiment=synthetic_smoke",
        "seg=frames_dynunet_tiny",
        f"seg.frame_segmenter.checkpoint_path={train}/checkpoints/epoch000.ckpt",
        *[option for option in extra if option.startswith("seg.")],
        "diagnostics.enabled=false",
        f"hydra.run.dir={run}",
        f"paths.cache_dir={tmp_path}/cache",
    )
    subject = json.loads((run / "summary.json").read_text())["subjects"][0]
    metadata = json.loads((run / subject / "metadata.json").read_text())
    assert metadata["segmentation_route"] == "frames"
    assert metadata["segmentation"]["method"]["name"] == "frame_dynunet+compounding_fusion"
    frame_model = metadata["frame_segmentation"]["frame_segmenter"]
    assert frame_model["checkpoint_sha256"] == frame_model["fingerprint"]
    report = json.loads((run / subject / "metrics.json").read_text())
    assert any(m["name"] == "whole_organ_dice" and m["defined"] for m in report["metrics"])
