"""Actual CPU optimizer steps, subject isolation and checkpoint/inference integration."""

import hashlib
import json
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hydra.errors import InstantiationException
from hydra.utils import instantiate
from lightning.pytorch import Trainer
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import OmegaConf

from sonovision.data.datasets.synthetic import SyntheticSweepDataset
from sonovision.data.types import Volume, VolumeGrid
from sonovision.geometry.transforms import rotation_matrix
from sonovision.recon.base import IntegrationStatus
from sonovision.recon.cache import ReconstructionCache
from sonovision.recon.compounding import CompoundingReconstructor
from sonovision.training.diagnostics import ValidationDiagnostics
from sonovision.training.seg_data import SegmentationDataModule
from sonovision.utils.seed import seed_everything

pytest.importorskip("monai")
DynUNetSegmenter = import_module("sonovision.seg.dynunet").DynUNetSegmenter
keep_largest_foreground = import_module("sonovision.seg.postprocess").keep_largest_foreground
SegmentationModule = import_module("sonovision.training.seg_module").SegmentationModule


def _dataset():
    return SyntheticSweepDataset(
        n_subjects=3,
        base_seed=200,
        phantom={"shape_zyx": (16, 16, 16), "organ_radii_mm": (5, 5, 5)},
        frames={"shape_hw": (16, 16), "spacing_rc": (1, 1), "probe_offset_mm": 2},
        sweeps=[{"n_frames": 8, "extent_mm": 14}],
    )


class SpyCompounding(CompoundingReconstructor):
    def __init__(self):
        super().__init__(method="nearest", hole_fill_radius_vox=1)
        self.seen = []

    def fit(self, sweep, grid=None):
        assert grid is None
        assert sweep.masks is None and sweep.labels is None
        assert "config" not in sweep.metadata
        self.seen.append(sweep.subject_id)
        return super().fit(sweep, grid)


def test_real_training_checkpoint_reload_and_arbitrary_grid_inference(tmp_path):
    seed_everything(11)
    reconstructor = SpyCompounding()
    data = SegmentationDataModule(_dataset(), reconstructor, seed=11, patches_per_subject=2)
    data.setup("fit")
    assert set(reconstructor.seen) == set(data.splits["train"] + data.splits["val"])
    assert set(reconstructor.seen).isdisjoint(data.splits["test"])
    module = SegmentationModule(filters=(4, 8, 16), patch_size_zyx=(16, 16, 16))
    before = next(module.parameters()).detach().clone()
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        max_steps=2,
        limit_train_batches=2,
        limit_val_batches=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
        deterministic=True,
    )
    trainer.fit(module, datamodule=data)
    assert trainer.global_step == 2
    assert torch.isfinite(trainer.callback_metrics["train/loss"])
    assert torch.isfinite(trainer.callback_metrics["val/loss"])
    assert torch.isfinite(trainer.callback_metrics["val/dice"])
    assert not torch.equal(next(module.parameters()), before)
    checkpoint = tmp_path / "trained.ckpt"
    trainer.save_checkpoint(checkpoint)
    reloaded = SegmentationModule.load_from_checkpoint(checkpoint, weights_only=True).eval()
    image = torch.rand(1, 1, 9, 17, 13)  # padding plus multiple inference windows
    expected = module.infer_logits(image)
    actual = reloaded.infer_logits(image)
    assert actual.shape == (1, 2, 9, 17, 13)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grid = VolumeGrid((9, 17, 13), (0.7, 1.2, 2.3), (5, -3, 7), rotation_matrix("y", 0.3))
    raw = DynUNetSegmenter(checkpoint, "cpu", keep_largest_component=False).segment(Volume(image[0, 0].numpy(), grid))
    np.testing.assert_array_equal(raw.labels.array, actual.argmax(1)[0].numpy())
    adapter = DynUNetSegmenter(checkpoint, "cpu")  # default: largest foreground component, as MedSAM2 and threshold
    result = adapter.segment(Volume(image[0, 0].numpy(), grid))
    assert result.labels.grid is grid
    np.testing.assert_array_equal(result.labels.array, keep_largest_foreground(actual.argmax(1)[0].numpy()))
    assert result.extras["keep_largest_component"] is True
    assert result.labels.kind == "label"
    assert result.method.status == IntegrationStatus.ADAPTED
    assert result.inference_seconds > 0
    assert result.extras["checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert result.class_names == {1: "whole_organ"}
    assert "foreground_probability" not in result.extras and result.extras["foreground_threshold"] is None
    # A foreground threshold replaces the argmax; save_probability returns the softmax foreground.
    probability = torch.softmax(actual, 1)[0, 1].numpy()
    thresholded = DynUNetSegmenter(
        checkpoint, "cpu", keep_largest_component=False, foreground_threshold=0.3, save_probability=True
    ).segment(Volume(image[0, 0].numpy(), grid))
    np.testing.assert_array_equal(thresholded.labels.array, (probability > 0.3).astype(np.uint8))
    np.testing.assert_allclose(thresholded.extras["foreground_probability"], probability, rtol=0, atol=1e-6)
    at_half = DynUNetSegmenter(checkpoint, "cpu", keep_largest_component=False, foreground_threshold=0.5)
    np.testing.assert_array_equal(at_half.segment(Volume(image[0, 0].numpy(), grid)).labels.array, raw.labels.array)
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        DynUNetSegmenter(checkpoint, "cpu", foreground_threshold=1.0)
    assert data.manifest["image_source"] == "sweep_only_reconstruction"
    assert data.manifest["synthetic"] is True
    assert data.manifest["target_source"] == "simulated_training_labels"
    assert data.manifest["synthetic_supervision"] is True
    # Configuration cannot silently change the checkpoint model.
    with pytest.raises(ValueError, match="differs from checkpoint"):
        DynUNetSegmenter(checkpoint, model={"num_classes": 4})
    assert DynUNetSegmenter(checkpoint, model={"filters": [4, 8, 16]}).class_names == {1: "whole_organ"}
    hydra_cfg = OmegaConf.load("configs/seg/dynunet_tiny.yaml")
    hydra_cfg.checkpoint_path = str(checkpoint)
    hydra_cfg.device = "cpu"
    assert instantiate(hydra_cfg).class_names == {1: "whole_organ"}


def test_second_data_module_prepares_subjects_from_cache(tmp_path):
    cache = ReconstructionCache(tmp_path / "cache", provenance={"experiment_name": "train-test"})
    first_recon = SpyCompounding()
    first = SegmentationDataModule(_dataset(), first_recon, seed=11, cache=cache)
    first.setup("fit")
    assert set(first_recon.seen) == set(first.splits["train"] + first.splits["val"])
    assert first.manifest["reconstruction_cache"]["mode"] == "read_write"
    for subject_id in first.splits["train"] + first.splits["val"]:
        assert first.manifest["subjects"][subject_id]["reconstruction_cache"]["hit"] is False
    second_recon = SpyCompounding()
    second = SegmentationDataModule(_dataset(), second_recon, seed=11, cache=cache)
    second.setup("fit")
    assert second_recon.seen == []
    for subject_id in second.splits["train"] + second.splits["val"]:
        record = second.manifest["subjects"][subject_id]["reconstruction_cache"]
        assert record["hit"] is True
        assert record["created_by"] == {"experiment_name": "train-test"}
        assert second.manifest["subjects"][subject_id]["grid"] == first.manifest["subjects"][subject_id]["grid"]
        assert (
            second.manifest["subjects"][subject_id]["fit_seconds"]
            == first.manifest["subjects"][subject_id]["fit_seconds"]
        )
    for a, b in zip(first._prepared["train"], second._prepared["train"], strict=True):
        assert a["subject_id"] == b["subject_id"]
        assert torch.equal(a["image"], b["image"])
        assert torch.equal(a["target"], b["target"])
    uncached = SegmentationDataModule(_dataset(), SpyCompounding(), seed=11)
    uncached.setup("fit")
    assert uncached.manifest["reconstruction_cache"] is None
    assert uncached.manifest["subjects"][uncached.splits["train"][0]]["reconstruction_cache"] is None


def test_deterministic_crops_flips_and_epoch_seeds():
    data = SegmentationDataModule(_dataset(), SpyCompounding(), seed=19, patches_per_subject=3)
    data.setup("fit")
    a = data._datasets["train"][0]
    b = data._datasets["train"][0]
    torch.testing.assert_close(a["image"], b["image"], rtol=0, atol=0)
    torch.testing.assert_close(a["target"], b["target"], rtol=0, atol=0)
    assert a["image"].shape == a["target"].shape == (1, 16, 16, 16)
    assert set(a["target"].unique().tolist()) <= {-1, 0, 1}
    data.set_epoch(1)
    c = data._datasets["train"][0]
    assert not torch.equal(a["image"], c["image"])
    data.set_epoch(0)
    torch.testing.assert_close(data._datasets["train"][0]["image"], a["image"], rtol=0, atol=0)
    validation = data._datasets["val"][0]
    assert tuple(validation["image"].shape[1:]) == tuple(
        data.manifest["subjects"][validation["subject_id"]]["grid"]["shape_zyx"]
    )
    assert data.manifest["subjects"][validation["subject_id"]]["split"] == "val"


def test_fixed_validation_diagnostics_log_real_epochs_without_loading_test_subjects(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    seed_everything(31)
    reconstructor = SpyCompounding()
    data = SegmentationDataModule(_dataset(), reconstructor, seed=31, patches_per_subject=2)
    module = SegmentationModule()
    diagnostics = ValidationDiagnostics(tmp_path / "diagnostics")
    logger = TensorBoardLogger(str(tmp_path), name="tb")
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=3,
        limit_train_batches=2,
        limit_val_batches=1,
        check_val_every_n_epoch=2,
        callbacks=[diagnostics],
        logger=logger,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        log_every_n_steps=1,
        deterministic=True,
        num_sanity_val_steps=1,
    )
    trainer.fit(module, datamodule=data)
    assert set(reconstructor.seen).isdisjoint(data.splits["test"])
    root = tmp_path / "diagnostics"
    selection = json.loads((root / "selection.json").read_text())
    assert selection["subject_ids"] == data.splits["val"]
    images = list(root.glob("epoch_*/*.png"))
    assert [p.parent.name for p in images] == ["epoch_0001"]  # no sanity, skipped epochs or test images
    record = json.loads(images[0].with_suffix(".json").read_text())
    assert record["role"] == "validation_only" and record["subject_id"] == data.splits["val"][0]
    assert record["grid"] == data.manifest["subjects"][record["subject_id"]]["grid"]
    history = json.loads((root / "history.json").read_text())["epochs"]
    assert [r["epoch"] for r in history] == [0, 1, 2]
    assert history[0]["val/dice"] is None and history[2]["val/dice"] is None  # no stale validation
    logger.experiment.flush()
    events = EventAccumulator(logger.log_dir, size_guidance={"images": 0})
    events.Reload()
    assert len(events.Images("validation/case_00")) == 1
    logged_losses = events.Scalars("train/loss_epoch")
    np.testing.assert_allclose([r["train/loss_epoch"] for r in history], [event.value for event in logged_losses])
    assert (root / "curves.png").stat().st_size > 1000 and (root / "index.html").exists()


def test_real_evaluation_references_cannot_be_repurposed_for_training():
    dataset = _dataset()
    dataset.is_synthetic = False
    reconstructor = SpyCompounding()
    with pytest.raises(ValueError, match="evaluation-only"):
        SegmentationDataModule(dataset, reconstructor)
    assert reconstructor.seen == []
    # Adapters for datasets released for supervised segmentation research opt in explicitly.
    dataset.reference_labels_trainable = True
    SegmentationDataModule(dataset, reconstructor)
    assert reconstructor.seen == []


def test_diagnostics_do_not_repeat_prior_dice_when_current_validation_is_both_empty(tmp_path):
    callback = ValidationDiagnostics(tmp_path)
    module = SegmentationModule()
    trainer = SimpleNamespace(
        sanity_checking=False,
        is_global_zero=True,
        current_epoch=1,
        global_step=4,
        callback_metrics={"val/dice": torch.tensor(0.9), "val/loss": torch.tensor(0.0)},
    )
    callback.on_validation_epoch_start(trainer, module)
    callback.on_validation_batch_end(trainer, module, {"dice_defined": False}, {"subject_id": ["empty"]}, 0)
    callback.on_validation_epoch_end(trainer, module)
    callback.on_train_epoch_end(trainer, module)
    history = json.loads((tmp_path / "history.json").read_text())["epochs"]
    assert history[0]["val/dice"] is None and history[0]["val/loss"] == 0


def test_disjoint_splits_and_reference_target_requirements():
    dataset = _dataset()
    train, val, test = dataset.subject_ids
    with pytest.raises(ValueError, match="disjoint"):
        SegmentationDataModule(dataset, SpyCompounding(), splits={"train": [train], "val": [train], "test": [test]})
    with pytest.raises(ValueError, match="every known"):
        SegmentationDataModule(dataset, SpyCompounding(), splits={"train": [train], "val": [val], "test": []})
    data = SegmentationDataModule(dataset, SpyCompounding())
    original_load = dataset.load

    def missing_target(subject):
        case = original_load(subject)
        case.reference_label_volume = None
        return case

    dataset.load = missing_target
    with pytest.raises(ValueError, match="lacks supervised reference labels"):
        data.setup("fit")


def test_patient_groups_are_kept_together_and_explicit_splits_are_validated():
    dataset = SyntheticSweepDataset(n_subjects=8)
    ids = dataset.subject_ids
    dataset.groups = {subject: f"patient_{index // 2}" for index, subject in enumerate(ids)}
    data = SegmentationDataModule(dataset, SpyCompounding(), split_fractions=(0.5, 0.25, 0.25))
    groups = [{dataset.groups[s] for s in data.splits[name]} for name in ("train", "val", "test")]
    assert all(groups) and not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    leaking = {"train": ids[::2], "val": ids[1:4:2], "test": ids[5::2]}
    with pytest.raises(ValueError, match=r"Patient group.*crosses"):
        SegmentationDataModule(dataset, SpyCompounding(), splits=leaking)
    del dataset.groups[ids[0]]
    with pytest.raises(ValueError, match="cover every"):
        SegmentationDataModule(dataset, SpyCompounding(), splits=data.splits)


@pytest.mark.parametrize("loss", ["dice_ce", "dice", "ce"])
def test_masked_loss_ignores_reference_padding(loss):
    module = SegmentationModule(loss=loss)
    logits = torch.tensor([[[[[2.0, -2.0]]], [[[0.0, 2.0]]]]], requires_grad=True)
    target = torch.tensor([[[[[0, -1]]]]], dtype=torch.long)
    a = module.compute_loss(logits, target)
    changed = logits.detach().clone()
    changed[..., 1] = 10000  # outside reference support: does not change either loss term
    b = module.compute_loss(changed, target)
    torch.testing.assert_close(a, b)
    a.backward()
    assert logits.grad[..., 1].abs().sum() == 0
    assert torch.isfinite(a)
    target.fill_(-1)
    zero = module.compute_loss(logits, target)
    assert zero.item() == 0
    zero.backward()


@pytest.mark.parametrize("optimizer", ["adamw", "adam", "sgd"])
def test_configurable_optimizer_and_multiclass_network(optimizer):
    module = SegmentationModule(num_classes=4, optimizer=optimizer, class_names={1: "organ", 2: "vessel", 3: "cyst"})
    output = module(torch.rand(1, 1, 8, 8, 8))
    assert output.shape == (1, 4, 8, 8, 8)
    assert isinstance(module.configure_optimizers(), torch.optim.Optimizer)


def test_hydra_training_settings_and_missing_checkpoint_are_explicit():
    cfg = OmegaConf.load("configs/seg/dynunet_tiny.yaml")
    module = SegmentationModule(**OmegaConf.to_container(cfg.model))
    assert module.info.status == IntegrationStatus.ADAPTED
    with pytest.raises(ValueError, match="checkpoint_path"):
        DynUNetSegmenter()
    cfg.device = "cpu"
    with pytest.raises(InstantiationException, match="checkpoint_path"):
        instantiate(cfg)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_gpu_sliding_window_smoke():
    module = SegmentationModule().cuda().eval()
    result = module.infer_logits(torch.rand(1, 1, 9, 11, 13))
    assert result.shape == (1, 2, 9, 11, 13)
    assert torch.isfinite(result).all()
