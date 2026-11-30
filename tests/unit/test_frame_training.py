"""2D frame model for the frames route: shared loss, data boundaries (train/val only), training, inference."""

import pytest
import torch
from torch.nn import functional as F

from sonovision.training.seg_module import masked_dice_ce


def _reference_loss(logits, target, num_classes, loss="dice_ce", dice_weight=1.0, ce_weight=1.0):
    """The 3D module's loss as it was before the extraction (per-sample Dice)."""
    valid = target >= 0
    if not valid.any():
        return logits.sum() * 0.0
    result = logits.sum() * 0.0
    if loss in {"ce", "dice_ce"}:
        result = result + F.cross_entropy(logits, target[:, 0], ignore_index=-1) * (
            ce_weight if loss == "dice_ce" else 1.0
        )
    if loss in {"dice", "dice_ce"}:
        probabilities = torch.softmax(logits, dim=1) * valid
        one_hot = F.one_hot(target[:, 0].clamp(min=0), num_classes).movedim(-1, 1) * valid
        dims = tuple(range(2, logits.ndim))
        dice = (2 * (probabilities * one_hot).sum(dims) + 1e-5) / (probabilities.sum(dims) + one_hot.sum(dims) + 1e-5)
        result = result + (1 - dice[:, 1:].mean()) * (dice_weight if loss == "dice_ce" else 1.0)
    return result


@pytest.mark.parametrize("shape", [(3, 2, 5, 6, 7), (4, 2, 9, 8)])
@pytest.mark.parametrize("loss", ["dice_ce", "dice", "ce"])
def test_shared_loss_matches_the_3d_module_loss_in_2d_and_3d(shape, loss):
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(shape, generator=generator)
    target = torch.randint(-1, 2, (shape[0], 1, *shape[2:]), generator=generator)
    expected = _reference_loss(logits, target, 2, loss, 0.7, 1.3)
    actual = masked_dice_ce(logits, target, num_classes=2, loss=loss, dice_weight=0.7, ce_weight=1.3)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_batch_dice_pools_over_the_batch():
    logits = torch.full((2, 2, 4, 4), -4.0)
    logits[:, 1] = 4.0  # predicts foreground everywhere
    target = torch.zeros((2, 1, 4, 4), dtype=torch.long)
    target[0, 0, :2] = 1  # sample 0 half foreground, sample 1 empty
    per_sample = masked_dice_ce(logits, target, num_classes=2, loss="dice")
    pooled = masked_dice_ce(logits, target, num_classes=2, loss="dice", batch_dice=True)
    probability = torch.sigmoid(torch.tensor(8.0))  # softmax foreground of a logit gap of 8
    expected_pooled = 1 - (2 * 8 * probability + 1e-5) / (32 * probability + 8 + 1e-5)
    torch.testing.assert_close(pooled, expected_pooled)
    assert per_sample > pooled  # the empty sample's own Dice is ~0 per sample
    assert masked_dice_ce(logits, torch.full_like(target, -1), num_classes=2) == 0


# --------------------------------------------------------------------------- 2D module, data, inference
pytest.importorskip("monai")

import json  # noqa: E402
from dataclasses import replace  # noqa: E402

import numpy as np  # noqa: E402
from lightning.pytorch import Trainer  # noqa: E402

from sonovision.data.datasets.manifest import save_split  # noqa: E402
from sonovision.data.datasets.synthetic import SyntheticSweepDataset  # noqa: E402
from sonovision.seg.frame_dynunet import FrameDynUNetSegmenter  # noqa: E402
from sonovision.training.frame_seg_data import FrameSegmentationDataModule, frames_cache_path  # noqa: E402
from sonovision.training.frame_seg_module import FrameSegmentationModule, normalise_frames  # noqa: E402
from sonovision.utils.seed import seed_everything  # noqa: E402

TINY = {"filters": [4, 8, 8], "strides": [1, 2, 2]}


class Recording(SyntheticSweepDataset):
    """Synthetic subjects that record which ones were loaded."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.loaded = []

    def load(self, subject_id):
        self.loaded.append(subject_id)
        return super().load(subject_id)


def _dataset():
    return Recording(
        n_subjects=4,
        base_seed=300,
        phantom={"shape_zyx": (16, 16, 16), "organ_radii_mm": (5, 5, 5)},
        frames={"shape_hw": (18, 14), "spacing_rc": (1, 1), "probe_offset_mm": 2},
        sweeps=[{"n_frames": 6, "extent_mm": 14}],
    )


def _splits(dataset, tmp_path):
    return save_split(tmp_path / "splits.json", dataset.subject_ids, (0.5, 0.25, 0.25), 0, dataset.groups)


def test_test_subjects_never_loaded(tmp_path):
    dataset = _dataset()
    splits = _splits(dataset, tmp_path)
    data = FrameSegmentationDataModule(dataset, splits, splits_file=tmp_path / "splits.json", batch_size=4)
    data.setup("fit")
    assert set(dataset.loaded) == set(splits["train"]) | set(splits["val"])
    assert not set(dataset.loaded) & set(splits["test"])
    with pytest.raises(ValueError, match="never loads test"):
        data.setup("test")
    assert data.manifest["test_subjects_loaded"] is False
    assert data.manifest["splits_file_sha256"] is not None
    assert data.frame_shape_hw == (18, 14) and data.frame_spacing_rc == (1.0, 1.0)
    batch = next(iter(data.train_dataloader()))
    assert batch["image"].shape == (4, 1, 18, 14) and batch["target"].dtype == torch.uint8  # cast per batch
    assert set(batch["target"].unique().tolist()) <= {0, 1}


def test_splits_file_mismatch_raises(tmp_path):
    dataset = _dataset()
    splits = _splits(dataset, tmp_path)
    moved = {**splits, "train": splits["train"][1:], "val": splits["val"] + splits["train"][:1]}
    with pytest.raises(ValueError, match="differs from"):
        FrameSegmentationDataModule(dataset, moved, splits_file=tmp_path / "splits.json")
    with pytest.raises(ValueError, match="every known dataset subject"):
        FrameSegmentationDataModule(dataset, {"train": [], "val": [], "test": []})


def test_patient_groups_never_cross_splits(tmp_path):
    dataset = _dataset()
    splits = _splits(dataset, tmp_path)
    ids = dataset.subject_ids
    dataset.groups = {subject: "one-patient" for subject in ids}  # every subject is the same patient
    with pytest.raises(ValueError, match="crosses"):
        FrameSegmentationDataModule(dataset, splits)


def test_non_trainable_real_masks_are_refused(tmp_path):
    dataset = _dataset()
    splits = _splits(dataset, tmp_path)
    dataset.is_synthetic = False  # instance attribute shadows the class property for this test
    with pytest.raises(ValueError, match="reference_labels_trainable"):
        FrameSegmentationDataModule(dataset, splits)


def test_lateral_flip_only_and_seeded(tmp_path):
    dataset = _dataset()
    data = FrameSegmentationDataModule(dataset, _splits(dataset, tmp_path), batch_size=2, seed=3)
    data.setup("fit")
    frames = data._datasets["train"]
    flips = 0
    for index in range(len(frames)):
        item = frames[index]
        original = frames.images[index]
        if not torch.equal(item["image"], original):
            flips += 1
            torch.testing.assert_close(item["image"], torch.flip(original, (-1,)))  # columns only
        assert torch.equal(frames[index]["image"], item["image"])  # deterministic per (seed, epoch, index)
    assert 0 < flips < len(frames)
    assert data._datasets["val"].augment is None


def test_zscore_keeps_zero_fill():
    images = torch.zeros(2, 1, 4, 4)
    images[0, 0, :2] = torch.tensor([0.2, 0.4, 0.6, 0.8])
    out = normalise_frames(images, "zscore")
    assert torch.all(out[0, 0, 2:] == 0) and torch.all(out[1] == 0)
    scanned = out[0, 0, :2]
    assert abs(float(scanned.mean())) < 1e-6
    assert torch.equal(normalise_frames(images, "none"), images)


def test_module_validates_settings():
    lattice = {"frame_shape_hw": (16, 16), "frame_spacing_rc": (1.0, 1.0)}
    with pytest.raises(ValueError, match="num_classes"):
        FrameSegmentationModule(**lattice, num_classes=3, **TINY)
    with pytest.raises(ValueError, match="strides"):
        FrameSegmentationModule(**lattice, filters=[4, 8], strides=[2, 2])
    with pytest.raises(ValueError, match="normalisation"):
        FrameSegmentationModule(**lattice, normalisation="minmax", **TINY)
    with pytest.raises(ValueError, match="loss weight"):
        FrameSegmentationModule(**lattice, dice_weight=0.0, ce_weight=0.0, **TINY)
    with pytest.raises(ValueError, match="frame_spacing_rc"):
        FrameSegmentationModule(frame_shape_hw=(16, 16), frame_spacing_rc=(0, 1), **TINY)


def test_cpu_training_checkpoint_and_frame_inference(tmp_path):
    seed_everything(5)
    dataset = _dataset()
    data = FrameSegmentationDataModule(dataset, _splits(dataset, tmp_path), batch_size=4, seed=5)
    data.setup("fit")
    module = FrameSegmentationModule(data.frame_shape_hw, data.frame_spacing_rc, batch_dice=True, **TINY)
    before = next(module.parameters()).detach().clone()
    trainer = Trainer(
        accelerator="cpu",
        max_epochs=1,
        limit_train_batches=2,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
        deterministic=True,
    )
    trainer.fit(module, datamodule=data)
    assert trainer.global_step == 2
    assert not torch.equal(next(module.parameters()), before)
    for name in ("train/loss", "val/loss", "val/dice2d_pooled", "val/empty_frame_fp_rate"):
        if name == "val/dice2d_pooled" and name not in trainer.callback_metrics:
            continue  # untrained nets can predict no foreground on frames without any
        assert torch.isfinite(trainer.callback_metrics[name]), name
    checkpoint = tmp_path / "frames.ckpt"
    trainer.save_checkpoint(checkpoint)
    # 18 x 14 frames are not multiples of the stride product 4: padded and cropped back.
    segmenter = FrameDynUNetSegmenter(checkpoint, "cpu", model=TINY, batch_size=3)
    case = dataset.load(data.splits["test"][0])  # inference may see any subject's images
    sweep = replace(case.sweep, masks=None, labels=None, metadata={})
    probabilities = segmenter.predict_frames(sweep)
    assert probabilities.shape == sweep.images.shape
    assert probabilities.min() >= 0 and probabilities.max() <= 1
    expected = torch.softmax(module.infer_logits(torch.from_numpy(sweep.images[:, None].astype(np.float32))), 1)
    np.testing.assert_allclose(probabilities, expected[:, 1].numpy(), rtol=0, atol=1e-6)
    np.testing.assert_array_equal(probabilities, segmenter.predict_frames(sweep))
    assert segmenter.fingerprint == segmenter.describe()["checkpoint_sha256"]
    assert segmenter.describe()["frame_shape_hw"] == [18, 14]
    with pytest.raises(ValueError, match="does not resample"):
        segmenter.predict_frames(replace(sweep, spacing_rc=(1.2, 1.0)))
    with pytest.raises(ValueError, match="does not resample"):
        segmenter.predict_frames(replace(sweep, images=sweep.images[:, :16]))
    with pytest.raises(ValueError, match="differs from checkpoint"):
        FrameDynUNetSegmenter(checkpoint, model={"filters": [8, 8, 8]})
    with pytest.raises(ValueError, match="C3"):
        segmenter.predict_frames(case.sweep)
    json.dumps(segmenter.describe())  # recorded in run metadata


DATA_CONFIG = {"_target_": "Recording", "frames": {"shape_hw": [18, 14], "probe_offset_mm": 2}}


def test_frames_cache_skips_reslicing_and_reproduces_the_tensors(tmp_path):
    dataset = _dataset()
    splits = _splits(dataset, tmp_path)
    cache = tmp_path / "frames"
    with pytest.raises(ValueError, match="cache_config"):
        FrameSegmentationDataModule(dataset, splits, cache_dir=cache)
    first = FrameSegmentationDataModule(dataset, splits, cache_dir=cache, cache_config=DATA_CONFIG)
    first.setup("fit")
    loaded = list(dataset.loaded)
    assert loaded and len(list(cache.glob("*.npz"))) == len(loaded)
    assert not list(cache.glob("*.tmp"))
    second = FrameSegmentationDataModule(
        dataset, splits, cache_dir=cache, cache_config={**DATA_CONFIG, "subjects": ["x"]}
    )
    second.setup("fit")
    assert dataset.loaded == loaded  # nothing resliced; the subject filter is not part of the key
    for split in ("train", "val"):
        assert torch.equal(first._datasets[split].images, second._datasets[split].images)
        assert torch.equal(first._datasets[split].targets, second._datasets[split].targets)
    assert all(entry["frames_cache_hit"] for entry in second.manifest["subjects"].values())
    assert second.frame_shape_hw == first.frame_shape_hw and second.frame_spacing_rc == first.frame_spacing_rc
    # Another frame configuration is another entry, never a stale hit.
    moved = {**DATA_CONFIG, "frames": {"shape_hw": [18, 14], "probe_offset_mm": 3}}
    third = FrameSegmentationDataModule(dataset, splits, cache_dir=cache, cache_config=moved)
    subject = splits["train"][0]
    assert third.cache_config == moved
    assert frames_cache_path(cache, dataset, moved, subject) != frames_cache_path(cache, dataset, DATA_CONFIG, subject)


def _fit(data, tmp_path, callbacks, **trainer_options):
    module = FrameSegmentationModule(data.frame_shape_hw, data.frame_spacing_rc, **TINY)
    trainer = Trainer(
        accelerator="cpu",
        limit_train_batches=1,
        logger=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        num_sanity_val_steps=1,
        callbacks=callbacks,
        default_root_dir=tmp_path,
        **trainer_options,
    )
    trainer.fit(module, datamodule=data)
    return trainer


def test_curve_credits_each_epoch_with_its_own_metrics_and_checkpoints_follow_the_cadence(tmp_path):
    from sonovision.training.frame_checkpoints import EpochCheckpoints, TrainingCurve, keeps_epoch

    assert [e for e in range(12) if keeps_epoch(e, 5, 3)] == [0, 1, 2, 4, 9]
    assert [e for e in range(6) if keeps_epoch(e, None, 2)] == [0, 1] and not keeps_epoch(0, None, None)
    dataset = _dataset()
    data = FrameSegmentationDataModule(dataset, _splits(dataset, tmp_path), batch_size=4, seed=5)
    data.setup("fit")
    curve_path = tmp_path / "run" / "training_curve.json"
    callbacks = [
        TrainingCurve(curve_path, every_n_epochs=2),
        EpochCheckpoints(tmp_path / "run" / "checkpoints", every_n_epochs=2),
    ]
    _fit(data, tmp_path, callbacks, max_epochs=3, check_val_every_n_epoch=2)
    epochs = json.loads(curve_path.read_text())["epochs"]
    assert [e["epoch"] for e in epochs] == [0, 1, 2]
    assert [e["checkpoint"] for e in epochs] == [None, "epoch001.ckpt", None]
    assert sorted(p.name for p in (tmp_path / "run" / "checkpoints").iterdir()) == ["epoch001.ckpt"]
    # Validation ran in epoch 1 only: its metrics are not credited to the epochs around it.
    assert ["val/loss" in e for e in epochs] == [False, True, False]
    assert all("train/loss_epoch" in e for e in epochs)
    # The curve alone works with checkpointing switched off; the cadence needs a setting.
    quiet = tmp_path / "quiet" / "training_curve.json"
    _fit(data, tmp_path, [TrainingCurve(quiet)], max_epochs=1, enable_checkpointing=False)
    assert [e["checkpoint"] for e in json.loads(quiet.read_text())["epochs"]] == [None]
    with pytest.raises(ValueError, match="needs every_n_epochs"):
        EpochCheckpoints(tmp_path)
    with pytest.raises(ValueError, match="positive integer"):
        TrainingCurve(quiet, every_n_epochs=0)


def test_training_subjects_are_found_through_links_and_bare_names(tmp_path, monkeypatch):
    dataset = _dataset()
    data = FrameSegmentationDataModule(dataset, _splits(dataset, tmp_path), batch_size=4, seed=5)
    data.setup("fit")
    run = tmp_path / "run"
    trainer = _fit(data, tmp_path, [], max_epochs=1, enable_checkpointing=False)
    (run / "checkpoints").mkdir(parents=True)
    trainer.save_checkpoint(run / "checkpoints" / "epoch000.ckpt")
    (run / "training_data.json").write_text(json.dumps(data.manifest))
    expected = frozenset(data.splits["train"])
    assert FrameDynUNetSegmenter(run / "checkpoints" / "epoch000.ckpt", model=TINY).training_subjects == expected
    link = tmp_path / "chosen.ckpt"
    link.symlink_to(run / "checkpoints" / "epoch000.ckpt")
    assert FrameDynUNetSegmenter(link, model=TINY).training_subjects == expected
    monkeypatch.chdir(run / "checkpoints")
    assert FrameDynUNetSegmenter("epoch000.ckpt", model=TINY).training_subjects == expected
    # Empty options and none are the same configuration.
    assert FrameDynUNetSegmenter("epoch000.ckpt", model={**TINY, "backbone_options": {}}).per_frame
