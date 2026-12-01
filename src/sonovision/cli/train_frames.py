"""Train a 2D frame model of the frames route on the train/val subjects' frames.

The network comes from ``seg.frame_segmenter.model`` (``backbone``: 2D DynUNet, pretrained-encoder U-Net
or SAM 2 U-Net); augmentation, checkpoint cadence and the frame cache from ``training.*``. Pretrained
encoder weights are read from ``paths.weights_dir`` and never downloaded. The official nnU-Net 2D model
is trained with ``sonovision-nnunet`` instead (docs/nnunet.md).
"""

from pathlib import Path

import hydra
import numpy as np
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from sonovision.cli.common import prepare_run, sync_run_outputs
from sonovision.data.datasets.manifest import save_split
from sonovision.data.io import write_json
from sonovision.pipeline import DISCLAIMER
from sonovision.utils.hydra import config_directory


@hydra.main(version_base="1.3", config_path=config_directory(), config_name="config")
def main(cfg: DictConfig) -> None:
    from sonovision.training.frame_checkpoints import EpochCheckpoints, TrainingCurve
    from sonovision.training.frame_seg_data import FrameSegmentationDataModule
    from sonovision.training.frame_seg_module import FrameSegmentationModule

    frame_cfg = cfg.seg.get("frame_segmenter")
    if frame_cfg is None or "model" not in frame_cfg:
        raise ValueError("Frame training needs a frame model configuration, e.g. seg=frames_dynunet")
    if cfg.subjects is not None:
        raise ValueError("Frame training uses all train/val subjects through the split; configure data.* instead")
    output = prepare_run(cfg)
    raw_model = OmegaConf.to_container(frame_cfg.model, resolve=True)
    if not isinstance(raw_model, dict):
        raise TypeError("seg.frame_segmenter.model must be a model hyperparameter mapping")
    model = {str(key): value for key, value in raw_model.items()}
    # Validate the hyperparameters and the pretrained weight file (present, the pinned file, fitting the
    # encoder) before the slow frame loading, so a bad config or a missing file fails at once.
    weights_dir = cfg.paths.get("weights_dir")
    FrameSegmentationModule(frame_shape_hw=(16, 16), frame_spacing_rc=(1.0, 1.0), **model).load_pretrained(weights_dir)
    dataset = instantiate(cfg.data)
    splits = save_split(
        output / "splits.json", dataset.subject_ids, tuple(cfg.split_fractions), int(cfg.split_seed), dataset.groups
    )
    training = cfg.training
    augment = training.get("aug")
    data = FrameSegmentationDataModule(
        dataset,
        splits,
        splits_file=training.get("splits_file"),
        batch_size=int(training.batch_size),
        seed=int(cfg.seed),
        num_workers=int(training.num_workers),
        # training.aug: null turns augmentation off; its default is the parity recipe (lateral flip).
        augment=None if augment is None else OmegaConf.to_container(augment, resolve=True),  # type: ignore[arg-type]
        in_channels=int(model.get("in_channels", 1)),
        neighbour_drop=float(training.get("neighbour_drop", 0.1)),
        cache_dir=training.get("frames_cache_dir"),
        cache_config=OmegaConf.to_container(cfg.data, resolve=True),  # type: ignore[arg-type]
    )
    data.setup("fit")
    assert data.frame_shape_hw is not None and data.frame_spacing_rc is not None
    module = FrameSegmentationModule(
        frame_shape_hw=data.frame_shape_hw, frame_spacing_rc=data.frame_spacing_rc, **model
    )
    # Local file only (never downloaded); the record with its SHA-256 goes into every checkpoint.
    pretrained = module.load_pretrained(weights_dir)
    write_json(output / "training_data.json", data.manifest)
    module.training_subjects = sorted(
        str(subject) for subject, entry in data.manifest["subjects"].items() if entry.get("split") == "train"
    )
    # Per-epoch metrics always; checkpoints/epochNNN.ckpt when a cadence is configured.
    cadence = {
        "every_n_epochs": training.get("checkpoint_every_n_epochs"),
        "every_epoch_until": training.get("checkpoint_every_epoch_until"),
    }
    callbacks: list = [TrainingCurve(output / "training_curve.json", **cadence)]
    if any(value is not None for value in cadence.values()):
        callbacks.append(EpochCheckpoints(output / "checkpoints", **cadence))
    trainer = instantiate(
        cfg.trainer, logger=instantiate(cfg.logging), default_root_dir=str(output), callbacks=callbacks
    )
    trainer.fit(module, datamodule=data)
    checkpoint = output / "last.ckpt"
    trainer.save_checkpoint(checkpoint)
    metrics = {name: float(value.detach().cpu()) for name, value in trainer.callback_metrics.items()}
    if not all(np.isfinite(value) for value in metrics.values()):
        raise RuntimeError("Training produced a nonfinite reported metric")
    write_json(
        output / "training_metrics.json",
        {
            "metrics": metrics,
            "method": module.info.to_dict(),
            "checkpoint": str(checkpoint),
            "parameters": int(sum(p.numel() for p in module.parameters())),
            "pretrained_weights": pretrained,
            "frame_shape_hw": list(data.frame_shape_hw),
            "frame_spacing_rc": list(data.frame_spacing_rc),
            "disclaimer": DISCLAIMER,
        },
    )
    sync_run_outputs(cfg, output)
    print(f"{DISCLAIMER}\nCheckpoint: {checkpoint}\nOutputs: {Path(output)}")


if __name__ == "__main__":
    main()
