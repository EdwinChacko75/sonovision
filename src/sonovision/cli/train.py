"""Train the adapted MONAI DynUNet baseline on reconstructed subjects."""

from pathlib import Path

import hydra
import numpy as np
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from sonovision.cli.common import build_reconstruction_cache, prepare_run, sync_run_outputs
from sonovision.data.datasets.manifest import save_split
from sonovision.data.io import write_json
from sonovision.pipeline import DISCLAIMER
from sonovision.utils.hydra import config_directory


@hydra.main(version_base="1.3", config_path=config_directory(), config_name="config")
def main(cfg: DictConfig) -> None:
    from sonovision.training.seg_data import SegmentationDataModule
    from sonovision.training.seg_module import SegmentationModule

    if "model" not in cfg.seg:
        raise ValueError("Training needs a model configuration: use seg=dynunet_tiny trainer=smoke")
    if cfg.subjects is not None:
        raise ValueError("Training uses all subjects through independent splits; configure the dataset via data.*")
    output = prepare_run(cfg)
    raw_model = OmegaConf.to_container(cfg.seg.model, resolve=True)
    if not isinstance(raw_model, dict):
        raise TypeError("seg.model must be a model hyperparameter mapping")
    model = {str(key): value for key, value in raw_model.items()}
    dataset = instantiate(cfg.data)
    splits = save_split(
        output / "splits.json", dataset.subject_ids, tuple(cfg.split_fractions), int(cfg.split_seed), dataset.groups
    )
    data = SegmentationDataModule(
        dataset,
        instantiate(cfg.recon),
        splits=splits,
        split_seed=int(cfg.split_seed),
        patch_size_zyx=model["patch_size_zyx"],
        num_classes=model["num_classes"],
        whole_organ=model["num_classes"] == 2,
        batch_size=int(cfg.training.batch_size),
        patches_per_subject=int(cfg.training.patches_per_subject),
        num_workers=int(cfg.training.num_workers),
        seed=int(cfg.seed),
        cache=build_reconstruction_cache(cfg, output),
    )
    # Validate model hyperparameters before the (slow) data preparation so bad configs fail fast.
    module = SegmentationModule(**model)
    data.setup("fit")
    write_json(output / "training_data.json", data.manifest)
    callbacks = []
    if cfg.diagnostics.enabled:
        from sonovision.training.diagnostics import ValidationDiagnostics

        callbacks.append(
            ValidationDiagnostics(
                output / "diagnostics",
                max_cases=int(cfg.diagnostics.max_cases),
                every_n_epochs=int(cfg.diagnostics.every_n_epochs),
            )
        )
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
        {"metrics": metrics, "method": module.info.to_dict(), "checkpoint": str(checkpoint), "disclaimer": DISCLAIMER},
    )
    sync_run_outputs(cfg, output)
    print(f"{DISCLAIMER}\nCheckpoint: {checkpoint}\nOutputs: {Path(output)}")


if __name__ == "__main__":
    main()
