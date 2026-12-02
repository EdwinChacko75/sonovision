"""``sonovision-nnunet-export-frames``: write the train/val subjects' 2D frames as an nnU-Net raw dataset.

Composes the usual config (``data=``, ``nnunet=frames2d``, ``training.frames_cache_dir``) and writes one
case per frame plus subject-grouped splits. Then plan, preprocess and train with ``sonovision-nnunet``
(``--configurations 2d`` and the lateral-mirror trainer). See docs/nnunet.md.
"""

from __future__ import annotations

import os
import shutil

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from sonovision.cli.common import prepare_run, sync_run_outputs
from sonovision.cli.nnunet import (
    checked_export_settings,
    export_data_terms,
    export_label_name,
    finish_export,
    protocol_folds,
)
from sonovision.pipeline import DISCLAIMER
from sonovision.training.nnunet_export import NnUNetPaths
from sonovision.utils.hydra import config_directory


@hydra.main(version_base="1.3", config_path=config_directory(), config_name="config")
def main(cfg: DictConfig) -> None:
    from sonovision.training.nnunet_frames import export_frame_cases

    if cfg.subjects is not None:
        raise ValueError("the export takes its subjects from nnunet.protocol; configure the dataset via data.*")
    settings = cfg.nnunet
    if str(settings.protocol) != "fixed":
        raise ValueError("the frames export uses nnunet.protocol=fixed: train and val subjects of nnunet.splits_file")
    export_label_name(settings)  # a bad label name or data-terms value fails here, before any case is written
    export_data_terms(settings)
    output = prepare_run(cfg)
    paths = NnUNetPaths.under(settings.root, settings.results)
    dataset_dir = paths.raw_dataset(int(settings.dataset_id), str(settings.dataset_name))
    replacing = dataset_dir.exists() and any(dataset_dir.iterdir())
    if replacing and not bool(settings.overwrite):
        raise FileExistsError(f"{dataset_dir} is not empty; set nnunet.overwrite=true to replace it")
    # Validate every input before touching an existing export; write beside it and swap at the end.
    dataset = instantiate(cfg.data)
    checked_export_settings(settings, dataset.describe())
    # The split file's test subjects are never read: protocol_folds returns train and val subjects only.
    subjects, folds = protocol_folds(dataset, "fixed", settings.splits_file)
    staging = dataset_dir.with_name(f".{dataset_dir.name}.staging-{os.getpid()}")
    try:
        manifest = export_frame_cases(
            dataset,
            subjects,
            staging,
            cache_dir=cfg.training.get("frames_cache_dir"),
            cache_config=OmegaConf.to_container(cfg.data, resolve=True),  # type: ignore[arg-type]
            workers=int(settings.workers),
        )
        finish_export(
            cfg,
            output,
            staging,
            dataset_dir,
            manifest,
            folds,
            ["frames"],
            dataset.describe(),
            has_ignore=bool(manifest["has_ignore"]),
        )
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    if replacing:
        print(f"Replaced {dataset_dir}; rerun `sonovision-nnunet prepare` before training (train checks this).")
    sync_run_outputs(cfg, output)
    print(
        f"{DISCLAIMER}\nnnU-Net dataset: {dataset_dir} ({len(manifest['cases'])} frame cases, {len(folds)} fold(s))\n"
        f"Next: sonovision-nnunet prepare --root {paths.raw.parent} --dataset {settings.dataset_id} "
        "--configurations 2d"
    )


if __name__ == "__main__":
    main()
