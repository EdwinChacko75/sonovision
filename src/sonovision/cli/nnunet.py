"""nnU-Net v2 commands: export a dataset (Hydra), then plan, preprocess and train (``sonovision-nnunet``).

``sonovision-nnunet-export`` composes the usual config (``data=``, ``recon=``, ``nnunet.*``) and writes
an nnU-Net raw dataset plus subject-grouped splits. ``sonovision-nnunet prepare`` runs nnU-Net's planner
and preprocessing and installs those splits; ``sonovision-nnunet train`` instantiates the trainer
class directly (SonoVision's variants or nnU-Net's own) and refuses to train without the splits.
See docs/nnunet.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from sonovision.cli.common import build_reconstruction_cache, prepare_run, run_provenance, sync_run_outputs
from sonovision.data.datasets.manifest import load_split
from sonovision.data.io import write_json
from sonovision.pipeline import DISCLAIMER
from sonovision.training.nnunet_export import (
    NnUNetPaths,
    dataset_dir_name,
    grouped_splits,
    read_splits,
    write_dataset_json,
    write_splits,
)
from sonovision.utils.hydra import config_directory

PROTOCOLS = ("fixed", "trusted_cv")


def protocol_folds(
    dataset: Any, protocol: str, splits_file: str | None
) -> tuple[list[str], list[tuple[list[str], list[str]]]]:
    """Subjects to export and ``(train, val)`` folds for ``protocol``.

    ``fixed`` exports only the train and val subjects of ``splits_file`` (one fold); its test subjects are
    never read. ``trusted_cv`` exports every subject with the dataset's published folds, each fold's test
    kidneys as nnU-Net's validation set.
    """
    if protocol == "fixed":
        if not splits_file:
            raise ValueError("protocol=fixed needs nnunet.splits_file (a sonovision.split file)")
        split = load_split(splits_file, list(dataset.subject_ids))
        subjects = sorted([*split["train"], *split["val"]])
        return subjects, [(list(split["train"]), list(split["val"]))]
    if protocol == "trusted_cv":
        if not hasattr(dataset, "cv_folds"):
            raise ValueError("protocol=trusted_cv needs a dataset with published folds (data=trusted)")
        folds = dataset.cv_folds()
        subjects = sorted(dataset.subject_ids)
        if sorted(s for fold in folds for s in fold) != subjects:
            raise ValueError(
                "the published folds do not cover exactly this dataset's subjects (use data.subjects=null)"
            )
        return subjects, [(sorted(set(subjects) - set(fold)), sorted(fold)) for fold in folds]
    raise ValueError(f"nnunet.protocol must be one of {PROTOCOLS}")


@hydra.main(version_base="1.3", config_path=config_directory(), config_name="config")
def export_main(cfg: DictConfig) -> None:
    from sonovision.training.nnunet_volumes import export_volume_cases

    if cfg.subjects is not None:
        raise ValueError("the export takes its subjects from nnunet.protocol; configure the dataset via data.*")
    settings = cfg.nnunet
    output = prepare_run(cfg)
    paths = NnUNetPaths.under(settings.root, settings.results)
    dataset_dir = paths.raw_dataset(int(settings.dataset_id), str(settings.dataset_name))
    if dataset_dir.exists() and any(dataset_dir.iterdir()):
        if not bool(settings.overwrite):
            raise FileExistsError(f"{dataset_dir} is not empty; set nnunet.overwrite=true to replace it")
        shutil.rmtree(dataset_dir)
    dataset = instantiate(cfg.data)
    subjects, folds = protocol_folds(dataset, str(settings.protocol), settings.splits_file)
    sources = list(OmegaConf.to_container(settings.sources, resolve=True))  # type: ignore[arg-type]
    manifest = export_volume_cases(
        dataset,
        instantiate(cfg.recon),
        subjects,
        dataset_dir,
        sources=[str(s) for s in sources],
        reference_spacing_mm=float(settings.reference_spacing_mm),
        cache=build_reconstruction_cache(cfg, output),
        workers=int(settings.workers),
    )
    splits = grouped_splits(manifest["case_to_subject"], folds)
    record = {
        "protocol": str(settings.protocol),
        "splits_file": None if settings.splits_file is None else str(Path(settings.splits_file).resolve()),
        "folds_subjects": [{"train": train, "val": val} for train, val in folds],
        "dataset": dataset.describe() if hasattr(dataset, "describe") else {"name": dataset.name},
        "provenance": run_provenance(cfg, output),
        **manifest,
    }
    write_dataset_json(
        dataset_dir,
        num_training=len(manifest["cases"]),
        extra={
            "name": dataset_dir_name(int(settings.dataset_id), str(settings.dataset_name)),
            "description": f"SonoVision export ({settings.protocol}; sources {', '.join(sources)}); DUA-bound data",
        },
    )
    write_splits(dataset_dir, splits)
    write_json(dataset_dir / "sonovision_export.json", record)
    write_json(output / "nnunet_export.json", {**record, "dataset_dir": str(dataset_dir)})
    sync_run_outputs(cfg, output)
    print(
        f"{DISCLAIMER}\nnnU-Net dataset: {dataset_dir} ({len(manifest['cases'])} cases, {len(splits)} fold(s))\n"
        f"Next: sonovision-nnunet prepare --root {paths.raw.parent} --dataset {settings.dataset_id}"
    )


# --------------------------------------------------------------------------------------- argparse CLI
def _paths(args: argparse.Namespace) -> NnUNetPaths:
    return NnUNetPaths.under(args.root, args.results)


def _dataset_name(paths: NnUNetPaths, dataset_id: int) -> str:
    matches = sorted(p.name for p in paths.raw.glob(f"Dataset{dataset_id:03d}_*") if p.is_dir())
    if len(matches) != 1:
        raise SystemExit(f"expected one raw dataset Dataset{dataset_id:03d}_* under {paths.raw}, found {matches}")
    return matches[0]


def _nnunet_script(name: str) -> str:
    local = Path(sys.executable).with_name(name)
    found = str(local) if local.is_file() else shutil.which(name)
    if not found:
        raise SystemExit(f"{name} not found: install the nnunet extra (pip install -e '.[nnunet]')")
    return found


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(args: argparse.Namespace) -> None:
    """nnU-Net fingerprint, plans and preprocessing, then the export's subject-grouped splits."""
    paths = _paths(args)
    name = _dataset_name(paths, args.dataset)
    raw_splits = read_splits(paths.raw / name)
    command = [
        _nnunet_script("nnUNetv2_plan_and_preprocess"),
        "-d",
        str(args.dataset),
        "-pl",
        args.planner,
        "-c",
        *args.configurations,
        "-np",
        *[str(args.processes)] * len(args.configurations),
        "--verify_dataset_integrity",
    ]
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True, env={**os.environ, **paths.environ()})
    written = write_splits(paths.preprocessed / name, raw_splits)
    print(f"splits: {written} ({len(raw_splits)} fold(s), grouped by subject)")


def train(args: argparse.Namespace) -> None:
    """Train one fold with the trainer class instantiated directly; validation predictions at the end."""
    import torch
    from nnunetv2.run.run_training import maybe_load_checkpoint

    from sonovision.training.nnunet_trainers import resolve_trainer_class

    paths = _paths(args)
    paths.apply()
    name = _dataset_name(paths, args.dataset)
    preprocessed = paths.preprocessed / name
    splits = read_splits(preprocessed)
    if splits != read_splits(paths.raw / name):
        raise SystemExit(f"{preprocessed / 'splits_final.json'} differs from the export's splits; rerun prepare")
    if not 0 <= args.fold < len(splits):
        raise SystemExit(f"fold {args.fold} is not defined: the splits have {len(splits)} fold(s)")
    plans = json.loads((preprocessed / f"{args.plans}.json").read_text(encoding="utf-8"))
    dataset_json = json.loads((preprocessed / "dataset.json").read_text(encoding="utf-8"))
    plans["continue_training"] = bool(args.continue_training)
    trainer_class = resolve_trainer_class(args.trainer)
    trainer = trainer_class(
        plans=plans,
        configuration=args.configuration,
        fold=args.fold,
        dataset_json=dataset_json,
        device=torch.device(args.device),
    )
    maybe_load_checkpoint(trainer, bool(args.continue_training), False, None)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    trainer.run_training()
    trainer.perform_actual_validation(False)
    import nnunetv2

    record = {
        "trainer": args.trainer,
        "plans": args.plans,
        "configuration": args.configuration,
        "fold": args.fold,
        "dataset": name,
        "nnunetv2": getattr(nnunetv2, "__version__", None),
        "splits_sha256": _sha256(preprocessed / "splits_final.json"),
        "train_cases": len(splits[args.fold]["train"]),
        "val_cases": len(splits[args.fold]["val"]),
        "export": json.loads((paths.raw / name / "sonovision_export.json").read_text(encoding="utf-8")).get(
            "provenance"
        )
        if (paths.raw / name / "sonovision_export.json").is_file()
        else None,
        "disclaimer": DISCLAIMER,
    }
    out = Path(trainer.output_folder) / "sonovision_training.json"
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"{DISCLAIMER}\nModel folder: {trainer.output_folder_base}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sonovision-nnunet", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    data_root = os.environ.get("SONOVISION_DATA_ROOT", str(Path.cwd() / "data"))
    output_root = os.environ.get("SONOVISION_OUTPUT_ROOT", str(Path.cwd() / "outputs"))
    common.add_argument("--root", default=str(Path(data_root) / "nnunet"), help="nnUNet_raw/preprocessed parent")
    common.add_argument("--results", default=str(Path(output_root) / "nnunet"), help="nnUNet_results")
    common.add_argument("--dataset", type=int, required=True, help="nnU-Net dataset id (e.g. 501)")
    p = sub.add_parser("prepare", parents=[common], help="plan and preprocess, then install the grouped splits")
    p.add_argument("--planner", default="nnUNetPlannerResEncM")
    p.add_argument("--configurations", nargs="+", default=["3d_fullres"])
    p.add_argument("--processes", type=int, default=4)
    p.set_defaults(func=prepare)
    t = sub.add_parser("train", parents=[common], help="train one fold (direct trainer instantiation)")
    t.add_argument("--configuration", default="3d_fullres")
    t.add_argument("--fold", type=int, default=0)
    t.add_argument("--trainer", default="nnUNetTrainer_250epochs")
    t.add_argument("--plans", default="nnUNetResEncUNetMPlans")
    t.add_argument("--device", default="cuda")
    t.add_argument(
        "--continue", dest="continue_training", action="store_true", help="resume from the latest checkpoint"
    )
    t.set_defaults(func=train)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
