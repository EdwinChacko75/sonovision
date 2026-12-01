"""nnU-Net v2 commands: export a dataset (Hydra), then plan, preprocess and train (``sonovision-nnunet``).

``sonovision-nnunet-export`` composes the usual config (``data=``, ``recon=``, ``nnunet.*``) and writes
an nnU-Net raw dataset plus subject-grouped splits. ``sonovision-nnunet prepare`` runs nnU-Net's planner
and preprocessing and installs those splits; ``sonovision-nnunet train`` instantiates the trainer
class directly (SonoVision's variants or nnU-Net's own) and refuses to train without the splits.
``sonovision-nnunet derive`` copies an export into a study dataset with several training arms.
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
        # A file written by save_split is grouped; a hand-made one may put one patient's kidneys on two sides.
        groups = getattr(dataset, "groups", None)
        if groups is not None:
            owners: dict[str, str] = {}
            for part, ids in split.items():
                for subject in ids:
                    if subject not in groups:
                        raise ValueError(f"the dataset's groups do not cover subject {subject}")
                    group = str(groups[subject])
                    if owners.setdefault(group, part) != part:
                        raise ValueError(f"{splits_file}: group {group!r} is in both {owners[group]} and {part}")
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
    replacing = dataset_dir.exists() and any(dataset_dir.iterdir())
    if replacing and not bool(settings.overwrite):
        raise FileExistsError(f"{dataset_dir} is not empty; set nnunet.overwrite=true to replace it")
    # Validate every input before touching an existing export; write beside it and swap at the end.
    dataset = instantiate(cfg.data)
    subjects, folds = protocol_folds(dataset, str(settings.protocol), settings.splits_file)
    sources = [str(s) for s in OmegaConf.to_container(settings.sources, resolve=True)]  # type: ignore[union-attr]
    staging = dataset_dir.with_name(f".{dataset_dir.name}.staging-{os.getpid()}")
    try:
        manifest = export_volume_cases(
            dataset,
            instantiate(cfg.recon),
            subjects,
            staging,
            sources=sources,
            reference_spacing_mm=float(settings.reference_spacing_mm),
            cache=build_reconstruction_cache(cfg, output),
            workers=int(settings.workers),
        )
        finish_export(cfg, output, staging, dataset_dir, manifest, folds, sources, dataset.describe())
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    if replacing:
        print(f"Replaced {dataset_dir}; rerun `sonovision-nnunet prepare` before training (train checks this).")
    sync_run_outputs(cfg, output)
    print(
        f"{DISCLAIMER}\nnnU-Net dataset: {dataset_dir} ({len(manifest['cases'])} cases, {len(folds)} fold(s))\n"
        f"Next: sonovision-nnunet prepare --root {paths.raw.parent} --dataset {settings.dataset_id}"
    )


def finish_export(
    cfg: DictConfig,
    output: Path,
    staging: Path,
    dataset_dir: Path,
    manifest: dict[str, Any],
    folds: list[tuple[list[str], list[str]]],
    sources: list[str],
    dataset_description: dict[str, Any],
    *,
    has_ignore: bool = True,
) -> None:
    """Complete an export written into ``staging`` and swap it in as ``dataset_dir``.

    Shared by the volume export here and the 2D frames export. ``manifest`` needs ``cases`` and
    ``case_to_subject``; ``folds`` are ``(train subjects, val subjects)`` pairs. Writes ``dataset.json``,
    the subject-grouped ``splits_final.json`` and ``sonovision_export.json``, then replaces any previous
    export. ``has_ignore=False`` leaves nnU-Net's ignore label undeclared, for exports that never write it.
    """
    settings = cfg.nnunet
    splits = grouped_splits(manifest["case_to_subject"], folds)
    record = {
        "protocol": str(settings.protocol),
        "splits_file": None if settings.splits_file is None else str(Path(settings.splits_file).resolve()),
        "folds_subjects": [{"train": train, "val": val} for train, val in folds],
        "dataset": dataset_description,
        "provenance": run_provenance(cfg, output),
        **manifest,
    }
    write_dataset_json(
        staging,
        num_training=len(manifest["cases"]),
        has_ignore=has_ignore,
        extra={
            "name": dataset_dir_name(int(settings.dataset_id), str(settings.dataset_name)),
            "description": f"SonoVision export ({settings.protocol}; sources {', '.join(sources)}); DUA-bound data",
        },
    )
    write_splits(staging, splits)
    write_json(staging / "sonovision_export.json", record)
    # Swap the finished export in; the previous one (if any) is removed only after the swap.
    retired = dataset_dir.with_name(f".{dataset_dir.name}.retired-{os.getpid()}")
    if dataset_dir.exists():
        dataset_dir.rename(retired)
    staging.rename(dataset_dir)
    shutil.rmtree(retired, ignore_errors=True)
    write_json(output / "nnunet_export.json", {**record, "dataset_dir": str(dataset_dir)})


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


#: Digest of the export that preprocessed data was made from. ``prepare`` writes it twice: in the
#: preprocessed dataset folder (everything in it derives from that export) and for each data folder it
#: finished preprocessing (see :func:`_data_stamp`).
EXPORT_STAMP = "sonovision_export.sha256"
#: Written by ``train`` into the fold folder before the first epoch and again at the end.
TRAINING_RECORD = "sonovision_training.json"
#: What ``train --continue`` resumes from, in nnU-Net's order of preference.
CHECKPOINTS = ("checkpoint_final.pth", "checkpoint_latest.pth", "checkpoint_best.pth")
#: JSON files in a preprocessed dataset folder that are not plans.
_NOT_PLANS = ("dataset.json", "dataset_fingerprint.json", "splits_final.json")


def _export_digest(raw_dataset: Path) -> str:
    """Digest of an export: its manifest (cases, sources, settings, provenance), else its splits and dataset.json."""
    names = ("sonovision_export.json",) if (raw_dataset / "sonovision_export.json").is_file() else ()
    digest = hashlib.sha256()
    for name in (*names, "dataset.json", "splits_final.json"):
        digest.update(name.encode() + b"\0" + (raw_dataset / name).read_bytes())
    return digest.hexdigest()


def _read_stamp(path: Path) -> str | None:
    return path.read_text(encoding="utf-8").strip() if path.is_file() else None


def _data_stamp(data_folder: Path) -> Path:
    """Where a preprocessed data folder's stamp lives: in a subfolder of the data folder.

    Inside the data folder, because nnU-Net deletes that folder before it rebuilds it, and the stamp of
    an interrupted rebuild goes with it. In a subfolder, because nnU-Net infers the array format from
    the file endings directly in the data folder and refuses a folder with any other file.
    """
    return data_folder / "sonovision" / EXPORT_STAMP


def _plans_mtimes(preprocessed: Path) -> dict[Path, int]:
    return {p: p.stat().st_mtime_ns for p in preprocessed.glob("*.json") if p.name not in _NOT_PLANS}


def _data_folder(preprocessed: Path, plans: dict[str, Any], configuration: str) -> Path | None:
    """The preprocessed data folder of ``configuration`` (its ``data_identifier``, possibly inherited)."""
    configurations = plans.get("configurations", {})
    seen: set[str] = set()
    current: Any = configuration
    while isinstance(current, str) and current in configurations and current not in seen:
        seen.add(current)
        entry = configurations[current]
        if "data_identifier" in entry:
            return preprocessed / str(entry["data_identifier"])
        current = entry.get("inherits_from")
    return None


def prepare(args: argparse.Namespace) -> None:
    """nnU-Net fingerprint, plans and preprocessing, then the export's subject-grouped splits.

    Preprocessed data of another export (or of unknown origin) is removed first, so the fingerprint, the
    plans, the splits and every configuration's arrays always derive from the current export.
    """
    paths = _paths(args)
    name = _dataset_name(paths, args.dataset)
    raw, preprocessed = paths.raw / name, paths.preprocessed / name
    raw_splits = read_splits(raw)
    digest = _export_digest(raw)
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
        "-npfp",
        str(args.processes),
        "--verify_dataset_integrity",
        # Always re-extract the fingerprint: nnU-Net otherwise plans from an existing one.
        "--clean",
    ]
    plan_only = bool(getattr(args, "plan_only", False))
    if plan_only:
        command.append("--no_pp")  # fingerprint and plans only; no data folder is written or stamped
    memory_target = getattr(args, "gpu_memory_target", None)
    plans_name = getattr(args, "plans_name", None)
    if memory_target is not None:
        if not memory_target > 0:
            raise SystemExit("--gpu-memory-target must be positive (GB)")
        if not plans_name:
            # nnU-Net would otherwise overwrite the planner's default plans with a different network.
            raise SystemExit("--gpu-memory-target needs --plans-name, so the planner's default plans keep their name")
        command += ["-gpu_memory_target", f"{memory_target:g}"]
    if plans_name:
        command += ["-overwrite_plans_name", plans_name]
    if preprocessed.exists() and _read_stamp(preprocessed / EXPORT_STAMP) != digest:
        # nnU-Net would reuse the old fingerprint and plans, and its planner asserts that the old splits
        # equal the new ones. Nothing in the folder is valid for this export, so start clean.
        print(f"Removing {preprocessed}: it was not prepared from the current export of {name}.", flush=True)
        shutil.rmtree(preprocessed)
    preprocessed.mkdir(parents=True, exist_ok=True)
    (preprocessed / EXPORT_STAMP).write_text(digest + "\n", encoding="utf-8")
    before = _plans_mtimes(preprocessed)
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True, env={**os.environ, **paths.environ()})
    if _export_digest(raw) != digest:
        raise SystemExit(f"the export of {name} changed while prepare ran; rerun prepare")
    written = write_splits(preprocessed, raw_splits)
    print(f"splits: {written} ({len(raw_splits)} fold(s), grouped by subject)")
    # Stamp the data folders this run finished; train refuses a configuration without a current stamp.
    planned = [path for path, mtime in _plans_mtimes(preprocessed).items() if before.get(path) != mtime]
    if not planned:
        raise SystemExit(f"nnUNetv2_plan_and_preprocess wrote no plans file into {preprocessed}")
    for plans_file in planned:
        plans = json.loads(plans_file.read_text(encoding="utf-8"))
        if plan_only:
            print(f"planned: {plans_file.stem} (no preprocessing; run prepare without --plan-only before train)")
            continue
        for configuration in args.configurations:
            folder = _data_folder(preprocessed, plans, configuration)
            if folder is None or not folder.is_dir():
                print(f"{plans_file.stem}: configuration {configuration} was not preprocessed (not in the plans)")
                continue
            _data_stamp(folder).parent.mkdir(exist_ok=True)
            _data_stamp(folder).write_text(digest + "\n", encoding="utf-8")
            print(f"prepared: {plans_file.stem} / {configuration} ({folder.name})")


def _require_prepared(paths: NnUNetPaths, name: str, plans_name: str, configuration: str) -> tuple[str, dict[str, Any]]:
    """The current export's digest and the plans, or ``SystemExit`` if their data is not from that export."""
    preprocessed = paths.preprocessed / name
    digest = _export_digest(paths.raw / name)
    if _read_stamp(preprocessed / EXPORT_STAMP) != digest:
        raise SystemExit(f"{preprocessed} was not prepared from the current export of {name}; rerun prepare")
    plans_file = preprocessed / f"{plans_name}.json"
    if not plans_file.is_file():
        raise SystemExit(f"no plans {plans_name} in {preprocessed}; run prepare (with --plans-name for custom plans)")
    plans = json.loads(plans_file.read_text(encoding="utf-8"))
    # prepare rebuilds only the configurations it is given, so each data folder carries its own stamp.
    data_folder = _data_folder(preprocessed, plans, configuration)
    if data_folder is None or _read_stamp(_data_stamp(data_folder)) != digest:
        raise SystemExit(
            f"{plans_name}/{configuration} of {name} was not prepared from the current export; "
            f"rerun prepare --configurations {configuration}"
        )
    return digest, plans


#: Study settings that must not change when a training is resumed. ``seed`` is compared always (a record
#: without one means unseeded); the others when the record to resume has them (older records do not).
_RESUME_KEYS = ("seed", "arm", "train_cases_sha256", "val_cases_sha256", "configuration_sha256")


def _require_resumable(fold_folder: Path, record: dict[str, Any]) -> dict[str, Any] | None:
    """The record of the training to resume, or ``SystemExit`` if it is not the training ``record`` describes.

    The results folder is keyed by dataset, trainer, plans, configuration and fold only, so a checkpoint
    from another export, split, arm, seed or configuration would otherwise be resumed and recorded with
    the current settings. Returns ``None`` when the folder holds no checkpoint (nnU-Net starts anew).
    """
    if not any((fold_folder / checkpoint).is_file() for checkpoint in CHECKPOINTS):
        return None
    if not (fold_folder / TRAINING_RECORD).is_file():
        raise SystemExit(
            f"{fold_folder} holds a checkpoint but no {TRAINING_RECORD}, so nothing ties it to this export; "
            "train with --restart to remove it and start over, or move the folder away"
        )
    previous: dict[str, Any] = json.loads((fold_folder / TRAINING_RECORD).read_text(encoding="utf-8"))
    changed = [key for key in ("export_sha256", "splits_sha256") if previous.get(key) != record[key]]
    changed += [
        key for key in _RESUME_KEYS if (key == "seed" or key in previous) and previous.get(key) != record.get(key)
    ]
    initial = previous.get("initial_weights_sha256")
    if record.get("seed") is not None and initial is not None and initial != record.get("initial_weights_sha256"):
        changed.append("initial_weights_sha256")
    if changed:
        raise SystemExit(
            f"the checkpoint in {fold_folder} was trained with other settings ({', '.join(changed)} differ); "
            "train with --restart to remove it and start over with the current ones"
        )
    return previous


def _seed_everything(seed: int) -> None:
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


#: Recorded with every seeded training (verified against batchgenerators' NonDetMultiThreadedAugmenter).
SEED_SCOPE = (
    "The seed is set immediately before the network is built, so it fixes the initial weights (see "
    "initial_weights_sha256). nnU-Net starts its data-loading workers with seeds=None: batch sampling and "
    "augmentation are seeded from the operating system in every worker. cuDNN benchmarking is on. Two runs "
    "with one seed therefore start from identical weights but are not bitwise reproducible."
)


def _weights_sha256(network: Any) -> str:
    """Digest of a network's parameters and buffers (names, dtypes, shapes, values), compiled or not."""
    module = getattr(network, "_orig_mod", network)  # torch.compile wraps the module
    digest = hashlib.sha256()
    for key, tensor in sorted(module.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(f"{key}|{array.dtype}|{array.shape}|".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _read_export(raw: Path) -> dict[str, Any]:
    path = raw / "sonovision_export.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _resolve_fold(fold: int | None, arm: str | None, export: dict[str, Any], folds: int) -> tuple[int, str | None]:
    """The fold to train and the arm it belongs to (``None`` for a dataset without arms)."""
    arms = {str(entry["name"]): int(entry["fold"]) for entry in export.get("arms") or []}
    if arm is not None:
        if arm not in arms:
            raise SystemExit(f"arm {arm!r} is not defined; this dataset has {sorted(arms) or 'no arms'}")
        if fold is not None and fold != arms[arm]:
            raise SystemExit(f"arm {arm} is fold {arms[arm]}, not fold {fold}; pass --arm or --fold, not both")
        fold = arms[arm]
    if fold is None and arms:
        # Fold 0 by default would silently train the first arm of a study.
        raise SystemExit(f"this is a study dataset: pass --arm (one of {sorted(arms)}) or --fold")
    fold = 0 if fold is None else fold
    if not 0 <= fold < folds:
        raise SystemExit(f"fold {fold} is not defined: the splits have {folds} fold(s)")
    names = [name for name, index in arms.items() if index == fold]
    return fold, names[0] if names else None


def train(args: argparse.Namespace) -> None:
    """Train one fold with the trainer class instantiated directly; validation predictions at the end."""
    paths = _paths(args)
    paths.apply()
    name = _dataset_name(paths, args.dataset)
    preprocessed = paths.preprocessed / name
    digest, plans = _require_prepared(paths, name, args.plans, args.configuration)
    splits = read_splits(preprocessed)
    export = _read_export(paths.raw / name)
    fold, arm = _resolve_fold(getattr(args, "fold", None), getattr(args, "arm", None), export, len(splits))
    seed = getattr(args, "seed", None)
    continuing, restart = bool(args.continue_training), bool(getattr(args, "restart", False))
    if continuing and restart:
        raise SystemExit("--continue and --restart exclude each other")

    import torch
    from nnunetv2.run.run_training import maybe_load_checkpoint
    from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA

    from sonovision.training.nnunet_study import case_list_sha256
    from sonovision.training.nnunet_trainers import resolve_trainer_class

    dataset_json = json.loads((preprocessed / "dataset.json").read_text(encoding="utf-8"))
    plans_file_sha256 = _sha256(preprocessed / f"{args.plans}.json")
    plans["continue_training"] = continuing
    trainer_class = resolve_trainer_class(args.trainer)
    trainer = trainer_class(
        plans=plans,
        configuration=args.configuration,
        fold=fold,
        dataset_json=dataset_json,
        device=torch.device(args.device),
    )
    out = Path(trainer.output_folder)
    if not continuing:
        # nnU-Net replaces checkpoint_final only at the end and checkpoint_best only on improvement: an
        # earlier training's checkpoints would sit next to the new record, and its validation predictions
        # would be scored again. Never remove a trained model without being asked.
        existing = [checkpoint for checkpoint in CHECKPOINTS if (out / checkpoint).is_file()]
        if existing and not restart:
            raise SystemExit(
                f"{out} already holds {', '.join(existing)}; pass --continue to resume that training or "
                "--restart to remove it and start over"
            )
        for checkpoint in existing:
            print(f"Removing {out / checkpoint}: --restart replaces the earlier training.")
            (out / checkpoint).unlink()
        if (out / "validation").is_dir():
            print(f"Removing {out / 'validation'}: validation predictions of an earlier training.")
            shutil.rmtree(out / "validation")
    # The seed goes in immediately before the network is built, so every run with it starts from the
    # same weights whatever happened before. Without a seed this only builds the network a little earlier.
    if seed is not None:
        _seed_everything(int(seed))
    trainer.initialize()
    initial_weights = _weights_sha256(trainer.network)
    # The cases nnU-Net will really use, from its own split function, checked against the installed splits.
    train_cases, val_cases = (sorted(str(case) for case in keys) for keys in trainer.do_split())
    if train_cases != sorted(splits[fold]["train"]) or val_cases != sorted(splits[fold]["val"]):
        raise SystemExit(f"nnU-Net's split for fold {fold} differs from splits_final.json of {name}")
    if set(train_cases) & set(val_cases):
        raise SystemExit(f"fold {fold} of {name} has cases in both train and val")
    manager = trainer.configuration_manager
    recipe = {
        "configuration": manager.configuration,
        "plans_name": plans.get("plans_name"),
        "transpose_forward": plans.get("transpose_forward"),
        "transpose_backward": plans.get("transpose_backward"),
    }
    record = _training_record(args, name, export, preprocessed, digest)
    record.update(
        {
            "fold": fold,
            "arm": arm,
            "seed": None if seed is None else int(seed),
            "seed_scope": None if seed is None else SEED_SCOPE,
            "augmentation_workers": int(get_allowed_n_proc_DA()),
            "initial_weights_sha256": initial_weights,
            "torch": str(torch.__version__),
            "plans_file_sha256": plans_file_sha256,
            # Hash of the resolved configuration, without the dataset name: equal for equal recipes.
            "configuration_sha256": _canonical_sha256(recipe),
            "configuration_summary": {
                "patch_size": [int(v) for v in manager.patch_size],
                "batch_size": int(manager.batch_size),
                "spacing": [float(v) for v in manager.spacing],
                "network": str(manager.network_arch_class_name),
            },
            "train_cases": len(train_cases),
            "val_cases": len(val_cases),
            "train_case_ids": train_cases,
            "val_case_ids": val_cases,
            "train_cases_sha256": case_list_sha256(train_cases),
            "val_cases_sha256": case_list_sha256(val_cases),
            **_recorded_subjects(export, train_cases, val_cases),
        }
    )
    if continuing:
        previous = _require_resumable(out, record)
        if previous is not None and previous.get("initial_weights_sha256"):
            # The weights this training really started from, not the ones built again just now.
            record["initial_weights_sha256"] = previous["initial_weights_sha256"]
        elif previous is not None:
            record["initial_weights_sha256"] = None  # started before the hash was recorded
    maybe_load_checkpoint(trainer, continuing, False, None)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    # Written before the first epoch: every checkpoint of this run, also checkpoint_best mid-run or after
    # a crash, then has its training subjects on record, and a record of an earlier run is replaced.
    _write_training_record(out, {**record, "status": "running"})
    trainer.run_training()
    trainer.perform_actual_validation(False)
    # The final checkpoint's hash ties the record to the model: NnUNetModel refuses another file.
    final = {c: _sha256(out / c) for c in ("checkpoint_final.pth",) if (out / c).is_file()}
    _write_training_record(out, {**record, "status": "finished", "checkpoints_sha256": final})
    print(f"{DISCLAIMER}\nModel folder: {trainer.output_folder_base}")


def _recorded_subjects(export: dict[str, Any], train_cases: list[str], val_cases: list[str]) -> dict[str, Any]:
    case_to_subject = export.get("case_to_subject") or {}

    def subjects(cases: list[str]) -> list[str] | None:
        # Without the export's mapping the subjects are unknown: null, never the case names.
        if not all(case in case_to_subject for case in cases):
            return None
        return sorted({str(case_to_subject[case]) for case in cases})

    # Subjects behind the cases (frames or volumes); evaluation refuses to score train subjects.
    return {"train_subjects": subjects(train_cases), "val_subjects": subjects(val_cases)}


def _training_record(
    args: argparse.Namespace, name: str, export: dict[str, Any], preprocessed: Path, digest: str
) -> dict[str, Any]:
    import importlib.metadata

    return {
        "trainer": args.trainer,
        "plans": args.plans,
        "configuration": args.configuration,
        "dataset": name,
        "nnunetv2": importlib.metadata.version("nnunetv2"),
        "splits_sha256": _sha256(preprocessed / "splits_final.json"),
        "export_sha256": digest,
        "export": export.get("provenance"),
        "derived_from": export.get("derived_from"),
        "disclaimer": DISCLAIMER,
    }


def derive(args: argparse.Namespace) -> None:
    """Copy an export into a study dataset with one fold per training arm (the base export is only read)."""
    from sonovision.training.nnunet_study import derive_study_dataset, parse_arm

    paths = _paths(args)
    base = paths.raw / _dataset_name(paths, args.dataset)
    if args.to == args.dataset:
        raise SystemExit("--to must be another dataset id than --dataset")
    taken = sorted(p.name for p in paths.raw.glob(f"Dataset{args.to:03d}_*") if p.is_dir())
    target = paths.raw / dataset_dir_name(args.to, args.name)
    if taken and taken != [target.name]:
        raise SystemExit(f"dataset id {args.to} is already used by {taken}")
    try:
        manifest = derive_study_dataset(base, target, [parse_arm(text) for text in args.arm], overwrite=args.overwrite)
    except (ValueError, FileExistsError, FileNotFoundError) as error:
        raise SystemExit(str(error)) from error
    for arm in manifest["arms"]:
        print(f"arm {arm['name']}: fold {arm['fold']}, {len(arm['train'])} train and {len(arm['val'])} val cases")
    print(f"{len(manifest['unused_cases'])} case(s) are in the planning pool only")
    print(f"{DISCLAIMER}\nStudy dataset: {target}\nNext: sonovision-nnunet prepare --dataset {args.to}")


def _write_training_record(folder: Path, record: dict[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / f"{TRAINING_RECORD}.{os.getpid()}.tmp"
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(folder / TRAINING_RECORD)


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
    p.add_argument(
        "--gpu-memory-target",
        type=float,
        default=None,
        help="planner GPU memory target in GB (default: the planner's own); requires --plans-name",
    )
    p.add_argument("--plans-name", default=None, help="custom plans identifier; pass the same name to train --plans")
    p.add_argument(
        "--plan-only", action="store_true", help="fingerprint and plans only, no preprocessing (train then refuses)"
    )
    p.set_defaults(func=prepare)
    d = sub.add_parser("derive", parents=[common], help="copy an export into a study dataset with training arms")
    d.add_argument("--to", type=int, required=True, help="dataset id of the study dataset")
    d.add_argument("--name", required=True, help="name of the study dataset (Dataset<to>_<name>)")
    d.add_argument(
        "--arm",
        action="append",
        required=True,
        metavar="NAME:TRAIN:VAL",
        help="an arm and the image sources of its train and val cases, e.g. mixed:reconstruction+reference:"
        "reconstruction; repeat per arm (fold order)",
    )
    d.add_argument("--overwrite", action="store_true", help="replace an existing study dataset")
    d.set_defaults(func=derive)
    t = sub.add_parser("train", parents=[common], help="train one fold (direct trainer instantiation)")
    t.add_argument("--configuration", default="3d_fullres")
    t.add_argument("--fold", type=int, default=None, help="fold to train (default 0)")
    t.add_argument("--arm", default=None, help="train the fold of this arm of a study dataset")
    t.add_argument(
        "--seed",
        type=int,
        default=None,
        help="seed set before the network is built: fixes the initial weights only (nnU-Net's data-loading "
        "workers stay unseeded); default: unseeded, as nnU-Net",
    )
    t.add_argument(
        "--restart", action="store_true", help="remove the fold's existing checkpoints and start a new training"
    )
    t.add_argument("--trainer", default="nnUNetTrainer_250epochs")
    t.add_argument("--plans", default="nnUNetResEncUNetMPlans")
    t.add_argument("--device", default="cuda")
    t.add_argument(
        "--continue",
        dest="continue_training",
        action="store_true",
        help="resume from the latest checkpoint (refused if it was trained on another export or split)",
    )
    t.set_defaults(func=train)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
